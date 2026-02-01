"""Render the validation measurements and optional checks on a KITTI raw preview."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np

from geometry import SIGNS
from kitti_audit import OUT, Q, project, read_cars


INK = "#112c3d"
GRAY = "#4e6671"
TEAL = "#00786f"
ORANGE = "#bf5020"
MINT = "#4cffd1"
GOLD = "#ffbd4c"
EDGE_START, EDGE_END = np.where(np.triu((SIGNS[:, None] != SIGNS).sum(axis=2) == 1))
plt.rcParams.update({"text.color": INK, "axes.labelcolor": GRAY, "axes.edgecolor": "#c8d6dc",
                     "xtick.color": GRAY, "ytick.color": GRAY, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def header(fig, title, description):
    fig.text(.06, .935, title, fontsize=19, weight="bold")
    fig.text(.06, .89, description, color=GRAY, fontsize=11)


def draw_sweep():
    with np.load(OUT / "sweep.npz") as data:
        mask = data["moderate"]
        eq4 = data["values"][mask, 1]
        bias = data["biases"]
        yaw = np.abs(data["yaw_deg"][mask])
    zero = list(bias).index(0)
    one = list(bias).index(1)
    fig = plt.figure(figsize=(12, 7.6))
    header(fig, "How far do the box corners move?", f"KITTI validation   /   {len(yaw):,} Moderate car annotations"
           "   /   True pitch +3°   /   Fixed centers, dimensions and source yaw")
    left = fig.add_axes([.08, .47, .375, .30])
    right = fig.add_axes([.565, .47, .375, .30])
    bottom = fig.add_axes([.08, .128, .86, .205])
    for ax in (left, right, bottom):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dfebed", lw=.85)
        ax.tick_params(length=0, pad=6)
    left.set_title("Motion caused by calibration bias", loc="left", fontsize=13, weight="bold", pad=15)
    right.set_title("Error at exact pitch by heading", loc="left", fontsize=13, weight="bold", pad=15)
    bottom.set_title("Overlap with the physically rotated box", loc="left", fontsize=13, weight="bold", pad=13)
    low, median, high = np.percentile(eq4[:, :, 2], [5, 50, 95], axis=0)
    left.fill_between(bias, low, high, color="#bce6df")
    left.plot(bias, median, color=TEAL, lw=2.3, marker="o", markersize=5)
    left.set_ylabel("Mean corner motion (cm)")
    left.set_xlabel("Supplied pitch minus true pitch (°)")
    left.set_xticks(np.arange(-3, 3))
    left.set_ylim(-.15, 7)
    left.annotate(f"{median[one]:.2f} cm at +1°", (1, median[one]), xytext=(.16, 4.85),
                  color=TEAL, weight="bold", arrowprops={"arrowstyle": "-", "color": TEAL})
    left.text(.02, .06, "Relative to exact-pitch output", transform=left.transAxes, color=GRAY, fontsize=9)
    edges = np.arange(0, 181, 30)
    slices = [eq4[(yaw >= a) & (yaw < b), zero, 0] for a, b in zip(edges[:-1], edges[1:])]
    low, median, high = np.array([np.percentile(x, [5, 50, 95]) for x in slices]).T
    right.errorbar(range(6), median, yerr=[median - low, high - median], color=ORANGE,
                   fmt="o", capsize=4, lw=2)
    right.set_xticks(range(6))
    right.set_xticklabels([f"{a}–{b}" for a, b in zip(edges[:-1], edges[1:])], fontsize=9)
    right.set_xlim(-.5, 5.5)
    right.set_ylabel("Mean corner error (cm)")
    right.set_xlabel("Absolute KITTI yaw (°)")
    right.set_yticks([0, 3, 6, 9, 12])
    right.set_ylim(-.35, 16.5)
    for i, group in enumerate(slices):
        right.text(i, 14.8, f"{len(group):,}", ha="center", fontsize=9, color=GRAY)
    right.text(.98, .07, "Relative to physical truth", transform=right.transAxes,
               ha="right", color=GRAY, fontsize=9)
    q = np.percentile(eq4[:, :, 1], [5, 50, 95], axis=0)
    bottom.fill_between(bias, q[0], q[2], color="#f9dece")
    bottom.plot(bias, q[1], marker="o", color=ORANGE, lw=2)
    bottom.set_ylabel("Oriented 3D IoU")
    bottom.set_xlabel("Supplied pitch minus true pitch (°)")
    bottom.set_xticks(range(-3, 3))
    bottom.set_ylim(.86, .97)
    bottom.axvline(0, color=GRAY, ls=":", lw=1)
    for j, name in [(0, "Pitch disabled"), (zero, "Exact pitch")]:
        bottom.text(bias[j] + .06, q[1, j] + .007, f"{name}   {q[1, j]:.3f}", weight="bold", fontsize=9)
    fig.text(.08, .024, "Points show medians. Bands and whiskers span the 5th–95th percentiles. Counts above the whiskers give annotations per bin.",
             fontsize=9, color=GRAY)
    return fig


def draw_box(ax, corners, color, width=1.2, linestyle="solid"):
    segments = np.stack([corners[EDGE_START], corners[EDGE_END]], axis=1)
    ax.add_collection(LineCollection(segments, colors=color, linewidths=width, linestyles=linestyle))


def draw_preview(folder, path):
    import cv2
    frames, keys, labels, projections = read_cars(folder, "preview")
    source, target, eq4, valid, _ = project(labels, projections)
    capture = cv2.VideoCapture(str(path))
    if int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != 108:
        raise ValueError("Expected the 108-frame left color preview of 2011_09_26_drive_0001")
    # Select frames spanning the drive with cars fully visible on the left.
    selected = (6, 21, 67)
    fig = plt.figure(figsize=(12, 8.5))
    header(fig, "Checking the 3D projections on real images",
           "KITTI drive 2011_09_26_0001   /   Left color camera   /   Detail crops from the local preview")
    fig.text(.06, .829, "Original view", weight="bold", fontsize=13)
    fig.text(.522, .829, "Synthetic +3° view", weight="bold", fontsize=13)
    for row, frame in enumerate(selected):
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = capture.read()
        if not ok or image.shape[:2] != (374, 1242):
            raise ValueError(f"Unexpected preview frame {frame}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        indices = [i for i, key in enumerate(keys) if key[3] == frame and valid[i] and labels[i, 0] == 0]
        car = max(indices, key=lambda i: labels[i, 6] - labels[i, 4])
        k = projections[car, :, :3]
        warped = cv2.warpPerspective(image, k @ Q @ np.linalg.inv(k), (1242, 374))
        for col, pixels in enumerate((image, warped)):
            ax = fig.add_axes([.06 + .462 * col, .597 - .242 * row, .421, .208])
            ax.imshow(pixels)
            ax.set_xlim(10, 566)
            ax.set_ylim(302, 108)
            ax.set_axis_off()
            if col == 0:
                x1, y1, x2, y2 = labels[car, 3:7]
                ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, facecolor="none",
                                           edgecolor="white", lw=1, ls="--"))
                draw_box(ax, source[car], MINT)
                ax.text(.98, .06, f"Frame {frame}   /   {keys[car][0]}", ha="right", color="white",
                        transform=ax.transAxes, fontsize=9, bbox={"facecolor": INK, "edgecolor": "none", "alpha": .9})
            else:
                draw_box(ax, target[car], MINT)
                draw_box(ax, eq4[car], GOLD, width=1.15, linestyle="dashed")
    capture.release()
    fig.legend([Line2D([], [], color=c, ls=ls, lw=2) for c, ls in ((INK, "--"), (TEAL, "-"), (ORANGE, "--"))],
               ["2D label (white dashes)", "Projected 3D label (mint)", "Equation 4 at exact pitch (gold dashes)"],
               loc="lower center", bbox_to_anchor=(.5, .044), ncol=3, frameon=False, fontsize=10)
    fig.text(.06, .024, "Each row shows the same scene and physical box. These training frames serve solely as a visual check.", fontsize=10, color=GRAY)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path.home() / "Downloads")
    parser.add_argument("--preview", type=Path, help="Optional phase1a_kitti_rgb_preview.mp4")
    args = parser.parse_args()
    draw_sweep().savefig(OUT / "pitch_bias.png", dpi=165)
    if args.preview:
        draw_preview(args.data, args.preview).savefig(OUT / "projections.png", dpi=165)
    plt.close("all")
