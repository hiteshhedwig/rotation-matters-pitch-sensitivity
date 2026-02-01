"""Plot the matched data, including a deterministic near-threshold example."""
import csv
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from audit_figures import INK, GRAY, TEAL, ORANGE, MINT, GOLD, draw_box, header
from detector_study import INDEX, frames_from_cache, image_reader, read_p2, render_view
from geometry import BIASES, PITCH, SIGNS, rotation
from kitti_audit import car_geometry, pixel_coordinates

ROOT = Path("detector_results/preview_51")
DATA = Path.home() / "Downloads"


def plots(records):
    fig = plt.figure(figsize=(11.8, 4.6))
    ax = fig.add_axes([.092, .25, .36, .60])
    bx = fig.add_axes([.588, .25, .36, .60])
    for panel in (ax, bx):
        panel.set_axisbelow(True)
        panel.tick_params(length=0, pad=6)
        panel.grid(color="#dbe5e9", lw=.8, axis="y")
    ax.set_title("Depth error before adding tilt", loc="left", size=14, weight="bold", pad=17)
    for view, color, label in (("crop", ORANGE, "Enlarged"), ("crop_pad", TEAL, "Native scale")):
        rows = [r for r in records if r["view"] == view and r["center"] == "model" and r["shared_across_views"] == "1"]
        gt = np.array([float(r["gt_z_m"]) for r in rows])
        err = np.array([float(r["predicted_z_m"]) for r in rows]) - gt
        ax.scatter(gt, err, s=15, color=color, alpha=.76, label=label, edgecolors="none")
    ax.axhline(0, color=GRAY, lw=.8, ls="--")
    ax.set_xlabel("Labeled depth (m)")
    ax.set_ylabel("Predicted minus labeled depth (m)")
    ax.legend(frameon=False, loc="lower left", markerscale=1.4, fontsize=10)
    bx.set_title("Overlap change on tilted images", loc="left", size=14, weight="bold", pad=17)
    for center, color, label, fill in [("model", TEAL, "Predicted center", "#c4e7e1"),
                                       ("label_center", ORANGE, "Label center", "#f7dfce")]:
        qs = []
        for bias in BIASES:
            delta = [float(r["change"]) for r in records if r["view"] == "pitch_pad"
                     and float(r["bias_deg"]) == bias and r["center"] == center]
            qs.append(np.percentile(delta, [10, 50, 90]))
        low, median, high = np.array(qs).T
        bx.fill_between(BIASES, low, high, color=fill, alpha=.84)
        bx.plot(BIASES, median, label=label, color=color, marker="o", lw=1.7, ms=4.2)
    bx.set_xlabel("Supplied pitch minus true pitch (°)")
    bx.set_ylabel("3D IoU change from exact pitch")
    bx.set_xticks(np.arange(-3, 3))
    bx.axhline(0, color=GRAY, lw=.75, ls="--")
    bx.legend(frameon=False, loc="lower left", fontsize=10)
    fig.text(.092, .065, "127 common matches across all five views.", color=GRAY, size=10)
    fig.text(.588, .065, "130 pairs at native scale. Median and 10th–90th percentiles.", color=GRAY, size=10)
    fig.savefig(ROOT / "pilot_effects.png", dpi=180)
    fig.savefig(ROOT / "pilot_effects.pdf")
    plt.close(fig)


def example(records, data=DATA, preview=DATA / "phase1a_kitti_rgb_preview.mp4"):
    tilted = [r for r in records if r["view"] == "pitch_pad" and r["center"] == "model"]
    best = min((r for r in tilted if float(r["bias_deg"]) == 0), key=lambda r: abs(float(r["iou"]) - .70))
    match = [r for r in tilted if all(r[k] == best[k] for k in ("object_id", "car_van_index", "prediction_index"))]
    name, i, j = best["object_id"], int(best["car_van_index"]), int(best["prediction_index"])
    with INDEX.open() as stream:
        row = next(r for r in csv.DictReader(stream) if r["object_id"] == name)
    with image_reader(data, preview) as read, ZipFile(data / "data_object_calib.zip") as calib:
        image, p = render_view(read(row), read_p2(calib, name), "pitch_pad")
    frame = frames_from_cache(data, ROOT / "pitch_pad", [row], "pitch_pad")[0]

    def corners(label, predicted=False):
        half, center, yaw = car_geometry(label[None])
        basis = yaw[0] @ rotation("x", PITCH) if predicted else frame.pose @ yaw[0]
        points = (SIGNS * half[0]) @ basis.T + center
        return pixel_coordinates(points @ p[:, :3].T + p[:, 3])

    gt = corners(frame.gt[i])
    pred = corners(frame.pred[j], True)
    fig = plt.figure(figsize=(11.8, 6.4))
    header(fig, "How close was the nearest match to the cutoff?",
           f"Object {name}   /   Raw frame {row['frame']}   /   True pitch +3°   /   Native scale with black padding")
    ax = fig.add_axes([.06, .225, .408, .545])
    ax.imshow(image[:, :, ::-1])
    x, y = gt.mean(axis=0)
    span = max(np.ptp(gt[:, 0]), np.ptp(gt[:, 1]) * 1.4) * .86
    ax.set_xlim(x-span, x+span)
    ax.set_ylim(y+span*.70, y-span*.70)
    draw_box(ax, gt, MINT, 1.65)
    draw_box(ax, pred, GOLD, 1.3, "dashed")
    ax.set_axis_off()
    ax.set_title("Exact pitch, two 3D boxes", loc="left", weight="bold", pad=9)
    fig.text(.06, .181, "Solid green     Transformed annotation", color=TEAL, weight="bold")
    fig.text(.06, .145, "Dashed gold    MonoDLE with Equation 4", color=ORANGE, weight="bold")
    bx = fig.add_axes([.57, .256, .368, .504])
    bx.set_title("One pair across the pitch sweep", loc="left", weight="bold", pad=12)
    bx.grid(color="#dae5e9", axis="y")
    bx.tick_params(length=0)
    for key, label, color in [("iou_unrounded_3d", "Full 3D precision", TEAL), ("iou", "Two-decimal export", ORANGE)]:
        bx.plot(BIASES, [float(r[key]) for r in match], marker="o", color=color, label=label, ms=4)
    bx.axhline(.70, color=GRAY, ls="--", lw=1)
    bx.set_ylabel("Oriented 3D IoU")
    bx.set_xlabel("Supplied pitch minus true pitch (°)")
    bx.set_xticks(range(-3, 3))
    bx.set_ylim(.6996,.7065)
    bx.legend(loc="upper right", frameon=False, fontsize=9)
    fig.text(.06, .062, "Selected by the smallest absolute distance to 0.70 at exact pitch among 130 fixed 2D pairs. Both series stay above the threshold.",
             size=10, color=GRAY)
    fig.savefig(ROOT / "nearest_pair.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    with (ROOT / "matched_boxes.csv").open() as stream:
        records = list(csv.DictReader(stream))
    plots(records)
    example(records)
