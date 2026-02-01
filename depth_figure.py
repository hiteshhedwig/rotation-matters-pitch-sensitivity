"""Plot the controlled depth sensitivity from depth_margin.py."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from depth_margin import OUTPUT


def main():
    records = list(csv.DictReader((OUTPUT / "depth_limits.csv").open()))
    report = json.loads((OUTPUT / "summary.json").read_text())

    def values(column):
        return np.array([float(r[column]) for r in records])

    aspect = values("aspect_deg")
    exact = values("limit_cm_bias_+0")
    underestimated = values("limit_cm_bias_-1")
    overestimated = values("limit_cm_bias_+1")
    loss = exact - overestimated
    control = values("camera_frame_exact_cm") - values("camera_frame_plus1_cm")
    edges = [0, 1, 3, 5, 10, 20, 30, 45, 60, 90]
    groups = [(aspect >= a) & (aspect < b) for a, b in zip(edges, edges[1:])]
    ticks = np.arange(len(groups))
    depth = np.arange(0, 81, 5)
    changes = np.array([[(values > dz).sum() for values in (underestimated, exact, overestimated)]
                        for dz in depth])
    with (OUTPUT / "threshold_counts.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["imposed_depth_error_cm", "pass_minus1", "pass_exact", "pass_plus1"])
        writer.writerows(np.column_stack([depth, changes]))
    ink, teal, copper, gray = "#142f42", "#007970", "#b54c22", "#516a77"
    plt.rcParams.update({"text.color": ink, "axes.labelcolor": gray, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#ccdade",
                         "xtick.color": gray, "ytick.color": gray, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(11.8, 8.1))
    fig.text(.065, .936, "How viewing angle changes sensitivity to pitch bias", fontsize=19, weight="bold")
    fig.text(.065, .896, f"KITTI  /  {len(records):,} Moderate car annotations  /  True pitch +3°  /  Source yaw and dimensions held fixed",
             fontsize=11, color=gray)
    ax = fig.add_axes([.095, .525, .85, .263])
    ax.set_title("Depth tolerance lost when the supplied pitch is 1° too high", fontsize=13, weight="bold", loc="left", pad=17)
    ax.set_ylabel("Loss at 0.70 IoU (cm)")
    for delta, shift, label, color in [(loss, -.105, "Equation 4 with source yaw", teal),
                                       (control, .105, "Camera-frame rotation control", copper)]:
        low, mid, high = np.array([np.percentile(delta[g], [10, 50, 90]) for g in groups]).T
        ax.errorbar(ticks + shift, mid, yerr=[mid - low, high - mid], color=color, capsize=3,
                    marker="o", linestyle="none", label=label, markersize=6)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{a}–{b}°" for a, b in zip(edges, edges[1:])])
    ax.set_xlabel("Acute horizontal angle between the viewing ray and the length of the car")
    ax.set_ylim(-.06, 2.4)
    ax.legend(frameon=False, loc="upper right", fontsize=10)
    fig.text(.094, .413, "Points show medians. Whiskers span the 10th–90th percentiles. Near 0° the camera sees the front or rear of the car.",
             fontsize=10, color=gray)
    lower = fig.add_axes([.095, .142, .85, .184])
    lower.set_title("Change in the number of boxes above 0.70 IoU", fontsize=13, weight="bold", loc="left", pad=14)
    for index, color, label in [(0, ink, "−1° bias"), (2, teal, "+1° bias")]:
        lower.plot(depth, changes[:, index] - changes[:, 1], lw=2, color=color, marker="o", ms=4, label=label)
    lower.set_ylabel("Change vs exact pitch")
    lower.set_xlabel("Depth error imposed on every car along its viewing ray (cm)")
    lower.axhline(0, color="#839ba2", lw=.8)
    lower.legend(frameon=False, loc="upper left", ncol=2)
    lower.set_xticks(depth)
    lower.set_xlim(-1, 81)
    for a in (ax, lower):
        a.grid(color="#e1eaee", axis="y")
        a.set_axisbelow(True)
        a.tick_params(length=0, pad=6)
    fig.text(.065, .038, "The lower panel uses Equation 4. Counts describe controlled geometric threshold crossings. Detector scores and matching are excluded.",
             fontsize=9.5, color=gray)
    assert len(records) == report["count"]
    fig.savefig(OUTPUT / "depth_tolerance.png", dpi=170)
    fig.savefig(OUTPUT / "depth_tolerance.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
