"""How much optical depth error can a fixed image ray tolerate at IoU 0.70?"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from centered_iou import oriented_iou
from geometry import PITCH, rotation
from kitti_audit import Q, car_geometry, moderate_mask, read_cars


OUTPUT = Path(__file__).with_name("depth_results")
LIMIT = .70
BIASES = (-3, -1, 0, 1)


def depth_limit(half, truth, estimate, ray):
    """Bracket the 0.70 crossing for a shift of delta_z * ray, with ray_z = 1."""
    def overlap(distance):
        return oriented_iou(half, truth, half, estimate, ray * distance[:, None])

    # Both boxes are centrally symmetric. Intersection along a translation
    # line is even and nonincreasing away from the common-center maximum.
    lo = np.zeros(len(half))
    hi = 2 * np.linalg.norm(half, axis=1)
    if not (np.all(overlap(lo) > LIMIT) and np.all(overlap(hi) < LIMIT)):
        raise ValueError("Depth search must bracket the requested overlap")
    for _ in range(27):
        mid = (lo + hi) / 2
        inside = overlap(mid) > LIMIT
        lo = np.where(inside, mid, lo)
        hi = np.where(inside, hi, mid)
    result = (lo + hi) / 2
    np.testing.assert_allclose(overlap(result), overlap(-result), atol=1e-8, rtol=0)
    return result, float((hi - lo).max())


def main(folder):
    _, keys, labels, projections = read_cars(folder, "val")
    mask = moderate_mask(labels)
    labels = labels[mask]
    half, centers, yaw = car_geometry(labels)
    p2 = projections[mask]
    t = (np.linalg.inv(p2[:, :, :3]) @ p2[:, :, 3:])[:, :, 0]
    target = (centers + t) @ Q.T
    rays = target / target[:, 2:]
    truth = Q @ yaw
    # Acute angle in the car's horizontal plane. Alignment includes both
    # head-on and rear views and accounts for off-center cars.
    local_ray = np.abs((rays[:, None] @ truth)[:, 0])
    aspect = np.rad2deg(np.arctan2(local_ray[:, 2], local_ray[:, 0]))
    results, limits = {}, []
    for bias in BIASES:
        estimate = yaw @ rotation("x", PITCH + bias)
        depth, width = depth_limit(half, truth, estimate, rays)
        results[bias] = depth
        limits.append(width)
        print(f"Bias {bias:+d}°, median tolerated |depth error| {np.median(depth)*100:.3f} cm", flush=True)

    camera_frame = {}
    for bias in (0, 1):
        estimate = rotation("x", PITCH + bias) @ yaw
        camera_frame[bias], width = depth_limit(half, truth, estimate, rays)
        limits.append(width)
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / "depth_limits.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["object_id", "label_line", "drive", "yaw_deg", "target_z_m", "aspect_deg"] +
                        [f"limit_cm_bias_{b:+d}" for b in BIASES] +
                        ["camera_frame_exact_cm", "camera_frame_plus1_cm"])
        subset = [key for key, ok in zip(keys, mask) if ok]
        for i, key in enumerate(subset):
            writer.writerow([*key[:3], np.rad2deg(labels[i, 13]), target[i, 2], aspect[i]] +
                            [round(100 * results[b][i], 5) for b in BIASES] +
                            [round(100 * camera_frame[b][i], 5) for b in (0, 1)])
    report = {"count": len(half), "true_pitch_deg": PITCH, "threshold": LIMIT,
              "maximum_bracket_mm": 1000 * max(limits), "bias_deg": {}}
    for bias, depths in results.items():
        delta = (depths - results[0]) * 100
        report["bias_deg"][bias] = {
            "margin_cm_p05_p50_p95": np.percentile(100 * depths, [5, 50, 95]).tolist(),
            "paired_delta_cm_p05_p50_p95": np.percentile(delta, [5, 50, 95]).tolist(),
            "decrease_over_1cm": int(sum(delta < -1)), "increase_over_1cm": int(sum(delta > 1)),
        }
    report["exploratory_aspect"] = {}
    drives = np.array([key[2] for key in subset])
    drive_differences = []
    loss = (results[0] - results[1]) * 100
    for drive in np.unique(drives):
        aligned = loss[(drives == drive) & (aspect < 5)]
        other = loss[(drives == drive) & (aspect >= 5)]
        if min(len(aligned), len(other)) >= 10:
            drive_differences.append(np.median(aligned) - np.median(other))
    report["drives_with_10_per_group"] = len(drive_differences)
    report["drives_larger_loss_under_5"] = int((np.array(drive_differences) > 0).sum())
    for group, mask in (("all", np.ones(len(half), bool)), ("under_5", aspect < 5), ("at_least_5", aspect >= 5)):
        change = 100 * (results[1] - results[0])[mask]
        control = 100 * (camera_frame[1] - camera_frame[0])[mask]
        report["exploratory_aspect"][group] = {
            "n": int(mask.sum()), "loss_over_1cm": int((change < -1).sum()),
            "median_change_cm": float(np.median(change)),
            "median_exact_cm": float(100 * np.median(results[0][mask])),
            "median_relative_change_pct": float(np.median(change / results[0][mask])),
            "control_median_change_cm": float(np.median(control)),
            "control_loss_over_1cm": int((control < -1).sum()),
        }
    (OUTPUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path.home() / "Downloads")
    main(parser.parse_args().data)
