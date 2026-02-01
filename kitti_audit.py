"""Run the pitch-bias study directly on zipped KITTI Object annotations."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from centered_iou import centered_iou, cross_check
from geometry import BIASES, MODES, PITCH, SIGNS, box_iou, check_geometry, rotation


INDEX = Path(__file__).with_name("kitti_frames.csv")
OUT = Path(__file__).with_name("kitti_results")
Q = rotation("x", PITCH)
DEGREE = np.pi / 180
METRICS = ("physical_error_cm", "physical_iou", "incremental_cm", "incremental_iou")
AUDIT_MODES = MODES + ("Eq. 4, length along local z (exploratory)",)


def read_cars(folder, subset):
    """Keep file line numbers for joining individual cars back to annotations."""
    with INDEX.open() as stream:
        frames = [r for r in csv.DictReader(stream) if r["subset"] == subset]
    ids = [row["object_id"] for row in frames]
    if len(set(ids)) != len(ids) or (subset == "val" and len(ids) != 3769):
        raise ValueError("Unexpected frame index")
    labels, matrices, keys = [], [], []
    with ZipFile(folder / "data_object_calib.zip") as cal, ZipFile(folder / "data_object_label_2.zip") as lab:
        for frame in frames:
            name = frame["object_id"] + ".txt"
            lines = cal.read("training/calib/" + name).decode().splitlines()
            p2 = next(line for line in lines if line.startswith("P2:"))
            projection = np.fromstring(p2[3:], sep=" ").reshape(3, 4)
            for line_number, line in enumerate(lab.read("training/label_2/" + name).splitlines(), 1):
                tokens = line.split()
                if tokens[0] == b"Car":
                    keys.append((frame["object_id"], line_number, frame["drive"], int(frame["frame"])))
                    labels.append([float(value) for value in tokens[1:]])
                    matrices.append(projection)
    return frames, keys, np.array(labels), np.array(matrices)


def yaw_basis(radians):
    c, s = np.cos(radians), np.sin(radians)
    basis = np.zeros((len(c), 3, 3))
    basis[:, 0, 0] = basis[:, 2, 2] = c
    basis[:, 1, 1] = 1.
    basis[:, 0, 2], basis[:, 2, 0] = s, -s
    return basis


def car_geometry(labels):
    half = labels[:, [9, 7, 8]] / 2  # KITTI h,w,l to local x,y,z
    centers = labels[:, 10:13].copy()
    centers[:, 1] -= half[:, 1]
    return half, centers, yaw_basis(labels[:, 13])


def moderate_mask(labels):
    return (labels[:, 6] - labels[:, 4] > 25) & (labels[:, 0] <= .3) & (labels[:, 1] <= 1)


def pixel_coordinates(homogeneous):
    return homogeneous[..., :2] / homogeneous[..., 2:]


def project(labels, projection):
    """Return source, tilted, and Eq. 4 corners, each shaped (N, 8, 2)."""
    half, centers, source = car_geometry(labels)
    local = SIGNS * half[:, None]
    points = local @ source.transpose(0, 2, 1) + centers[:, None]
    k = projection[:, :, :3]
    kt = k.transpose(0, 2, 1)
    p = points @ kt + projection[:, None, :, 3]
    source_image = pixel_coordinates(p)

    # P2 = K [I | t]. Apply Q in the left color camera frame.
    inv_k = np.linalg.inv(k)
    translation = (inv_k @ projection[:, :, 3:])[:, :, 0]
    color = points + translation[:, None]
    tilted = color @ Q.T
    target_image = pixel_coordinates(tilted @ kt)
    h = k @ Q @ inv_k
    rays = np.concatenate([source_image, np.ones_like(source_image[..., :1])], axis=2)
    warped = pixel_coordinates(rays @ h.transpose(0, 2, 1))
    valid = (color[:, :, 2].min(axis=1) > 0) & (tilted[:, :, 2].min(axis=1) > 0)
    np.testing.assert_allclose(warped[valid], target_image[valid], atol=1e-8, rtol=0)
    np.testing.assert_allclose(tilted @ Q, color, atol=1e-12, rtol=0)

    target_center = (centers + translation) @ Q.T
    compensated = local @ (source @ Q).transpose(0, 2, 1) + target_center[:, None]
    eq4_image = pixel_coordinates(compensated @ kt)
    max_px = float(np.max(np.abs(warped[valid] - target_image[valid])))
    return source_image, target_image, eq4_image, valid, max_px


def rectangle_iou(corners, boxes):
    lo = corners.min(axis=1)
    hi = corners.max(axis=1)
    intersection = (np.minimum(hi, boxes[:, 2:]) - np.maximum(lo, boxes[:, :2])).clip(min=0)
    shared = intersection.prod(axis=1)
    return shared / ((hi - lo).prod(axis=1) + (boxes[:, 2:] - boxes[:, :2]).prod(axis=1) - shared)


def mean_motion(local, first, second):
    diff = local @ (first - second).transpose(0, 2, 1)
    return 100 * np.linalg.norm(diff, axis=2).mean(axis=1)


def measure(labels):
    half, _, source = car_geometry(labels)
    local = half[:, None] * SIGNS
    truth = Q @ source
    projected = yaw_basis(np.arctan2(-truth[:, 2, 0], truth[:, 0, 0]))
    # Axes follow the identifiers in cars.csv, then construction, bias and metric.
    values = np.empty((len(labels), len(AUDIT_MODES), len(BIASES), len(METRICS)))
    # Re-express the very same upright car with length along +z, then apply
    # the literal local-x pitch. This intentionally changes the physical axis.
    basis = rotation("y", 90)
    np.testing.assert_allclose(source @ basis @ basis.T, source, atol=1e-12)
    for i, bias in enumerate(BIASES):
        pitch = rotation("x", PITCH + bias)
        for mode, yaw in enumerate((source, source, projected, source @ basis)):
            if mode == 0:
                estimate, exact = pitch @ yaw, truth
                before_pitch = local @ yaw.transpose(0, 2, 1)
            elif mode == 3:
                estimate, exact = yaw @ pitch @ basis.T, yaw @ Q @ basis.T
                before_pitch = local @ basis
            else:
                estimate, exact = yaw @ pitch, yaw @ Q
                before_pitch = local
            distance = mean_motion(local, estimate, truth)
            overlap = centered_iou(half, estimate, truth)
            incremental = mean_motion(local, estimate, exact)
            radius = np.linalg.norm(before_pitch[:, :, 1:], axis=2).mean(axis=1)
            analytic = 200 * radius * np.sin(abs(bias) * DEGREE / 2)
            np.testing.assert_allclose(incremental, analytic, atol=1e-10, rtol=0)
            if mode == 0:
                change_iou = overlap
            elif mode == 2:
                # A common left yaw leaves relative overlap invariant.
                change_iou = values[:, 1, i, 3]
            else:
                change_iou = centered_iou(half, estimate, exact)
            values[:, mode, i, :] = np.column_stack((distance, overlap, incremental, change_iou))
        if bias == 0:
            np.testing.assert_allclose(values[:, 0, i, 1], 1, atol=1e-8, rtol=0)
            np.testing.assert_allclose(values[:, :, i, 3], 1, atol=1e-8, rtol=0)
        if bias == -PITCH:
            np.testing.assert_allclose(values[:, 1, i, :2], values[:, 3, i, :2], rtol=0, atol=1e-8)
            np.testing.assert_allclose(values[:, 1, i, :2], values[:, 0, i, :2], rtol=0, atol=1e-8)
        print(f"Measured {bias:+g} degrees", flush=True)
    return values


def verify_overlap(labels, values):
    """Recalculate 100 actual comparisons by enumerating intersection vertices."""
    half, _, source = car_geometry(labels)
    indices = np.random.RandomState(2027).choice(len(labels), 20, replace=False)
    differences = []
    for index in indices:
        truth = Q @ source[index]
        for bias in (-3, -1, 0, 1, 2):
            estimate = source[index] @ rotation("x", PITCH + bias)
            reference = box_iou(estimate, truth, half=half[index])
            differences.append(abs(reference - values[index, 1, BIASES.index(bias), 1]))
    if max(differences) > 1e-8:
        raise ArithmeticError("Independent volume checks disagree")
    return float(max(differences))


def summarize(values, labels, moderate):
    yaw = abs(np.rad2deg(labels[:, 13]))
    groups = {"all": np.ones(len(labels), bool), "moderate": moderate}
    for start in (0, 30, 60, 90, 120, 150):
        groups[f"moderate_abs_yaw_{start}_{start + 30}"] = moderate & (yaw >= start) & (yaw < start + 30)
    with (OUT / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["group", "n", "mode", "bias_deg", "count_iou_below_0.70", "count_error_over_10cm"]
                        + [f"{metric}_p{p}" for metric in METRICS for p in (5, 50, 95)])
        for group, mask in groups.items():
            for j, mode in enumerate(AUDIT_MODES):
                for i, bias in enumerate(BIASES):
                    data = values[mask, j, i]
                    percentiles = np.percentile(data, [5, 50, 95], axis=0)
                    writer.writerow([group, len(data), mode, bias, sum(data[:, 1] < .7), sum(data[:, 0] > 10)]
                                    + list(percentiles.T.round(8).ravel()))


def main(folder):
    check_geometry()
    cross_check()
    frames, keys, labels, p2 = read_cars(folder, "val")
    moderate = moderate_mask(labels)
    source, _, _, valid, max_px = project(labels, p2)
    upright = valid & (labels[:, 0] == 0) & (labels[:, 1] == 0)
    agreement = rectangle_iou(source[upright], labels[upright, 3:7])
    inputs = [INDEX, folder / "data_object_calib.zip", folder / "data_object_label_2.zip"]
    report = {
        "input_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        "validation_frames": len(frames),
        "validation_drives": len(set(row["drive"] for row in frames)),
        "frames_with_cars": len(set(key[0] for key in keys)),
        "cars": len(labels), "moderate_cars": int(moderate.sum()),
        "frames_with_moderate_cars": len(set(key[0] for key, keep in zip(keys, moderate) if keep)),
        "projectable_cars": int(valid.sum()), "projectable_moderate_cars": int((valid & moderate).sum()),
        "max_abs_warp_disagreement_px": max_px,
        "visible_untruncated_projection_count": int(upright.sum()),
        "visible_untruncated_2d_envelope_iou_p05_p50_p95": np.percentile(agreement, [5, 50, 95]).tolist(),
        "true_pitch_degrees": PITCH, "bias_degrees": BIASES, "modes": AUDIT_MODES, "metrics": METRICS,
    }
    print(json.dumps(report, indent=2), flush=True)
    values = measure(labels)
    report["max_abs_iou_disagreement_100_pairs"] = verify_overlap(labels, values)
    exact, plus = BIASES.index(0), BIASES.index(1)
    untreated = BIASES.index(-PITCH)
    primary = values[moderate, 1]
    report["moderate_exact_iou_lower_than_disabled"] = int(
        (primary[:, exact, 1] < primary[:, untreated, 1]).sum())
    report["moderate_lowest_physical_iou_by_mode"] = values[moderate, :, :, 1].min(axis=(0, 2)).tolist()
    OUT.mkdir(exist_ok=True)
    summarize(values, labels, moderate)
    with (OUT / "cars.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["object_id", "label_line", "drive", "raw_frame", "moderate", "yaw_deg",
                         "length_m", "height_m", "width_m", "depth_m", "eq4_error_cm",
                         "eq4_iou", "eq4_plus1_incremental_cm", "eq4_plus1_incremental_iou"])
        for key, keep, label, data in zip(keys, moderate, labels, values):
            writer.writerow([*key, int(keep), round(np.rad2deg(label[13]), 6), *label[[9, 7, 8, 12]],
                             *data[1, exact, :2].round(8), *data[1, plus, 2:].round(8)])
    (OUT / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(OUT / "sweep.npz", values=values, moderate=moderate, yaw_deg=np.rad2deg(labels[:, 13]),
                        biases=BIASES, modes=AUDIT_MODES, metrics=METRICS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path.home() / "Downloads")
    main(parser.parse_args().data)
