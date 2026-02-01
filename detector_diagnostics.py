"""Analyze fixed 2D pairs separately from end-to-end AP using saved predictions."""
import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from centered_iou import oriented_iou
from detection_eval import box_pairs, fixed_pairs
from detector_study import CONDITIONS, frames_from_cache, read_p2, summarize, write_json
from geometry import BIASES, PITCH, rotation
from kitti_audit import INDEX, car_geometry


def percentile(values):
    return np.percentile(values, [10, 50, 90]).tolist() if len(values) else None


def measures(frames, condition, translations):
    pairs = box_pairs(frames)
    indices = fixed_pairs(frames, pairs)
    if not len(indices):
        raise ValueError(f"No fixed 2D matches for {condition}")
    gt, pred, pose, bounds = pairs
    ha, ca, ba = car_geometry(gt[indices])
    hb, cb, bb = car_geometry(pred[indices])
    truth = pose[indices] @ ba
    frame_ids = np.searchsorted(bounds, indices, side="right") - 1
    label_ids, pred_ids = np.divmod(indices - bounds[frame_ids],
                                   np.array([len(frames[i].pred) for i in frame_ids]))
    keys = [(frames[i].name, int(j)) for i, j in zip(frame_ids, label_ids)]
    assert len(set(keys)) == len(keys)
    # The same reference-frame translation is used for tilted label centers.
    rays = ca + np.stack([translations[name] for name, _ in keys])
    local = np.abs((rays[:, None] @ truth)[:, 0])
    aspect = np.rad2deg(np.arctan2(local[:, 2], local[:, 0]))
    offset = cb - ca
    tilted = condition.startswith("pitch")
    z_err = offset[:, 2]
    result = {"pairs": len(indices), "signed_depth_error_m_p10_p50_p90": percentile(z_err),
              "median_abs_depth_error_m": float(np.median(abs(z_err))),
              "within_40cm": int((abs(z_err) <= .4).sum()), "sweep": []}
    records = []
    baseline = PITCH if tilted else 0
    for treatment, delta in [("model", offset), ("label_center", np.zeros_like(offset))]:
        def score(bias):
            return oriented_iou(ha, truth, hb, bb @ rotation("x", baseline + bias), delta)
        exact = score(0)
        for bias in (BIASES if tilted else [0]):
            iou = score(bias)
            diff = iou - exact
            result["sweep"].append({
                "center": treatment, "bias_deg": bias,
                "above_070": int((iou > .70).sum()),
                "lost": int(((iou <= .70) & (exact > .70)).sum()),
                "gained": int(((iou > .70) & (exact <= .70)).sum()),
                "above_0": int((iou > 1e-10).sum()),
                "iou_p10_p50_p90": percentile(iou),
                "paired_change_p10_p50_p90": percentile(diff),
                "largest_abs_change": float(np.max(abs(diff)))})
            for i, (name, label_id) in enumerate(keys):
                records.append(dict(view=condition, object_id=name, car_van_index=label_id,
                                    prediction_index=int(pred_ids[i]), center=treatment, bias_deg=bias,
                                    aspect_deg=aspect[i], gt_z_m=ca[i, 2], predicted_z_m=cb[i, 2],
                                    score=pred[indices[i], -1], iou=iou[i], change=diff[i]))
    return result, records, dict(zip(keys, z_err))


def analyze(data, root, cache=None):
    cache = root if cache is None else cache
    run = json.loads((root / "manifest.json").read_text())
    with INDEX.open() as stream:
        rows = [row for row in csv.DictReader(stream) if row["subset"] == run["cohort"]]
    if "object_ids" in run:
        by_id = {r["object_id"]: r for r in rows}
        rows = [by_id[name] for name in run["object_ids"]]
    else:
        rows = rows[:run["frames"]]
    if len(rows) != run["frames"] or len({r["object_id"] for r in rows}) != len(rows):
        raise ValueError("Frame manifest mismatch")
    translations = {}
    with ZipFile(data / "data_object_calib.zip") as calib:
        for row in rows:
            name = row["object_id"]
            p = read_p2(calib, name)
            translations[name] = np.linalg.solve(p[:, :3], p[:, 3])
    records, metrics, depth = [], {}, {}
    eligibility = None
    for view in CONDITIONS:
        frames = frames_from_cache(data, cache / view, rows, view)
        if view != "native":
            eligible = [(f.name, j) for f in frames for j in np.flatnonzero(~f.ignored)]
            if eligibility is not None:
                assert eligible == eligibility
            eligibility = eligible
        summary, pairs, depths = measures(frames, view, translations)
        report = json.loads((root / (view + ".json")).read_text())
        assert summary["pairs"] == report["paired_cars"]
        for r, detail in zip(report["conditions"], summary["sweep"]):
            np.testing.assert_allclose(r["paired_iou_median"], detail["iou_p10_p50_p90"][1], atol=1e-10)
            assert (r["lost_at_070"], r["gained_at_070"]) == (detail["lost"], detail["gained"])
        records.extend(pairs)
        metrics[view], depth[view] = summary, depths
    shared = sorted(set.intersection(*(set(d) for d in depth.values())))
    commons = set(shared)
    for row in records:
        row["shared_across_views"] = int((row["object_id"], row["car_van_index"]) in commons)
    common = {"count": len(shared), "signed_depth_error_m_p10_p50_p90": {},
              "median_abs_depth_error_m": {}, "paired_delta_from_native_m_p10_p50_p90": {}}
    if shared:
        for view in CONDITIONS:
            z = np.asarray([depth[view][k] for k in shared])
            common["signed_depth_error_m_p10_p50_p90"][view] = percentile(z)
            common["median_abs_depth_error_m"][view] = float(np.median(abs(z)))
            common["paired_delta_from_native_m_p10_p50_p90"][view] = percentile(
                z - [depth["native"][k] for k in shared])
    write_json(root / "diagnostics.json", dict(shared=common, views=metrics))
    print("Depth on the intersection of fixed matches", common)
    if run["pilot"] or run.get("check_3d_precision"):
        # Post hoc check prompted by a near-threshold pair in the rounded output.
        precision = {}
        for view in CONDITIONS:
            frames = frames_from_cache(data, cache / view, rows, view, unrounded_3d=True)
            report = summarize(frames, view, True)
            details, raw, _ = measures(frames, view, translations)
            assert report["paired_cars"] == metrics[view]["pairs"]
            report["model_pairs"] = [s for s in details["sweep"] if s["center"] == "model"]
            rounded = [p for p in records if p["view"] == view]
            for a, b in zip(rounded, raw):
                assert all(a[k] == b[k] for k in ("object_id", "car_van_index", "prediction_index",
                                                 "center", "bias_deg", "score"))
                a["iou_unrounded_3d"] = b["iou"]
            precision[view] = report
        write_json(root / "unrounded_3d.json", precision)
    with (root / "matched_boxes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path.home() / "Downloads")
    parser.add_argument("--run", type=Path, default=Path("detector_results/preview_51"))
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    analyze(args.data, args.run, args.cache)
