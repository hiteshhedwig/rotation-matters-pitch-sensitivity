"""Reproduce paired angular sensitivity, threshold transitions and eligibility by aspect."""
import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from detector_diagnostics import analyze
from detector_study import frames_from_cache, read_p2, write_json
from heldout import INPUT, OUT, PRED, SOURCE, BIASES, selections
from kitti_audit import car_geometry
from verify_study import check_predictions


def eligibility(data, rows):
    """Join each Car/Van row to the original 1-based KITTI label line and the geometry audit."""
    frames = frames_from_cache(data, PRED / "pitch_pad", rows, "pitch_pad")
    with Path("depth_results/depth_limits.csv").open() as f:
        controls = {(r["object_id"], int(r["label_line"])): r for r in csv.DictReader(f)}
    eligible = {}
    with ZipFile(data / "data_object_label_2.zip") as lab, ZipFile(data / "data_object_calib.zip") as cal:
        for frame in frames:
            lines = lab.read(f"training/label_2/{frame.name}.txt").splitlines()
            numbers = [i for i, line in enumerate(lines, 1) if line.split()[0] in (b"Car", b"Van")]
            p = read_p2(cal, frame.name)
            _, c, yaw = car_geometry(frame.gt)
            rays = c + np.linalg.solve(p[:, :3], p[:, 3])
            local = np.abs((rays[:, None] @ (frame.pose @ yaw))[:, 0])
            aspects = np.rad2deg(np.arctan2(local[:, 2], local[:, 0]))
            for i in np.flatnonzero(~frame.ignored):
                row = controls[frame.name, numbers[i]]
                np.testing.assert_allclose(aspects[i], float(row["aspect_deg"]), atol=1e-9, rtol=0)
                eligible[frame.name, int(i)] = dict(
                    drive=frame.drive, label_line=numbers[i], aspect_deg=float(aspects[i]),
                    geometric_loss_mm=10 * (float(row["limit_cm_bias_+0"]) - float(row["limit_cm_bias_+1"])))
    return eligible


def category(a):
    return "under_5" if a < 5 else "at_least_5"


def transition_summary(records, eligible):
    groups = []
    for group in ("all", "under_5", "at_least_5"):
        keys = {k for k, v in eligible.items() if group == "all" or category(v["aspect_deg"]) == group}
        for center in ("model", "label_center"):
            pairs = {(r["object_id"], int(r["car_van_index"]), float(r["bias_deg"])): r
                     for r in records if r["center"] == center}
            kept = sorted(k for k in keys if (*k, 0) in pairs)
            if not kept:
                continue
            drives = {eligible[k]["drive"] for k in kept}
            for bias in BIASES:
                for precision, col in [("export", "iou"), ("unrounded", "iou_unrounded_3d")]:
                    def ious_at(b):
                        return np.array([float(pairs[(*k, b)][col]) for k in kept])
                    exact = ious_at(0)
                    biased = ious_at(bias)
                    diff = biased - exact
                    groups.append(dict(aspect_group=group, center=center, precision=precision, bias_deg=bias,
                        eligible=len(keys), paired=len(kept), drives_with_pairs=len(drives),
                        paired_median_geometry_loss_plus1_mm=float(np.median(
                            [eligible[k]["geometric_loss_mm"] for k in kept])),
                        median_iou=float(np.median(biased)), median_paired_delta=float(np.median(diff)),
                        median_abs_delta=float(np.median(abs(diff))), max_abs_delta=float(np.max(abs(diff))),
                        above_070=int(sum(biased > .7)), below_050_both=int(sum((exact < .50) & (biased < .50))),
                        zero_at_exact=int(sum(exact < 1e-10)), lost=int(sum((exact > .7) & (biased <= .7))),
                        gained=int(sum((exact <= .7) & (biased > .7)))))
    return groups


def write_table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(data, group):
    root = OUT / group
    rows = selections(group)
    analyze(data, root, PRED)
    eligible = eligibility(data, rows)
    with (root / "matched_boxes.csv").open() as f:
        records = [r for r in csv.DictReader(f) if r["view"] == "pitch_pad"]
    for r in records:
        key = (r["object_id"], int(r["car_van_index"]))
        assert abs(float(r["aspect_deg"]) - eligible[key]["aspect_deg"]) < 1e-9
    summary = transition_summary(records, eligible)
    write_table(root / "aspect_summary.csv", summary)
    rounded = json.loads((root / "pitch_pad.json").read_text())
    unrounded = json.loads((root / "unrounded_3d.json").read_text())["pitch_pad"]
    assert len(eligible) == rounded["targets"]
    for report, prec in [(rounded, "export"), (unrounded, "unrounded")]:
        all_pairs = [s for s in summary if s["aspect_group"] == "all" and s["center"] == "model"
                     and s["precision"] == prec]
        for result, agg in zip(report["conditions"], all_pairs):
            assert result["lost_at_070"] == agg["lost"] and result["gained_at_070"] == agg["gained"]
            assert result["supplied_pitch_deg"] == agg["bias_deg"] + 3
    matched = {}
    transitions = []
    for r in records:
        if r["center"] != "model":
            continue
        key = (r["object_id"], int(r["car_van_index"]))
        matched.setdefault(key, {})[float(r["bias_deg"])] = r
    for key, values in matched.items():
        for b in BIASES:
            old, new = values[0], values[b]
            first, second = float(old["iou"]), float(new["iou"])
            raw_0, raw_1 = float(old["iou_unrounded_3d"]), float(new["iou_unrounded_3d"])
            if ((first > .7) != (second > .7)) or ((raw_0 > .7) != (raw_1 > .7)):
                transitions.append(dict(object_id=key[0], car_van_index=key[1], **eligible[key], bias_deg=b,
                    score=new["score"], export_exact=first, export_biased=second,
                    raw_exact=raw_0, raw_biased=raw_1))
    def priority(k):
        v0, v1 = [float(matched[k][b]["iou"]) for b in (0, 1)]
        return ((v0 > .7) == (v1 > .7), abs(v0 - .7), k)
    key = min(matched, key=priority)
    info = dict(object_id=key[0], car_van_index=key[1], prediction_index=int(matched[key][0]["prediction_index"]),
                **eligible[key], sweep={b:{k:float(matched[key][b][k]) for k in ("iou","iou_unrounded_3d")}
                                        for b in BIASES})
    write_json(root / "case.json", info)
    write_json(root / "transitions.json", transitions)
    write_table(root / "eligible.csv", [
        dict(object_id=k[0],car_van_index=k[1],**v,paired=int(k in matched)) for k,v in sorted(eligible.items())])
    for s in summary:
        if s["bias_deg"] == 1 and s["precision"] == "export" and s["center"] == "model":
            print(group, s)
    checks = check_predictions(data, data / SOURCE, root, PRED, rows)
    write_json(root / "checks.json", checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="+", choices=["spread", "drive14", "full"])
    parser.add_argument("--data", type=Path, default=INPUT)
    args = parser.parse_args()
    for group in args.groups:
        report(args.data, group)
