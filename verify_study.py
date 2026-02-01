"""Reproduce numerical tests with local KITTI annotations and the public MonoDLE code."""
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

from centered_iou import oriented_iou
from depth_margin import OUTPUT
from detection_eval import Frame, ap40, box_pairs, drive_counts, evaluate, fixed_pairs, overlaps
from detector_study import CONDITIONS, CROP, INDEX, frames_from_cache, image_reader, labels_for_view, read_p2, render_view
from geometry import PITCH, box_iou, check_geometry, rotation
from kitti_audit import Q, car_geometry, moderate_mask, read_cars


def numeric_tests(data):
    check_geometry()
    rng = np.random.RandomState(2027)
    half = rng.uniform(.5, 2.5, size=(2, 100, 3))
    delta = rng.uniform(-2.5, 2.5, size=(100, 3))
    bases = np.array([rotation("x", p) @ rotation("y", y)
                      for p, y in rng.uniform(-180, 180, size=(200, 2))]).reshape(2, 100, 3, 3)
    fast = oriented_iou(half[0], bases[0], half[1], bases[1], delta)
    slow = [box_iou(a, b, offset=d, half=h, half_b=k)
            for a, b, d, h, k in zip(*bases, delta, *half)]
    np.testing.assert_allclose(fast, slow, atol=1e-12, rtol=0)
    print("Max absolute IoU difference on 100 displaced unequal boxes", max(abs(fast - slow)))

    _, keys, labels, p2 = read_cars(data, "val")
    mask = moderate_mask(labels)
    keys = [key for key, good in zip(keys, mask) if good]
    half, centers, yaw = car_geometry(labels[mask])
    with (OUTPUT / "depth_limits.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(keys) == 7874
    residuals = []
    for i in np.random.RandomState(2027).choice(len(rows), 40, replace=False):
        row = rows[i]
        assert (row["object_id"], int(row["label_line"])) == keys[i][:2]
        k = p2[mask][i]
        c = Q @ (centers[i] + np.linalg.solve(k[:, :3], k[:, 3]))
        for bias in (-1, 0, 1):
            dz = float(row[f"limit_cm_bias_{bias:+d}"]) / 100
            estimate = yaw[i] @ rotation("x", PITCH + bias)
            iou = box_iou(Q @ yaw[i], estimate, offset=dz * c / c[2], half=half[i])
            residuals.append(abs(iou - .7))
    assert max(residuals) < 6e-8
    print("Max absolute IoU residual at 120 depth boundaries", max(residuals))


def check_views(data, preview):
    with INDEX.open() as stream:
        rows = [row for row in csv.DictReader(stream) if row["subset"] == "preview"]
    total = 0
    with ZipFile(data / "data_object_label_2.zip") as lab, ZipFile(data / "data_object_calib.zip") as calib, \
            image_reader(data, preview) as read:
        for row in rows:
            name = row["object_id"]
            p2 = read_p2(calib, name)
            lines = lab.read("training/label_2/" + name + ".txt").splitlines()
            image = read(row)
            size = image.shape[1], image.shape[0]
            x, y = (np.asarray(size) - CROP) // 2
            cohort = None
            for view in ("crop", "pitch"):
                small, camera = render_view(image, p2, view)
                padded, full = render_view(image, p2, view + "_pad")
                np.testing.assert_array_equal(padded[y:y+CROP[1], x:x+CROP[0]], small)
                np.testing.assert_allclose(full[:2] - np.array([[x], [y]]) * full[2], camera[:2])
                gt, ignored, _ = labels_for_view(lines, p2, size, view)
                restored, other, _ = labels_for_view(lines, p2, size, view + "_pad")
                np.testing.assert_array_equal(ignored, other)
                np.testing.assert_allclose(restored[:, 3:7] - np.tile([x, y], 2), gt[:, 3:7])
                np.testing.assert_allclose(restored[:, 7:], gt[:, 7:])
                if cohort is None:
                    cohort = ignored
                np.testing.assert_array_equal(cohort, ignored)
            total += int((~cohort).sum())
    assert len(rows) == 51 and total == 133
    print("Matched support and camera geometry passed for 51 pilot frames")


def reference_functions(source):
    # Only the pinned upstream routines, without Numba decorators or GPU imports.
    with ZipFile(source) as archive:
        path = next(p for p in archive.namelist() if p.endswith("/kitti_eval_python/eval.py"))
        code = archive.read(path)
    if hashlib.sha256(code).hexdigest() != "76cfabfcc7274f08e39681017903d726e50713d785f0fd186423c3ba04e98602":
        raise ValueError("Use the MonoDLE source revision in DEPTH_SENSITIVITY.md")
    names = {"clean_data", "compute_statistics_jit", "get_thresholds", "get_mAP_R40"}
    tree = ast.parse(code)
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    for node in tree.body:
        node.decorator_list = []
    namespace = {"np": np}
    exec(compile(tree, path, "exec"), namespace)
    return SimpleNamespace(**{name: namespace[name] for name in names})


def evaluation_test(data, source):
    reference = reference_functions(source)
    rng = np.random.RandomState(2027)
    frames, inputs = [], []
    with INDEX.open() as stream, ZipFile(data / "data_object_calib.zip") as calib, \
            ZipFile(data / "data_object_label_2.zip") as labels:
        for row in csv.DictReader(stream):
            if row["subset"] != "val":
                continue
            name = row["object_id"]
            lines = labels.read("training/label_2/" + name + ".txt").splitlines()
            classes = [l.split()[0].decode() for l in lines if l.split()[0] in (b"Car", b"Van")]
            gt, ignored, pose = labels_for_view(lines, read_p2(calib, name), None, "native")
            # Missing, duplicate and imperfect boxes plus a false positive even in empty frames.
            pred = gt[rng.random_sample(len(gt)) < .75].copy()
            pred = np.concatenate([pred, pred[:1]])
            pred[:, 10:13] += rng.normal(0, [.08, .06, .41], (len(pred), 3))
            pred[:, 7:10] *= rng.uniform(.94, 1.06, (len(pred), 3))
            pred[:, 13] += rng.normal(0, .055, len(pred))
            pred = np.vstack([pred, [0, 0, 0, 1, 10, 61, 65, 1.5, 1.65, 4, 8, 1, 13, .7]])
            pred = np.column_stack([pred, rng.uniform(.01, 1, len(pred)).round(2)])
            frames.append(Frame(name, row["drive"], gt, ignored, pred, pose))
            ann = dict(name=classes, bbox=gt[:, 3:7], occluded=gt[:, 1], truncated=gt[:, 0])
            det = dict(name=["Car"] * len(pred), bbox=pred[:, 3:7])
            _, ig, idt, _ = reference.clean_data(ann, det, 0, 1)
            np.testing.assert_array_equal(ig, ignored)
            inputs.append((gt[:, [3, 4, 5, 6, 2]], pred[:, [3, 4, 5, 6, 2, -1]],
                           np.array(ig), np.array(idt), np.empty((0, 4)), 2, .7))
    pairs = box_pairs(frames)
    iou, bounds = overlaps(pairs, 0), pairs[-1]
    totals, counts = drive_counts(frames, bounds, iou)
    assert len(frames) == 3769 and totals.sum() == 7874
    ours = ap40(totals.sum(), counts.sum(axis=0))
    expected = reference_ap(reference, frames, inputs, iou, bounds, totals.sum())
    np.testing.assert_allclose(ours, expected, atol=1e-10, rtol=0)
    print("AP40 difference from upstream, same IoU matrices, simulated detections", ours - expected)
    for frame in frames:
        frame.pred = np.column_stack([frame.gt[~frame.ignored], np.ones((~frame.ignored).sum())])
    np.testing.assert_allclose(evaluate(frames, [0], 0)[0][0], 100.)
    print("Ground truth as predictions passed")


def reference_ap(reference, frames, inputs, iou, bounds, total):
    scores, args = [], []
    for frame, entry, start, stop in zip(frames, inputs, bounds, bounds[1:]):
        inp = (iou[start:stop].reshape(len(frame.gt), len(frame.pred)).T,) + entry
        args.append(inp)
        scores.extend(reference.compute_statistics_jit(*inp)[-1])
    precision = np.zeros(41)
    for i, cutoff in enumerate(reference.get_thresholds(np.array(scores), total)):
        confusion = np.array([reference.compute_statistics_jit(*inp, thresh=cutoff, compute_fp=True)[:2]
                              for inp in args]).sum(axis=0)
        precision[i] = confusion[0] / confusion.sum()
    return reference.get_mAP_R40(np.maximum.accumulate(precision[::-1])[::-1])


def check_predictions(data, source, run, cache=None, rows=None, views=CONDITIONS):
    reference = reference_functions(source)
    if rows is None:
        with INDEX.open() as stream:
            rows = [r for r in csv.DictReader(stream) if r["subset"] == "preview"]
    if cache is None:
        cache = run
    residuals = []
    num_scores = 0
    for view in views:
        frames = frames_from_cache(data, cache / view, rows, view)
        pairs = box_pairs(frames)
        selected = fixed_pairs(frames, pairs)
        gt, pred, pose, bounds = pairs
        a, ca, ba = car_geometry(gt[selected])
        b, cb, bb = car_geometry(pred[selected])
        inputs = [(f.gt[:, [3, 4, 5, 6, 2]], f.pred[:, [3, 4, 5, 6, 2, -1]],
                   f.ignored.astype(int), (abs(f.pred[:, 6] - f.pred[:, 4]) < 25).astype(int),
                   np.empty((0, 4)), 2, .7) for f in frames]
        total = sum((~f.ignored).sum() for f in frames)
        summary = json.loads((run / (view + ".json")).read_text())
        for result in summary["conditions"]:
            angle = result["supplied_pitch_deg"]
            values = overlaps(pairs, angle)
            if view in ("pitch_pad", "native") and angle in (0, 3, 4, 5):
                check = [box_iou(p @ u, v @ rotation("x", angle), y - x, h, k)
                         for p, u, v, x, y, h, k in zip(pose[selected], ba, bb, ca, cb, a, b)]
                residuals.extend(abs(values[selected] - check))
            expected = reference_ap(reference, frames, inputs, values, bounds, total)
            np.testing.assert_allclose(expected, result["ap40"], atol=1e-10, rtol=0)
            num_scores += 1
        print(view, "AP checks passed")
    assert max(residuals) < 1e-10
    print("Maximum IoU discrepancy on", len(residuals), "detector pairs", max(residuals))
    return dict(ap_checks=num_scores, iou_checks=len(residuals), max_iou_error=float(max(residuals)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path.home() / "Downloads")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--pilot-results", type=Path)
    args = parser.parse_args()
    numeric_tests(args.data)
    evaluation_test(args.data, args.source or args.data / "monodle-main.zip")
    if args.preview:
        check_views(args.data, args.preview)
    if args.pilot_results:
        check_predictions(args.data, args.source or args.data / "monodle-main.zip", args.pilot_results)
