"""Run or resume the KITTI MonoDLE pitch study. All inputs stay local."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
from contextlib import contextmanager
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from detection_eval import Frame, evaluate
from geometry import BIASES, PITCH
from kitti_audit import INDEX, Q, moderate_mask, pixel_coordinates


CROP = (940, 282)
CONDITIONS = ("native", "crop", "pitch", "crop_pad", "pitch_pad")
REPLICATES = 1000


def view_transform(size, p2, condition):
    """Return source-to-output homography and the virtual rectified camera."""
    if condition == "native":
        return np.eye(3), p2
    offset = (np.asarray(size) - CROP) // 2
    translate = np.eye(3)
    translate[:2, 2] = -offset
    k = p2[:, :3]
    h = translate
    if condition == "pitch":
        h = translate @ k @ Q @ np.linalg.inv(k)
    # A homography maps a convex rectangle to a quadrilateral while the
    # denominator stays positive. Verify all four output corners have support.
    w, hgt = CROP
    corners = np.array([[0, 0, 1], [w-1, 0, 1], [w-1, hgt-1, 1], [0, hgt-1, 1]])
    back = corners @ np.linalg.inv(h).T
    bounds = pixel_coordinates(back)
    if np.any(back[:, 2] <= 0) or np.any(bounds < 0) or np.any(bounds > np.asarray(size) - 1):
        raise ValueError(f"Unsupported crop for {size}")
    return h, translate @ p2


def render_view(image, projection, condition):
    """Matched pixels, either enlarged by the input affine or padded back to native scale."""
    if condition == "native":
        return image, projection
    size = image.shape[1], image.shape[0]
    transform, camera = view_transform(size, projection, condition.split("_")[0])
    visible = cv2.warpPerspective(image, transform, CROP)
    if condition.endswith("_pad"):
        x, y = (np.asarray(size) - CROP) // 2
        padded = np.zeros_like(image)
        padded[y:y+CROP[1], x:x+CROP[0]] = visible
        return padded, projection
    return visible, camera


def rectangles(boxes, homography):
    corners = boxes[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 4, 2)
    points = np.concatenate([corners, np.ones((*corners.shape[:2], 1))], axis=2)
    xy = pixel_coordinates(points @ homography.T)
    return np.column_stack([xy.min(axis=1), xy.max(axis=1)])


def labels_for_view(lines, p2, size, condition):
    rows = [line.split() for line in lines if line.split()[0] in (b"Car", b"Van")]
    labels = np.array([row[1:] for row in rows], dtype=float).reshape(-1, 14)
    ignored = np.array([row[0] == b"Van" for row in rows], bool) | ~moderate_mask(labels)
    pose = np.eye(3)
    if condition == "native":
        return labels, ignored, pose
    padded = condition.endswith("_pad")
    condition = condition.split("_")[0]
    # The matched crop cohort excludes objects touching a new border in either
    # view. Keep difficult cars and vans as ignored GT for KITTI matching.
    for view in ("crop", "pitch"):
        transform, _ = view_transform(size, p2, view)
        boxes = rectangles(labels[:, 3:7], transform)
        ignored |= (boxes[:, :2] < 0).any(axis=1) | (boxes[:, 2:] > np.subtract(CROP, 1)).any(axis=1)
        ignored |= boxes[:, 3] - boxes[:, 1] <= 25
        if condition == view:
            current = boxes
    labels[:, 3:7] = np.clip(current, 0, np.tile(np.subtract(CROP, 1), 2))
    if padded:
        labels[:, 3:7] += np.tile((np.asarray(size) - CROP) // 2, 2)
    if condition == "pitch":
        pose = Q
        translation = np.linalg.solve(p2[:, :3], p2[:, 3])
        centers = labels[:, 10:13].copy()
        centers[:, 1] -= labels[:, 7] / 2
        # Store centers in the decoder's reference frame. The input format uses
        # a half-height offset which car_geometry removes before orienting corners.
        labels[:, 10:13] = (centers + translation) @ Q.T - translation
        labels[:, 11] += labels[:, 7] / 2
    return labels, ignored, pose


def read_p2(calib, name):
    lines = calib.read(f"training/calib/{name}.txt").splitlines()
    row = next(line for line in lines if line.startswith(b"P2:"))
    return np.fromstring(row[3:], sep=" ").reshape(3, 4)


@contextmanager
def image_reader(data, preview):
    if preview is not None:
        clip = cv2.VideoCapture(str(preview))
        try:
            if int(clip.get(cv2.CAP_PROP_FRAME_COUNT)) != 108:
                raise ValueError("Expected drive 2011_09_26_0001 with 108 frames")
            def read_clip(row):
                clip.set(cv2.CAP_PROP_POS_FRAMES, int(row["frame"]))
                ok, image = clip.read()
                if not ok:
                    raise ValueError(f"Missing video frame {row['frame']}")
                return image
            yield read_clip
        finally:
            clip.release()
    else:
        with ZipFile(data / "data_object_image_2.zip") as images:
            def read_png(row):
                buf = images.read(f"training/image_2/{row['object_id']}.png")
                return cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
            yield read_png


def write_json(path, payload):
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    staging.replace(path)


def frames_from_cache(data, path, rows, condition, unrounded_3d=False):
    frames = []
    with ZipFile(data / "data_object_calib.zip") as calib, ZipFile(data / "data_object_label_2.zip") as lab:
        for row in rows:
            name = row["object_id"]
            record = json.loads((path / f"{name}.json").read_text())
            lines = lab.read(f"training/label_2/{name}.txt").splitlines()
            gt, ignored, pose = labels_for_view(lines, read_p2(calib, name), record["size"], condition)
            pred = np.asarray(record["predictions"], dtype=float).reshape(-1, 15)
            if unrounded_3d:
                raw = np.asarray(record["decoded"], dtype=float).reshape(-1, 15)
                # Isolate precision of the 3D geometry, leaving 2D matches and scores untouched.
                pred[:, 7:14] = raw[:, 7:14]
            if not np.isfinite(pred).all() or np.any(pred[:, 7:10] <= 0):
                raise ValueError(f"Invalid prediction in {name}")
            frames.append(Frame(name, row["drive"], gt, ignored, pred, pose))
    return frames


def summarize(frames, condition, pilot):
    tilted = condition.startswith("pitch")
    biases = BIASES if tilted else [0]
    angles = [PITCH + b for b in biases] if tilted else [0]
    results = evaluate(frames, angles, 0 if pilot else REPLICATES)
    ref, draws, baseline = results[biases.index(0)]
    n_gt = int(sum((~f.ignored).sum() for f in frames))
    if not n_gt:
        raise ValueError("No eligible GT")
    report = {"images": len(frames), "targets": n_gt, "predictions": sum(len(f.pred) for f in frames),
              "paired_cars": len(baseline), "conditions": []}
    for angle, (score, sample, paired) in zip(angles, results):
        stats = {"supplied_pitch_deg": angle, "ap40": score, "change_pp": score - ref,
                 "paired_iou_median": float(np.median(paired)) if len(paired) else None,
                 "lost_at_070": int(((paired <= .7) & (baseline > .7)).sum()),
                 "gained_at_070": int(((paired > .7) & (baseline <= .7)).sum()),
                 "below_050_both": int(((paired < .5) & (baseline < .5)).sum())}
        if len(sample):
            stats["change_95pct_interval_pp"] = np.percentile(sample - draws, [2.5, 97.5]).tolist()
        report["conditions"].append(stats)
    return report


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def main(args):
    import torch
    if args.source is None:
        args.source = args.data / "monodle-main.zip"
    with ZipFile(args.source) as archive:
        split = next(name for name in archive.namelist() if name.endswith("/data/KITTI/ImageSets/val.txt"))
        with INDEX.open() as stream:
            expected = [r["object_id"] for r in csv.DictReader(stream) if r["subset"] == "val"]
        if archive.read(split).decode().splitlines() != expected:
            raise ValueError("Validation IDs differ from the supplied MonoDLE source")
        revision = archive.comment.decode()
    subset = "preview" if args.preview else "val"
    with INDEX.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["subset"] == subset]
    if args.limit:
        rows = rows[:args.limit]
    pilot = subset == "preview" or len(rows) != 3769
    output = args.output / (subset + "_" + str(len(rows)))
    images = args.preview or args.data / "data_object_image_2.zip"
    files = [args.source, args.checkpoint, images, INDEX, args.data / "data_object_label_2.zip",
             args.data / "data_object_calib.zip", Path(__file__), Path(__file__).with_name("monodle_inference.py")]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    files.extend(Path(__file__).with_name(name) for name in (
        "geometry.py", "centered_iou.py", "kitti_audit.py", "detection_eval.py"))
    manifest = {"input_sha256": {p.name: digest(p) for p in files}, "cohort": subset, "pilot": pilot,
                "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
                "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                "monodle_revision": revision,
                "versions": {"torch": importlib.metadata.version("torch"), "opencv": cv2.__version__,
                             "numpy": np.__version__, "pillow": importlib.metadata.version("Pillow")},
                "frames": len(rows), "pitch_deg": PITCH, "biases": BIASES, "crop": list(CROP),
                "bootstrap_seed": 2027, "drive_replicates": 0 if pilot else REPLICATES,
                "metric": "Moderate Car 3D AP40, IoU > 0.70", "score_threshold_before_uncertainty": .2}
    output.mkdir(parents=True, exist_ok=True)
    stamp = output / "manifest.json"
    if stamp.exists() and json.loads(stamp.read_text()) != manifest:
        raise ValueError("Inputs changed. Use a fresh --output directory.")
    write_json(stamp, manifest)
    detector = None
    for condition in args.views:
        path = output / condition
        path.mkdir(exist_ok=True)
        pending = [r for r in rows if not (path / (r["object_id"] + ".json")).exists()]
        if pending:
            if detector is None:
                from monodle_inference import MonoDLE
                detector = MonoDLE(args.source, args.checkpoint)
            with image_reader(args.data, args.preview) as read, ZipFile(args.data / "data_object_calib.zip") as calib:
                for index, row in enumerate(pending, 1):
                    name = row["object_id"]
                    image = read(row)
                    size = image.shape[1], image.shape[0]
                    image, p2 = render_view(image, read_p2(calib, name), condition)
                    decoded = detector(image, p2)
                    rounded = [[float(f"{v:.2f}") for v in det] for det in decoded]
                    record = {"size": size, "predictions": rounded, "decoded": decoded}
                    write_json(path / (name + ".json"), record)
                    if index % 25 == 0 or index == 1:
                        print(f"{condition} {index}/{len(pending)}", flush=True)
        frames = frames_from_cache(args.data, path, rows, condition)
        report = summarize(frames, condition, pilot)
        write_json(output / (condition + ".json"), report)
        print(condition, report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Official source ZIP (default: monodle-main.zip in --data)")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path.home() / "Downloads")
    parser.add_argument("--preview", type=Path, help="Local raw drive 0001 clip, training pilot only")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--views", nargs="+", choices=CONDITIONS, default=CONDITIONS)
    parser.add_argument("--output", type=Path, default=Path("detector_results"))
    main(parser.parse_args())
