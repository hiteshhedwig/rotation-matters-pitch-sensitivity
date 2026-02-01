"""Run MonoDLE once per KITTI validation image/view, then score complete fixed samples."""
import argparse
import csv
import importlib.metadata
import json
from pathlib import Path
from zipfile import ZipFile
import zlib

import cv2
import numpy as np

from detector_study import CONDITIONS, CROP, BIASES, PITCH, REPLICATES, digest, frames_from_cache
from detector_study import read_p2, render_view, summarize, write_json
from validation_images import DATA, INDEX, URL, DIR_HASH, directory, member, payload, sample

OUT = Path("heldout_results")
PRED = OUT / "predictions"
INPUT = Path.home() / "Downloads"
SOURCE = "monodle-main.zip"
WEIGHTS = "checkpoint_epoch_140.pth"
PINNED = Path("detector_results/preview_51/manifest.json")
VIEWS = ("native", "crop_pad", "pitch_pad", "crop", "pitch")


def check_split(data, rows):
    with ZipFile(data / SOURCE) as z:
        def read(split):
            n = next(n for n in z.namelist() if n.endswith("/data/KITTI/ImageSets/" + split + ".txt"))
            return z.read(n).decode().splitlines()
        train = set(read("train"))
        val = read("val")
    if val != [r["object_id"] for r in sample()["full"]]:
        raise ValueError("MonoDLE validation split mismatch")
    keys = [r["object_id"] for r in rows]
    if len(set(keys)) != len(keys) or set(keys) & train or set(keys) - set(val):
        raise ValueError("Repeated, training or non-validation ID")


def confirm(path, record):
    if path.exists() and json.loads(path.read_text()) != record:
        raise ValueError(f"Run settings changed in {path}. Preserve the previous run separately.")
    if not path.exists():
        write_json(path, record)


def validate_inputs(data):
    import torch
    pinned = json.loads(PINNED.read_text())
    hashes = pinned["input_sha256"].copy()
    del hashes["phase1a_kitti_rgb_preview.mp4"]
    for file, expected in hashes.items():
        path = Path(file) if file.endswith((".py", ".csv")) else data / file
        if digest(path) != expected:
            raise ValueError(f"Input changed since pilot: {path}")
    hashes.update({name: digest(Path(name)) for name in ("validation_images.py", "heldout.py", "HELDOUT_PLAN.md")})
    return dict(input_sha256=hashes, archive=URL, central_directory_sha256=DIR_HASH,
                monodle_revision=pinned["monodle_revision"],
                device=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
                versions=dict(torch=importlib.metadata.version("torch"), numpy=np.__version__,
                              opencv=cv2.__version__, pillow=importlib.metadata.version("Pillow")),
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                pitch_deg=PITCH, biases=BIASES, crop=list(CROP), score_threshold_before_uncertainty=.2,
                metric="Moderate Car 3D AP40, IoU > 0.70")


def get_image(name, entries, archive=None):
    entry = entries[name]
    if archive is None:
        png = payload(member(name), entry)
    else:
        png = archive.read(entry.filename)
        if zlib.crc32(png) != entry.CRC or len(png) != entry.file_size:
            raise ValueError("Input differs from original KITTI Object archive")
    image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Invalid RGB image " + name)
    return image


def available(name, entry):
    p = member(name)
    return p.is_file() and p.stat().st_size == entry.file_size + 85


def selections(group):
    rows = sample()[group]
    path = OUT / (group + "_frames.csv")
    if path.is_file():
        with path.open() as stream:
            if list(csv.DictReader(stream)) != rows:
                raise ValueError("Selection changed")
    return rows


def infer(args):
    groups = {g: selections(g) for g in args.groups}
    rows = {r["object_id"]: r for sel in groups.values() for r in sel}
    check_split(args.data, list(rows.values()))
    entries = directory()
    OUT.mkdir(exist_ok=True)
    PRED.mkdir(exist_ok=True)
    for group, sel in groups.items():
        path = OUT / group
        path.mkdir(exist_ok=True)
        settings = dict(cohort="val", frames=len(sel), pilot=False, check_3d_precision=True,
                        object_ids=[r["object_id"] for r in sel], sample=group, bootstrap_seed=2027,
                        drive_replicates=0 if group == "drive14" else REPLICATES,
                        scoring_code_sha256=digest(Path("detection_eval.py")),
                        crc32={r["object_id"]: f'{entries[r["object_id"]].CRC:08x}' for r in sel})
        confirm(path / "manifest.json", settings)
    if not args.score_only:
        confirm(PRED / "manifest.json", validate_inputs(args.data))
        detector = None
        archive_path = args.data / "data_object_image_2.zip"
        archive = ZipFile(archive_path) if archive_path.is_file() else None
        try:
            ready = [k for k in rows if archive is not None or available(k, entries[k])]
            print("Available", len(ready), "of", len(rows), flush=True)
            if len(ready) != len(rows) and not args.partial:
                raise FileNotFoundError("Incomplete validation images. Regenerate the range list.")
            with ZipFile(args.data / "data_object_calib.zip") as cal:
                for view in args.views:
                    path = PRED / view
                    path.mkdir(exist_ok=True)
                    todo = [name for name in ready if not (path / (name + ".json")).exists()]
                    if todo and detector is None:
                        from monodle_inference import MonoDLE
                        detector = MonoDLE(args.data / SOURCE, args.data / WEIGHTS)
                        print("Inference device", detector.device, flush=True)
                    for i, name in enumerate(todo, 1):
                        bgr = get_image(name, entries, archive)
                        size = bgr.shape[1], bgr.shape[0]
                        image, p2 = render_view(bgr, read_p2(cal, name), view)
                        raw = detector(image, p2)
                        pred = [[float(f"{v:.2f}") for v in det] for det in raw]
                        write_json(path / (name + ".json"), dict(size=size, predictions=pred, decoded=raw))
                        if i == len(todo) or i % 50 == 0:
                            print(view, i, "/", len(todo), flush=True)
        finally:
            if archive is not None:
                archive.close()
    for group, sel in groups.items():
        for view in args.views:
            if not all((PRED / view / (r["object_id"] + ".json")).exists() for r in sel):
                if args.partial:
                    continue
                raise ValueError("Cannot score incomplete condition")
            frames = frames_from_cache(args.data, PRED / view, sel, view)
            report = summarize(frames, view, group == "drive14")
            write_json(OUT / group / (view + ".json"), report)
            print(group, view, report["targets"], report["paired_cars"],
                  [round(c["ap40"], 5) for c in report["conditions"]], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=INPUT)
    parser.add_argument("--groups", nargs="+", choices=["spread", "drive14", "full"], default=["spread", "drive14"])
    parser.add_argument("--views", nargs="+", choices=CONDITIONS, default=VIEWS)
    parser.add_argument("--partial", action="store_true", help="Cache complete PNGs only. Never score incomplete samples.")
    parser.add_argument("--score-only", action="store_true", help="Recompute metrics from existing predictions.")
    infer(parser.parse_args())
