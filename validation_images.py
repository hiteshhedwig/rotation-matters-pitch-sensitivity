"""Fetch just the official KITTI Object validation PNGs via a curl range manifest."""
import argparse
from collections import defaultdict
import csv
import hashlib
from io import BytesIO
from pathlib import Path
import struct
from zipfile import ZipFile
import zlib

import numpy as np

from kitti_audit import INDEX

URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_image_2.zip"
ETAG = "be09c488198aa792a69ccac2c82f7152-1499"
START = 12568379881
DIR_HASH = "75a453b7eac8218cc03963f6ec63db901c00aad3514413c1dd5050bdcff260b0"
DATA = Path("validation_data")
FOCUS = "2011_09_26_drive_0014"


def sample():
    """Select by drive and random seed only. Keep the complete split in its original order."""
    with INDEX.open() as f:
        rows = [r for r in csv.DictReader(f) if r["subset"] == "val"]
    by_drive = defaultdict(list)
    for row in rows:
        by_drive[row["drive"]].append(row)
    rng = np.random.RandomState(2027)
    for drive in sorted(by_drive):
        rng.shuffle(by_drive[drive])
    subset = [by_drive[d][j] for j in range(4) for d in sorted(by_drive) if len(by_drive[d]) > j]
    focus = by_drive[FOCUS]
    assert len(rows) == 3769 and len(subset) == 172 and len(focus) == 235
    return {"spread": subset, "drive14": focus, "full": rows}


def directory():
    path = DATA / "directory.bin"
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIR_HASH:
        raise ValueError("Check the release and central directory byte range")
    # The directory was fetched without its 12.57 GB prefix. Rebase only
    # the ZIP64 directory and locator offsets in memory. Member offsets
    # still refer to the original archive used for HTTP byte ranges.
    tail = bytearray(path.read_bytes())
    record = tail.rindex(b"PK\x06\x06")
    locator = tail.rindex(b"PK\x06\x07")
    assert struct.unpack_from("<Q", tail, record + 48)[0] == START
    assert struct.unpack_from("<Q", tail, locator + 8)[0] == START + record
    struct.pack_into("<Q", tail, record + 48, 0)
    struct.pack_into("<Q", tail, locator + 8, record)
    with ZipFile(BytesIO(tail)) as z:
        result = {}
        for entry in z.infolist():
            if entry.is_dir() or not entry.filename.startswith("training/image_2/"):
                continue
            assert entry.compress_type == 0 and entry.flag_bits == 0
            result[Path(entry.filename).stem] = entry
        return result


def payload(path, entry):
    """Validate the local ZIP header, original member name, size and CRC before decoding."""
    blob = path.read_bytes()
    if len(blob) < 30:
        raise ValueError("Missing header")
    magic, _, flags, method, _, _, crc, length, actual, n, m = struct.unpack_from("<4s5H3I2H", blob)
    png = blob[30+n+m:]
    if (magic != b"PK\x03\x04" or method or flags or blob[30:30+n].decode() != entry.filename
            or len(png) != length or length != actual or actual != entry.file_size
            or crc != entry.CRC or zlib.crc32(png) != crc or not png.startswith(b"\x89PNG\r\n\x1a\n")):
        raise ValueError("ZIP member mismatch for " + entry.filename)
    return png


def member(name):
    return DATA / "frames" / (name + ".bin")


def prepare(group):
    entries = directory()
    (DATA / "frames").mkdir(exist_ok=True)
    rows = sample()[group]
    lines = []
    for row in rows:
        name = row["object_id"]
        info = entries[name]
        path = member(name)
        if path.exists():
            try:
                payload(path, info)
                continue
            except ValueError:
                pass
        # The official stored PNGs use a 30-byte header, 27-byte name and 28-byte extra.
        start = info.header_offset
        end = start + 30 + len(info.filename) + 28 + info.file_size - 1
        if lines:
            lines.append("next")
        lines.extend(['fail', 'retry = 3', 'max-time = 90', 'max-filesize = 5000000',
                      f'header = "If-Match: \\"{ETAG}\\""', f'range = "{start}-{end}"',
                      f'url = "{URL}"', f'output = "{path}"'])
    dest = DATA / (group + ".curl")
    dest.write_text("\n".join(lines) + "\n")
    print(group, len(rows), "frames,", sum(line.startswith("url") for line in lines), "pending")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["spread", "drive14", "full"])
    prepare(parser.parse_args().group)
