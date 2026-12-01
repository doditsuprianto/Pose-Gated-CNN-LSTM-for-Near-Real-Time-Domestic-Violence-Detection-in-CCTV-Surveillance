"""Paths and CSV helpers shared by the scripts."""
import collections
import csv
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]      # ablation/
REPO = ROOT.parent                              # repository root
THRESHOLD = 0.68          # selected on the validation set without the gate
YOLO_SHA256 = "c6fa93dd1ee4a2c18c900a45c1d864a1c6f7aba75d84f91648a30b7fb641d212"


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def windows_by_video(split="test"):
    """video_id -> manifest rows of that video, in manifest order."""
    grouped = collections.OrderedDict()
    for row in read_csv(REPO / "data" / f"{split}_windows.csv"):
        grouped.setdefault(row["video_id"], []).append(row)
    for rows in grouped.values():
        rows.sort(key=lambda r: int(r["window_index"]))
    return grouped


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def video_path(dataset, rows):
    path = Path(dataset) / rows[0]["video"]
    if not path.is_file():
        sys.exit(f"Missing video: {path}")
    return path
