"""Independent checks of the pose cache: person counts re-derived without src/gate.py, and re-inference of
randomly chosen frames (also compares seek-based with sequential decoding).

    python scripts/06_checks.py --dataset "<RLVS folder>"
"""
import argparse
import pickle
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cv2
import numpy as np
from ultralytics import YOLO

from common import ROOT, read_csv, video_path, windows_by_video

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True)
ap.add_argument("--weights", default="yolov8n-pose.pt")
ap.add_argument("--cache", default=str(ROOT / "cache"))
ap.add_argument("--n", type=int, default=60)
ap.add_argument("--gate", default=str(ROOT / "results" / "gate_windows.csv"))
args = ap.parse_args()

# Re-implementation of the person count: box area >= 0.5% of the frame and mean keypoint confidence >= 0.3.
mismatches, loaded = 0, {}
for g in read_csv(args.gate):
    video = g["video_id"]
    if video not in loaded:
        with open(Path(args.cache) / f"{video}.pkl", "rb") as handle:
            loaded[video] = pickle.load(handle)
    data, end = loaded[video], int(g["end_pos"])
    counts = []
    for p in range(end - 19, end + 1):
        f = data["frames"][int(data["seq"][p])]
        h, w = f["shape"]
        counts.append(sum((b[2] - b[0]) * (b[3] - b[1]) >= 0.005 * h * w and f["kps"][i, :, 2].mean() >= 0.3
                          for i, b in enumerate(f["boxes"])))
    mismatches += int(sum(c >= 2 for c in counts) != int(g["persons_frames"]))
    mismatches += int("".join("1" if c > 0 else "0" for c in counts) != g["person_mask"])
print("independent person-count mismatches:", mismatches)

model = YOLO(args.weights)
manifest = windows_by_video("test")
random.seed(1)
files = sorted(Path(args.cache).glob("*.pkl"))
differences, decode_gap, decode_differs = 0, 0.0, 0
for path in random.sample(files, min(args.n, len(files))):
    with open(path, "rb") as handle:
        data = pickle.load(handle)
    index = random.choice([k for k in data["frames"] if k not in data["failed"]])
    source = str(video_path(args.dataset, manifest[data["video_id"]]))
    capture = cv2.VideoCapture(source)
    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
    _, seeked = capture.read()
    sequential = cv2.VideoCapture(source)
    for _ in range(index):
        sequential.grab()
    ok, walked = sequential.read()
    gap = float(np.abs(seeked.astype(int) - walked.astype(int)).mean()) if ok else 999.0
    decode_gap = max(decode_gap, gap)
    decode_differs += gap > 0
    boxes = model.predict(seeked, imgsz=416, conf=0.5, verbose=False, device="cpu")[0].boxes.data.cpu().numpy()
    cached = data["frames"][index]["boxes"]
    differences += not (boxes.shape == cached.shape and np.allclose(boxes, cached, atol=1e-2))
print(f"re-inference checks: {min(args.n, len(files))}, differences: {differences}, "
      f"seek vs sequential decoding: {decode_differs} frame(s) differ, max mean abs difference {decode_gap:.2f}")
