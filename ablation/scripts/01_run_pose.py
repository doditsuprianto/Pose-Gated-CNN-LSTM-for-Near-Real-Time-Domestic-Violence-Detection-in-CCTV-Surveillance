"""Step 1. Rebuild the sampled frame sequence of every test video, check it against the window manifest,
and run YOLOv8n-Pose as the live service does (original BGR frame, imgsz=416, conf=0.5). Raw outputs are cached.

    python scripts/01_run_pose.py --dataset "<RLVS folder with Violence/ and NonViolence/>"
Several processes can share the work: add --parts 2 --part 0 (and --part 1 in a second terminal).
"""
import argparse
import os
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cv2
import numpy as np
import torch
from ultralytics import YOLO

import gate
import windows
from common import ROOT, YOLO_SHA256, sha256, video_path, windows_by_video

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True)
ap.add_argument("--weights", default="yolov8n-pose.pt")
ap.add_argument("--cache", default=str(ROOT / "cache"))
ap.add_argument("--part", type=int, default=0)
ap.add_argument("--parts", type=int, default=1)
ap.add_argument("--threads", type=int, default=0)
args = ap.parse_args()
if args.threads:
    torch.set_num_threads(args.threads)
cv2.setNumThreads(1)

model = YOLO(args.weights)
if os.path.isfile(args.weights) and sha256(args.weights) != YOLO_SHA256:
    print("WARNING: pose weights differ from the file used for the reported results.")
cache = Path(args.cache)
cache.mkdir(parents=True, exist_ok=True)
videos = list(windows_by_video("test").items())[args.part::args.parts]
started = time.time()
for number, (video_id, records) in enumerate(videos):
    out = cache / f"{video_id}.pkl"
    if out.exists():
        continue
    path = video_path(args.dataset, records)
    if sha256(path) != video_id:
        sys.exit(f"SHA-256 mismatch: {path}")
    capture = cv2.VideoCapture(str(path))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    candidates = windows.candidate_windows(total, fps, 6.0, 5)
    selected, scores = windows.select_motion_windows(capture, candidates, 5, 15)
    step = max(1.0, fps / 6.0) if fps > 0 else 1.0
    seq = np.unique(np.rint(np.arange(0, total, step)).astype(np.int32))
    if len(seq) < 20:
        seq = np.pad(seq, (0, 20 - len(seq)), mode="edge")
    checks = []
    for i, record in enumerate(records):
        if i >= len(selected):
            checks.append((i, False, None))
            continue
        ix = selected[i]
        same = int(ix[0]) == int(record["frame_start"]) and int(ix[-1]) == int(record["frame_end"])
        checks.append((i, same, scores[int(ix[0])] - float(record["motion_score"])))
    if len(selected) != len(records) or not all(c[1] for c in checks):
        sys.exit(f"Window selection differs from the manifest for {path}")
    last_end = max(int(r["frame_end"]) for r in records)
    frames, previous, failed = {}, None, []
    for index in np.unique(seq):
        if index > last_end:
            break
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if not ok:
            failed.append(int(index))
            frame = previous if previous is not None else np.zeros((224, 224, 3), np.uint8)
        previous = frame
        result = model.predict(frame, imgsz=gate.YOLO_INFER_SIZE, verbose=False, conf=0.5, device="cpu")[0]
        frames[int(index)] = dict(
            shape=frame.shape[:2], boxes=result.boxes.data.cpu().numpy(),
            kps=None if result.keypoints is None else result.keypoints.data.cpu().numpy())
    capture.release()
    payload = dict(video_id=video_id, video=records[0]["video"], total=total, fps=fps, seq=seq,
                   windows=[np.asarray(w) for w in selected], checks=checks, frames=frames, failed=failed)
    with open(str(out) + ".tmp", "wb") as handle:
        pickle.dump(payload, handle)
    os.replace(str(out) + ".tmp", out)
    if number % 10 == 0:
        print(f"{number}/{len(videos)} videos, {time.time() - started:.0f} s", flush=True)
print("done")
