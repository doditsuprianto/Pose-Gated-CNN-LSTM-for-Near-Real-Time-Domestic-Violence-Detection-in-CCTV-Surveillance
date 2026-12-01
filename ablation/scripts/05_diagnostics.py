"""Post-hoc, descriptive diagnostics of why windows are blocked. Nothing is re-tuned.

    python scripts/05_diagnostics.py                      (needs the cache from step 1)
    python scripts/05_diagnostics.py --dataset "<RLVS folder>"   (also draws sample blocked windows)
The sample image shows frames of dataset videos; keep it local.
"""
import argparse
import collections
import pickle
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cv2
import numpy as np

from common import ROOT, THRESHOLD, read_csv, video_path, windows_by_video

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default=str(ROOT / "cache"))
ap.add_argument("--gate", default=str(ROOT / "results" / "gate_windows.csv"))
ap.add_argument("--pred", default=str(ROOT / "results" / "pred_test_window.csv"))
ap.add_argument("--dataset")
ap.add_argument("--out", default=str(ROOT / "outputs"))
args = ap.parse_args()

G = read_csv(args.gate)
P = {(r["video_id"], r["window_index"]): float(r["probability"]) for r in read_csv(args.pred)}

# Person condition applied alone.
scores, truth, window_counts = collections.defaultdict(list), {}, collections.Counter()
for g in G:
    q = P[(g["video_id"], g["window_index"])] if int(g["persons_frames"]) >= 3 else 0.0
    label = int(g["label"])
    scores[g["video_id"]].append(q)
    truth[g["video_id"]] = label
    window_counts[(label, q >= THRESHOLD)] += 1
c = collections.Counter((truth[v], np.mean(a) >= THRESHOLD) for v, a in scores.items())
tp, fn, fp, tn = c[1, True], c[1, False], c[0, True], c[0, False]
print(f"Person condition only, video level: TP={tp} TN={tn} FP={fp} FN={fn} "
      f"accuracy={(tp + tn) / 3:.2f}% recall={tp / 1.5:.2f}%")

cache = Path(args.cache)
if not cache.is_dir():
    sys.exit("No pose cache; run step 1 for the frame-level breakdown.")
loaded = {}


def load(video):
    if video not in loaded:
        with open(cache / f"{video}.pkl", "rb") as handle:
            loaded[video] = pickle.load(handle)
    return loaded[video]


breakdown = collections.defaultdict(collections.Counter)
for g in G:
    data = load(g["video_id"])
    end = int(g["end_pos"])
    frames = [data["frames"][int(data["seq"][p])] for p in range(end - 19, end + 1)]
    raw = np.array([len(f["boxes"]) for f in frames])
    counted = []
    for f in frames:
        h, w = f["shape"]
        counted.append(sum((b[2] - b[0]) * (b[3] - b[1]) >= 0.005 * h * w and f["kps"][i, :, 2].mean() >= 0.3
                           for i, b in enumerate(f["boxes"])))
    counted = np.array(counted)
    entry = breakdown[g["label"]]
    if g["persons_ok"] == "False":
        entry["blocked_by_person_condition"] += 1
        entry["raw_2plus_boxes_in_3plus_frames"] += int((raw >= 2).sum() >= 3)
        entry["no_person_in_any_frame"] += int(counted.max() == 0)
        entry["at_most_one_person"] += int(counted.max() == 1)
        entry["two_persons_in_only_1_or_2_frames"] += int(counted.max() >= 2)
    entry["frames"] += 20
    entry["frames_with_0_persons"] += int((counted == 0).sum())
    entry["frames_with_1_person"] += int((counted == 1).sum())
    entry["frames_with_2plus_persons"] += int((counted >= 2).sum())
for label, entry in sorted(breakdown.items()):
    print("Fight" if label == "1" else "NonFight", dict(entry))

if args.dataset:
    manifest = windows_by_video("test")
    pool = [g for g in G if g["label"] == "1" and g["persons_ok"] == "False"]
    random.seed(0)
    chosen, seen = [], set()
    for g in random.sample(pool, len(pool)):
        if g["video_id"] not in seen:
            seen.add(g["video_id"])
            chosen.append(g)
        if len(chosen) == 8:
            break
    sheet = []
    for g in chosen:
        data = load(g["video_id"])
        end = int(g["end_pos"])
        capture = cv2.VideoCapture(str(video_path(args.dataset, manifest[g["video_id"]])))
        tiles = []
        for p in range(end - 19, end + 1, 3):
            index = int(data["seq"][p])
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, image = capture.read()
            f = data["frames"][index]
            if not ok:
                image = np.zeros((*f["shape"], 3), np.uint8)
            for b in f["boxes"]:
                cv2.rectangle(image, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 0),
                              max(1, image.shape[1] // 200))
            scale = min(200 / image.shape[0], 300 / image.shape[1])
            image = cv2.resize(image, None, fx=scale, fy=scale)
            tile = np.zeros((200, 300, 3), np.uint8)
            tile[:image.shape[0], :image.shape[1]] = image[:200, :300]
            tiles.append(tile)
        row = np.hstack(tiles)
        cv2.putText(row, f"{manifest[g['video_id']][0]['video']} w{g['window_index']} frames with 2+ persons: {g['persons_frames']}/20",
                    (5, 15), 0, 0.5, (0, 255, 255), 1)
        sheet += [row, np.full((4, row.shape[1], 3), 255, np.uint8)]
    Path(args.out).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(Path(args.out) / "blocked_fight_samples.jpg"), np.vstack(sheet))
