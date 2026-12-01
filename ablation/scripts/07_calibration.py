"""Brier score and Youden threshold of the classifier without the gate, from the video-level probabilities.

    python scripts/07_calibration.py
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import ROOT, read_csv

ap = argparse.ArgumentParser()
ap.add_argument("--pred", default=str(ROOT / "results"))
args = ap.parse_args()

D = {s: [(int(r["label"]), float(r["mean_probability"]))
         for r in read_csv(Path(args.pred) / f"pred_{s}_video.csv")] for s in ("validation", "test")}


def confusion(d, t):
    tp = sum(y == 1 and p >= t for y, p in d)
    tn = sum(y == 0 and p < t for y, p in d)
    fp = sum(y == 0 and p >= t for y, p in d)
    fn = sum(y == 1 and p < t for y, p in d)
    return tp, tn, fp, fn


for s, d in D.items():
    print(s, "Brier %.5f" % (sum((p - y) ** 2 for y, p in d) / len(d)),
          "videos with 0.1<=p<0.9:", sum(0.1 <= p < 0.9 for _, p in d))
v = D["validation"]
positives = sum(y for y, _ in v)
negatives = len(v) - positives
best = max(sorted({p for _, p in v}), key=lambda t: confusion(v, t)[0] / positives + confusion(v, t)[1] / negatives)
print("Youden threshold on validation: %.4f" % best)
for t in (0.68, 0.71, best):
    print("t=%.4f validation TP,TN,FP,FN=%s test=%s" % (t, confusion(v, t), confusion(D["test"], t)))
