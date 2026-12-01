"""Step 3. Run the saved CNN-LSTM on cached MobileNetV2 features (no training).

    python scripts/03_predict_windows.py --features "<features_motion folder>" --split test
    python scripts/03_predict_windows.py --features "<features_motion folder>" --split validation
The feature folder is the output of the system's feature-extraction code (<split>/<class>/<source>/<id>_wNN.npy).
For the test split, features of frames without a counted person are additionally zeroed (variant V3),
using the person_mask column of the gate file.
"""
import argparse
import collections
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import h5py
import numpy as np
from tensorflow import keras
from keras import layers as L

from common import REPO, ROOT, read_csv

ap = argparse.ArgumentParser()
ap.add_argument("--features", required=True)
ap.add_argument("--split", choices=["test", "validation"], default="test")
ap.add_argument("--model", default=str(REPO / "model" / "hybrid_model.h5"))
ap.add_argument("--gate", default=str(ROOT / "results" / "gate_windows.csv"))
ap.add_argument("--out", default=str(ROOT / "outputs"))
args = ap.parse_args()

# Rebuild the architecture and load the stored weights (independent of the Keras version that saved the file).
with h5py.File(args.model, "r") as h:
    config = json.loads(h.attrs["model_config"])
    rate = [l["config"]["rate"] for l in config["config"]["layers"] if l["class_name"] == "Dropout"][0]
    weights = []
    group = h["model_weights"]
    for name in group.attrs["layer_names"]:
        name = name.decode() if isinstance(name, bytes) else name
        for w in group[name].attrs["weight_names"]:
            weights.append(np.array(group[name][w.decode() if isinstance(w, bytes) else w]))
model = keras.Sequential([
    keras.Input((20, 1280)), L.Masking(0.0), L.LSTM(128, return_sequences=True), L.Dropout(rate),
    L.LSTM(64), L.Dropout(rate), L.Dense(64, activation="relu"), L.Dense(1, activation="sigmoid")])
model.set_weights(weights)

meta = read_csv(REPO / "data" / f"{args.split}_windows.csv")
X = np.stack([np.load(Path(args.features) / r["feature_file"]).astype(np.float32) for r in meta])
p = model.predict(X, batch_size=16, verbose=0).reshape(-1)
labels = [int(r["label"] == "Fight") for r in meta]
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
with open(out / f"pred_{args.split}_window.csv", "w") as f:
    f.write("video_id,window_index,label,probability\n")
    for r, q, y in zip(meta, p, labels):
        f.write("%s,%s,%d,%.8f\n" % (r["video_id"], r["window_index"], y, q))
videos = collections.OrderedDict()
for r, q, y in zip(meta, p, labels):
    videos.setdefault(r["video_id"], ([], y))[0].append(float(q))
with open(out / f"pred_{args.split}_video.csv", "w") as f:
    f.write("video_id,label,windows,mean_probability\n")
    for video, (values, y) in videos.items():
        f.write(f"{video},{y},{len(values)},{np.mean(values):.8f}\n")

if args.split == "test":
    by_key = {(r["video_id"], r["window_index"]): i for i, r in enumerate(meta)}
    gate_rows = read_csv(args.gate)
    order = [by_key[(g["video_id"], g["window_index"])] for g in gate_rows]
    Z = X[order].copy()
    for k, g in enumerate(gate_rows):
        Z[k][np.array([c == "0" for c in g["person_mask"]])] = 0.0
    a = model.predict(X[order], batch_size=16, verbose=0).reshape(-1)
    b = model.predict(Z, batch_size=16, verbose=0).reshape(-1)
    with open(out / "pred_test_window_masked.csv", "w") as f:
        f.write("video_id,window_index,probability_unmasked,probability_masked\n")
        for g, x, z in zip(gate_rows, a, b):
            f.write("%s,%s,%.8f,%.8f\n" % (g["video_id"], g["window_index"], x, z))
print(args.split, "windows:", len(meta), "videos:", len(videos), "->", out)
