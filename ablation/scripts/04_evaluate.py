"""Step 4. Metrics for variants V0 to V3 defined in ANALYSIS_PLAN.md. Needs only the files in results/.

    python scripts/04_evaluate.py
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np

from common import ROOT, THRESHOLD as THR, read_csv

ap = argparse.ArgumentParser()
ap.add_argument("--pred", default=str(ROOT / "results"), help="folder with pred_test_window*.csv")
ap.add_argument("--gate", default=str(ROOT / "results" / "gate_windows.csv"))
ap.add_argument("--out", default=str(ROOT / "outputs"))
args = ap.parse_args()

keyed = lambda path: {(r["video_id"], r["window_index"]): r for r in read_csv(path)}
P = keyed(Path(args.pred) / "pred_test_window.csv")
M = keyed(Path(args.pred) / "pred_test_window_masked.csv")
G = keyed(args.gate)
keys = list(G)
assert len(keys) == 979 and set(keys) == set(P) == set(M)
y = np.array([int(G[k]["label"]) for k in keys])
assert all(int(P[k]["label"]) == int(G[k]["label"]) for k in keys)
p0 = np.array([float(P[k]["probability"]) for k in keys])
pm = np.array([float(M[k]["probability_masked"]) for k in keys])
run = np.array([G[k]["run"] == "True" for k in keys])
veto = np.array([G[k]["passive_veto"] == "True" for k in keys])
variants = {"V0": p0, "V1": np.where(run, p0, 0), "V2": np.where(run & ~veto, p0, 0),
            "V3": np.where(run & ~veto, pm, 0)}
videos = list(dict.fromkeys(k[0] for k in keys))
index = {v: np.array([i for i, k in enumerate(keys) if k[0] == v]) for v in videos}
vy = np.array([y[index[v][0]] for v in videos])
assert len(videos) == 300 and vy.sum() == 150


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(100 * (c - r) / d, 2), round(100 * (c + r) / d, 2)]


def auc(labels, scores):
    a = scores[labels == 1][:, None]
    b = scores[labels == 0][None, :]
    return float((a > b).mean() + 0.5 * (a == b).mean())


def metrics(Y, Q):
    pr = Q >= THR
    tp = int((pr & (Y == 1)).sum())
    tn = int((~pr & (Y == 0)).sum())
    fp = int((pr & (Y == 0)).sum())
    fn = int((~pr & (Y == 1)).sum())
    n = len(Y)
    return dict(n=n, TP=tp, TN=tn, FP=fp, FN=fn, acc=round(100 * (tp + tn) / n, 2), ci=wilson(tp + tn, n),
                prec=round(100 * tp / (tp + fp), 2) if tp + fp else None, rec=round(100 * tp / (tp + fn), 2),
                spec=round(100 * tn / (tn + fp), 2), f1=round(100 * 2 * tp / (2 * tp + fp + fn), 2),
                auc=round(auc(Y, Q), 4))


results, video_scores = {}, {}
for name, q in variants.items():
    video_scores[name] = np.array([q[index[v]].mean() for v in videos])
    results[name] = dict(video=metrics(vy, video_scores[name]), window=metrics(y, q))

correct0 = (video_scores["V0"] >= THR) == vy
for name in ("V1", "V2", "V3"):
    correct = (video_scores[name] >= THR) == vy
    b = int((correct0 & ~correct).sum())
    c = int((~correct0 & correct).sum())
    m = b + c
    p_exact = min(1.0, 2 * sum(math.comb(m, i) for i in range(min(b, c) + 1)) / 2 ** m) if m else 1.0
    flips = [i for i in range(300) if correct0[i] != correct[i]]
    results[name]["mcnemar"] = dict(
        only_V0_correct=b, only_variant_correct=c, p_exact=p_exact,
        flips_fight=int(sum(vy[i] == 1 for i in flips)), flips_nonfight=int(sum(vy[i] == 0 for i in flips)))

for name, q in results.items():
    print(name)
    print("  video  ", q["video"])
    print("  window ", q["window"])
    if "mcnemar" in q:
        print("  mcnemar", q["mcnemar"])

persons_ok = np.array([G[k]["persons_ok"] == "True" for k in keys])
interaction_ok = np.array([G[k]["interaction_ok"] == "True" for k in keys])
stats = {}
for label, name in ((1, "Fight"), (0, "NonFight"), (None, "All")):
    s = np.ones(979, bool) if label is None else (y == label)
    vs = np.ones(300, bool) if label is None else (vy == label)
    stats[name] = dict(
        windows=int(s.sum()), invoked=int((run & s).sum()), blocked_persons=int((~persons_ok & s).sum()),
        blocked_interaction=int((persons_ok & ~run & s).sum()), passive_veto=int((veto & s).sum()),
        invoked_only_via_shortcut=int((run & ~interaction_ok & s).sum()))
    stats[name]["videos"] = int(vs.sum())
    stats[name]["videos_no_window_invoked"] = int(sum(vs[i] and not run[index[v]].any() for i, v in enumerate(videos)))
    stats[name]["videos_all_windows_invoked"] = int(sum(vs[i] and run[index[v]].all() for i, v in enumerate(videos)))
print(json.dumps(stats, indent=1))

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
with open(out / "ablation_results.json", "w") as f:
    json.dump(dict(metrics=results, gate_stats=stats, threshold=THR), f, indent=1)
with open(out / "video_level.csv", "w") as f:
    f.write("video_id,label,windows,windows_invoked,windows_vetoed,p_V0,p_V1,p_V2,p_V3\n")
    for i, v in enumerate(videos):
        f.write(f"{v},{vy[i]},{len(index[v])},{int(run[index[v]].sum())},{int(veto[index[v]].sum())},"
                + ",".join(f"{video_scores[n][i]:.8f}" for n in variants) + "\n")
