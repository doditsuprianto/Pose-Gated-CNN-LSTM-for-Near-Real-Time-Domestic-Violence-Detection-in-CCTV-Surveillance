"""Step 2. Apply the archived gate to the cached pose outputs; writes one row per test window.

    python scripts/02_run_gate.py
"""
import argparse
import csv
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import torch
from ultralytics.engine.results import Results

import gate
from common import ROOT, windows_by_video

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default=str(ROOT / "cache"))
ap.add_argument("--out", default=str(ROOT / "outputs" / "gate_windows.csv"))
args = ap.parse_args()

N = gate.NUM_FRAMES
rows = []
for video_id, records in windows_by_video("test").items():
    with open(Path(args.cache) / f"{video_id}.pkl", "rb") as handle:
        data = pickle.load(handle)
    seq = data["seq"]
    last_end = max(int(r["frame_end"]) for r in records)

    # Per sampled frame, in the order used by detection_loop.
    per_frame, previous_boxes = [], None
    for index in seq:
        if index > last_end:
            break
        f = data["frames"][int(index)]
        h, w = f["shape"]
        result = Results(np.zeros((h, w, 3), np.uint8), path="x", names={0: "person"},
                         boxes=torch.from_numpy(f["boxes"]),
                         keypoints=None if f["kps"] is None else torch.from_numpy(f["kps"].copy()))
        persons = gate.count_persons(result, frame_area=h * w)
        interaction, boxes, detail = gate.compute_interaction_score(
            result, previous_boxes, frame_area=h * w, return_details=True)
        previous_boxes = boxes
        snapshot = gate.extract_keypoint_snapshot(result)
        contact, contact_detail = gate.check_physical_contact(result, w, h, return_details=True)
        kick = contact and str(contact_detail.get("extremity_keypoint", "")) in {"15", "16"}
        per_frame.append(dict(n=persons, i=interaction, det=detail, snap=snapshot, c=contact, k=kick,
                              diag=float(np.sqrt(w ** 2 + h ** 2))))

    # Rolling evaluations: one per sampled frame once 20 frames are buffered.
    evaluations, passive = {}, []
    for end in range(N - 1, len(per_frame)):
        window = per_frame[end - N + 1:end + 1]
        keypoints = [x["snap"] for x in window]
        diag = window[-1]["diag"]
        recent_contact = any(x["c"] for x in window)
        density = sum(x["c"] for x in window)
        recent_kick = any(x["k"] for x in window)
        motion = gate.compute_temporal_motion_context(keypoints, diag, window[-1]["det"], recent_contact)
        cue = gate.compute_keypoint_violence_score(keypoints, diag)
        support = gate.compute_pose_support_ratio(keypoints)
        person_frames = sum(x["n"] >= gate.MIN_PERSONS for x in window)
        interaction_frames = sum(x["i"] >= gate.MIN_INTERACTION_SCORE for x in window)
        persons_ok = person_frames >= gate.REALTIME_PERSON_MIN_COUNT
        interaction_ok = interaction_frames >= gate.REALTIME_INTERACTION_MIN_COUNT
        shortcut = recent_kick or cue >= gate.KEYPOINT_VIOLENCE_THRESHOLD
        run = bool(persons_ok and (interaction_ok or shortcut))
        candidate, veto = False, False
        if run:
            candidate = gate.is_passive_realtime_interaction(support, cue, density, motion, recent_kick)
            passive.append(candidate)
            passive = passive[-gate.PASSIVE_PROXIMITY_WINDOW:]
            veto = (len(passive) >= gate.PASSIVE_PROXIMITY_MIN_COUNT
                    and sum(passive) >= gate.PASSIVE_PROXIMITY_MIN_COUNT)
        else:
            passive = []
        evaluations[end] = dict(
            run=run, passive_candidate=bool(candidate), passive_veto=bool(veto),
            persons_frames=person_frames, interaction_frames=interaction_frames,
            persons_ok=bool(persons_ok), interaction_ok=bool(interaction_ok), kick=bool(recent_kick),
            kv=round(float(cue), 5), pose_support=round(support, 4), contact_frames=int(density))

    for record in records:
        start = int(np.where(seq == int(record["frame_start"]))[0][0])
        end = start + N - 1
        assert seq[end] == int(record["frame_end"]), (video_id, record["window_index"])
        mask = "".join("1" if per_frame[p]["n"] > 0 else "0" for p in range(start, end + 1))
        rows.append(dict(video_id=video_id, window_index=int(record["window_index"]),
                         label=1 if record["label"] == "Fight" else 0, end_pos=end,
                         **evaluations[end], person_mask=mask))

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
with open(args.out, "w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print("windows:", len(rows), "->", args.out)
