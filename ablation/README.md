# Pose gate ablation for CNN-LSTM violence detection

Code and saved outputs of an offline ablation of the pose-based gate placed in front of a MobileNetV2 + CNN-LSTM violence classifier. The saved classifier is evaluated on the same 300 test videos (979 windows of 20 frames, 6 FPS) of the Real Life Violence Situations (RLVS) dataset with and without the gate. Nothing is retrained or re-tuned.

```
video -> YOLOv8n-Pose (416 px, conf 0.5) -> interaction gate -> passive-proximity veto -> MobileNetV2 features -> CNN-LSTM
```

## Results

Video level, n = 300 (150 Fight, 150 NonFight). Decision threshold 0.68, selected on the validation set without the gate. A video score is the mean of its window probabilities, and a blocked window scores 0.

| Variant | TP | TN | FP | FN | Accuracy % (95% Wilson CI) | Precision % | Recall % | Specificity % | F1 % | AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| V0 no gate | 140 | 146 | 4 | 10 | 95.33 (92.32-97.20) | 97.22 | 93.33 | 97.33 | 95.24 | 0.9960 |
| V1 interaction gate | 94 | 147 | 3 | 56 | 80.33 (75.46-84.44) | 96.91 | 62.67 | 98.00 | 76.11 | 0.8583 |
| **V2 full gate (primary)** | 91 | 147 | 3 | 59 | 79.33 (74.39-83.53) | 96.81 | 60.67 | 98.00 | 74.59 | 0.8578 |
| V3 full gate, frames without a person zeroed | 91 | 147 | 3 | 59 | 79.33 (74.39-83.53) | 96.81 | 60.67 | 98.00 | 74.59 | 0.8564 |

Exact McNemar test against V0 (videos correct only under V0 vs. only under the variant): V1 46 vs. 1, p = 6.8e-13; V2 and V3 49 vs. 1, p = 9.1e-14.

Window level, n = 979:

| Variant | TP | TN | FP | FN | Accuracy % | Precision % | Recall % | Specificity % | F1 % | AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| V0 | 466 | 470 | 17 | 26 | 95.61 | 96.48 | 94.72 | 96.51 | 95.59 | 0.9932 |
| V1 | 332 | 476 | 11 | 160 | 82.53 | 96.79 | 67.48 | 97.74 | 79.52 | 0.8091 |
| V2 | 327 | 476 | 11 | 165 | 82.02 | 96.75 | 66.46 | 97.74 | 78.80 | 0.8043 |
| V3 | 327 | 475 | 12 | 165 | 81.92 | 96.46 | 66.46 | 97.54 | 78.70 | 0.8040 |

Classifier invocation under the interaction gate:

| Class | Windows | Classifier run | Blocked: two-person condition | Blocked: interaction condition | Passive veto (among run) |
|---|---|---|---|---|---|
| Fight | 492 | 351 (71.3%) | 126 | 15 | 6 |
| NonFight | 487 | 153 (31.4%) | 310 | 24 | 10 |
| All | 979 | 504 (51.5%) | 436 | 39 | 16 |

**Reading of the results.** The gate roughly halves the number of classifier calls, but it lowers recall substantially: 30 of 150 Fight videos have no window that reaches the classifier. These data do not support a claim that the gate maintains or improves accuracy. In a post-hoc, descriptive check, the two-person condition alone gives 82.00% accuracy and 66.00% recall, so it accounts for most of the loss. Of the 126 Fight windows it blocks, only 11 contain two raw detections (conf >= 0.5) in at least three frames, which points to the detector missing a second person more than to the size and keypoint filters.

## Variants

| ID | Definition |
|---|---|
| V0 | No gate. |
| V1 | At least two persons in 3 of 20 frames, and (interaction score >= 0.35 in 3 of 20 frames, or ankle contact, or keypoint cue >= 0.10). Otherwise the window probability is 0. |
| V2 | V1 plus the passive-proximity veto: at least 3 of the last 5 consecutive rolling evaluations ending at the window's last sampled frame are passive. The buffer is cleared when V1 fails. |
| V3 | V2 with all-zero features for frames in which no person is counted. |

The full analysis plan is in [ANALYSIS_PLAN.md](ANALYSIS_PLAN.md). It was written after pose inference had started and before any gate decision or gated metric was computed. It is not an external pre-registration.

## Layout

```
src/gate.py       gate constants and functions (same as in ../deployment/server_cnn_lstm.py)
src/windows.py    window sampling and motion-based selection (same as in ../feature_extraction/extract_features.py)
src/common.py     paths and CSV helpers
scripts/          01-07, run in the order below
results/          saved predictions, per-window gate decisions and metrics
../data/          window manifests of the test and validation splits
../model/         saved CNN-LSTM classifier (hybrid_model.h5)
```

All commands below are run from this `ablation/` folder.

## Quick check (no dataset needed)

```bash
pip install numpy
python scripts/04_evaluate.py      # metrics of V0-V3 from the files in results/
python scripts/07_calibration.py   # Brier score and validation threshold without the gate
```

Outputs are written to `outputs/`. `ablation_results.json` and `video_level.csv` should hold the same values as the files in `results/`.

## Full pipeline

Requirements: the RLVS videos (not distributed here) in a folder containing `Violence/` and `NonViolence/`, and for step 3 the cached MobileNetV2 features (`<split>/<class>/RealLife/<video id>_wNN.npy`, listed in `../data/*_windows.csv`), which are not distributed here; create them with `../feature_extraction/`.

Two environments were used (Python 3.13 for the pose steps, 3.10 for step 03). Step 03 also gives identical files with Python 3.13, so a single Python 3.13 installation is sufficient. On 2 CPU cores, step 01 took about 25 minutes when run as two parallel processes (`--part 0 --parts 2` and `--part 1 --parts 2`).

```bash
# pose and gate
python -m venv .venv-pose && . .venv-pose/bin/activate     # Windows: .venv-pose\Scripts\activate
pip install -r requirements-pose.txt

python scripts/01_run_pose.py --dataset "<RLVS folder>"    # CPU; writes cache/
python scripts/02_run_gate.py                              # writes outputs/gate_windows.csv

# classifier (separate environment)
deactivate
python -m venv .venv-clf && . .venv-clf/bin/activate       # Windows: .venv-clf\Scripts\activate
pip install -r requirements-classifier.txt
python scripts/03_predict_windows.py --features "<features folder>" --split test
python scripts/03_predict_windows.py --features "<features folder>" --split validation

# evaluation and checks (pose environment again)
deactivate && . .venv-pose/bin/activate
python scripts/04_evaluate.py                              # add --pred outputs --gate outputs/gate_windows.csv to use your own run
python scripts/05_diagnostics.py                           # why windows are blocked (needs cache/)
python scripts/06_checks.py --dataset "<RLVS folder>"      # independent person count and re-inference
```

`yolov8n-pose.pt` is downloaded by Ultralytics if it is not present. The file used for the reported results has SHA-256 `c6fa93dd1ee4a2c18c900a45c1d864a1c6f7aba75d84f91648a30b7fb641d212`; step 1 warns if yours differs. Ultralytics is distributed under its own license.

## Verification of the reported run

- This release was re-run from step 01 to step 07 on all 300 test videos: `gate_windows.csv`, the five prediction files, `ablation_results.json` and `video_level.csv` match the files in `results/`.
- Predictions without the gate reproduce the earlier offline evaluation.
- All 300 videos match their SHA-256 ids, and all 979 windows match the manifest frame indices (maximum motion-score difference 5e-7).
- An independent re-implementation of the person count gives 0 mismatches.
- Repeating pose inference on 60 random frames gives the same detections.
- Frames are read by seeking, as in feature extraction. For 1 of those 60 frames, sequential decoding returned a different image, so exact reproduction can depend on the OpenCV/FFmpeg build.
- 54 frame reads failed (none at a window start); the previous frame was repeated.

## Limitations

- RLVS consists of internet videos, much of it handheld and close range, not domestic CCTV. The results do not transfer automatically to a deployment setting.
- The evaluation is offline and per window. The runtime alert thresholds (0.40, and 0.02 in IR mode) and the 5-of-7 rule of the live service are not applied. Clearing the stream buffer does not change which frames a window contains.
- The gate thresholds were never calibrated on validation data.
- The version of Ultralytics used by the original prototype is not recorded; this study uses 8.4.222. Handling of low-confidence keypoint coordinates differs between Ultralytics releases.
- The classifier is the final saved model (SHA-256 `df89069728995f4b0594f317a6b5a680542a2d203bba8983409f40471320a336`).
- Gate constants can be overridden by `DV_*` environment variables; leave them unset to reproduce the reported results.

## Source provenance

The reported run used gate and window functions copied from the original prototype source files:

| Original file | SHA-256 |
|---|---|
| live service | `a272ea0df1b77935975b52f82b763fabcc0b62f80b28adc8fe1c5245a47573a6` |
| local feature extraction | `65d89b22aad123ea311b83aefc2af85e9ec0cf4a277a26541b84a6e50aeac7fe` |

The files in this repository differ from those originals in language of comments and messages, paths, some identifiers (including the environment variable prefix) and removal of embedded credentials. The gate and window functions have the same logic.
