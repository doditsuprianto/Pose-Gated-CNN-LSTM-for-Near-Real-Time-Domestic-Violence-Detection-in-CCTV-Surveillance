# Pose-Gated CNN-LSTM for Near-Real-Time Domestic Violence Detection in CCTV Surveillance

Code, data split manifests, saved results and the trained classifier that accompany the article of the same title.

```
CCTV frames -> YOLOv8n-Pose -> interaction gate -> MobileNetV2 features -> CNN-LSTM (20 frames) -> alert (5 of 7)
```

## Repository map

| Folder | Content | Start here |
|---|---|---|
| [`feature_extraction/`](feature_extraction/) | Video de-duplication, 70/15/15 video-level split, window selection and MobileNetV2 features | `extract_features.py` |
| [`training/`](training/) | CNN-LSTM grid search, hard-negative fine-tuning, validation-based threshold selection, test evaluation, and the saved result tables | `train.py` |
| [`ablation/`](ablation/) | Offline ablation of the interaction gate with saved predictions and metrics | `scripts/04_evaluate.py` |
| [`deployment/`](deployment/) | Live detection service (RTSP, gate, classifier, alerts, evidence) and web interface | `server_cnn_lstm.py` |
| [`data/`](data/) | Split and window manifests (no videos) | `video_split_manifest.csv` |
| [`model/`](model/) | Trained CNN-LSTM classifier | `hybrid_model.h5` |

Run all commands from the repository root unless a folder's README says otherwise.

## Main results

Held-out test set of 300 videos (150 Fight, 150 NonFight), classifier threshold 0.68 selected on the validation set.

| Evaluation | Accuracy % | Recall % | Specificity % | F1 % |
|---|---|---|---|---|
| Classifier without gate, video level | 95.33 | 93.33 | 97.33 | 95.24 |
| Classifier with the full interaction gate, video level | 79.33 | 60.67 | 98.00 | 74.59 |

The gate reduces the number of classifier calls but lowers recall substantially. See [`ablation/README.md`](ablation/README.md).

## Quick check without the dataset

```bash
pip install numpy
cd ablation
python scripts/04_evaluate.py      # recomputes the ablation metrics from saved predictions
python scripts/07_calibration.py
```

## Reproducing the pipeline

1. Download the [Real Life Violence Situations dataset](https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset) and place the `Violence/` and `NonViolence/` folders in `Dataset/`.
2. Extract features: see [`feature_extraction/README.md`](feature_extraction/README.md).
3. Train and evaluate: see [`training/README.md`](training/README.md).
4. Run the gate ablation: see [`ablation/README.md`](ablation/README.md).
5. Run the live service: see [`deployment/README.md`](deployment/README.md).

Each folder has its own requirements file. A separate virtual environment per stage is recommended.

## Tested before release

Run on Linux, CPU only, with the data of the original study.

| Stage | What was run | Outcome |
|---|---|---|
| Ablation | Steps 01-07 on all 300 test videos and the released feature windows | Gate decisions, predictions and metrics identical to `ablation/results/` |
| Training | Full grid of 24 configurations, hard-negative tuning and test evaluation on the released features | Completed; test video accuracy 95.33% (details in `training/README.md`) |
| Feature extraction | Split of the full dataset (2,000 files); window selection on 24 videos | Split identical for all 1,986 videos; the 81 windows have identical frame indices and motion scores. Feature values were not compared (see below) |
| Live service | Start-up, login and analysis of one uploaded video | Completed, with a stand-in for Firebase |

The ImageNet weights of MobileNetV2 could not be downloaded in the test environment, so feature extraction and the live service were exercised with randomly initialised weights. RTSP streams, a real Firebase project, push alerts and execution on Windows were not tested.

## Secrets

No credentials are included. Feature extraction, training and the ablation need none. The live service needs your own Firebase key, passwords and session key; every such place is marked `SECRET` or `REPLACE` in `deployment/server_cnn_lstm.py` and `deployment/.env.example`.

## Scope and limitations

- The classifier was trained and evaluated on a single public dataset of internet videos, not on domestic CCTV footage.
- The scripts were derived from the original research notebooks and prototype. For this release, comments and messages are in English, local paths were replaced by repository-relative paths, some identifiers were renamed and embedded credentials were removed.
- The files in `training/results/` and `model/` come from the original run. A re-run on other hardware can select a different configuration, aggregator and threshold, because the best configurations differ only marginally on the validation set (see [`training/README.md`](training/README.md)).
- The field test and latency figures reported in the article were obtained with an earlier prototype build whose classifier weights and runtime settings were not archived. They cannot be reproduced with this repository.
- The alert thresholds built into the live service differ from the offline threshold of 0.68 and were not recalibrated for the released classifier.

## Not included

Videos, extracted feature arrays, YOLOv8n-Pose weights, intermediate checkpoints and any credentials. The dataset and third-party libraries are subject to their own licenses.
