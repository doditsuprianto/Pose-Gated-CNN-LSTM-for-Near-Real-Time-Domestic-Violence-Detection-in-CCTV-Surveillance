# Training and evaluation

`train.py` performs, in order:

1. a grid search over 24 configurations (dropout 0.4, 0.5, 0.6; batch size 16, 32; learning rate 1e-4, 3e-4; class-weighted binary cross-entropy or focal loss), up to 27 epochs with early stopping,
2. selection of the video-level aggregator and decision threshold on the validation set,
3. hard-negative fine-tuning of the selected configuration,
4. a final evaluation on the held-out test set,
5. per-class metrics and plots.

## Run

First create the features with [`../feature_extraction/`](../feature_extraction/).

```bash
pip install -r training/requirements.txt
python training/train.py --input features_motion --output training/outputs --epochs 27 --hard-negative-epochs 4
```

New checkpoints, tables and the model are written to `training/outputs/`. The released model in `model/` is not overwritten. A feature cache is written next to the output folder (`training/training_cache/`).

The original training was run on Google Colab (NVIDIA T4 GPU), and the released model was saved with Keras 3.13.2.

A quick trial run: add `--limit-configs 1 --epochs 2 --hard-negative-epochs 1`.

## Re-run check

The command above was run on the released feature windows with 2 CPU cores, Python 3.13, TensorFlow 2.22.0 and Keras 3.15.1. It took about 34 minutes.

| | Original run (`results/`) | CPU re-run |
|---|---|---|
| Validation F1 over the 24 configurations (%) | 93.60-96.99 | 93.92-96.64 |
| Selected batch size (dropout 0.4, weighted BCE, learning rate 1e-4) | 16 | 32 |
| Aggregator / threshold | mean / 0.68 | top-3 mean / 0.71 |
| Test video accuracy (%) | 95.33 | 95.33 |
| Test video recall / specificity (%) | 93.33 / 97.33 | 94.67 / 96.00 |
| Test window accuracy (%) | 95.61 | 95.51 |

Configurations are ranked by their lowest validation metric (accuracy, precision, recall, specificity or F1). In the re-run, the three configurations with the highest validation F1 lay within 0.05 points of each other, so the selected configuration should not be read as clearly better than its neighbours. To reproduce the numbers of the article, use `model/hybrid_model.h5` with mean aggregation and threshold 0.68. The ablation scripts use that threshold (`THRESHOLD` in `ablation/src/common.py`); change it if you evaluate a newly trained model.

## Saved results of the original run (`results/`)

| File | Content |
|---|---|
| `configuration_results.csv` | Validation metrics of the 24 configurations, before hard-negative fine-tuning |
| `selected_config_history.csv` | Accuracy and loss per epoch of the selected configuration |
| `validation_threshold_sweep_final.csv` | Validation metrics for every aggregator and threshold after hard-negative fine-tuning |
| `per_class_metrics_windows.csv` | Window-level metrics per class on test (threshold 0.68), and train and validation accuracy and loss |

Selected configuration: dropout 0.4, batch size 16, learning rate 1e-4, class-weighted binary cross-entropy; mean aggregation; threshold 0.68.
