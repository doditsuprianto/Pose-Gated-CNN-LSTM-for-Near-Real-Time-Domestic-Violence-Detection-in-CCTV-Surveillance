# Feature extraction

`extract_features.py`:

1. identifies videos by SHA-256 and excludes identical duplicates,
2. assigns each video to train, validation or test (70/15/15 per class, seed 42),
3. selects up to 5 motion-rich windows of 20 frames per video (sampled at 6 FPS),
4. saves MobileNetV2 (ImageNet) features of each window as a `.npy` array of shape 20 x 1280.

## Run

```bash
pip install -r feature_extraction/requirements.txt
python feature_extraction/extract_features.py --input Dataset --output features_motion
```

The input folder must contain `Violence/` (Fight) and `NonViolence/` (NonFight). The MobileNetV2 weights are downloaded on the first run. Use `--batch-start` and `--batch-end` to process a subset of videos. Each such run writes a `feature_manifest.csv` that lists only its own batch. After the last batch, run the command once **without** these two options: existing feature files are reused and the complete manifest is written.

## Output

```
features_motion/
  video_split_manifest.csv
  feature_manifest.csv
  extraction_monitor.csv
  <split>/<class>/RealLife/<video id>_wNN.npy
```

The manifests of the original run are in [`../data/`](../data/) for comparison.
