# Trained classifier

`hybrid_model.h5` is the CNN-LSTM selected by `training/train.py` after hard-negative fine-tuning. Input: a sequence of 20 MobileNetV2 feature vectors (20 x 1280). Output: probability of the Fight class. Offline decision threshold: 0.68, applied to the mean window probability of a video.

SHA-256: `df89069728995f4b0594f317a6b5a680542a2d203bba8983409f40471320a336`

Saved with Keras 3.13.2. The live service also expects `yolov8n-pose.pt` in this folder; Ultralytics downloads it if it is missing.
