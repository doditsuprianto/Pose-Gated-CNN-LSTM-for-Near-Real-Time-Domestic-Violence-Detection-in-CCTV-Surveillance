# Data manifests

No video is distributed. Paths are relative to the dataset folder (`Violence/`, `NonViolence/`) or to the feature folder (`<split>/<class>/RealLife/`). `video_id` is the SHA-256 of the video file.

| File | Rows | Content |
|---|---|---|
| `video_split_manifest.csv` | 1,986 videos | Split of each unique video: train 1,389, validation 297, test 300 |
| `feature_manifest.csv` | 6,464 windows | Window positions, motion scores and feature files of all splits |
| `validation_windows.csv` | 948 windows | Validation windows used by the ablation scripts |
| `test_windows.csv` | 979 windows | Test windows used by the ablation scripts |

Source dataset: [Real Life Violence Situations](https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset).
