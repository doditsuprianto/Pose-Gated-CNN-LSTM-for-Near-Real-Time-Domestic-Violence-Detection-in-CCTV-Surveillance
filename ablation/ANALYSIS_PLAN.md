# Gate ablation: analysis plan (written 2026-11-30T05:21:39Z, before any gate decision or gated metric was computed)
Same saved classifier (hybrid_model.h5), same 300 test videos / 979 windows, no retraining, no tuning.
Gate constants = defaults in the archived server_cnn_lstm.py. Decision threshold stays 0.68 (chosen on validation without gate). Video score = mean of window probabilities.
Variants (all will be reported):
 V0  no gate (existing offline evaluation)
 V1  interaction gate only (persons >=2 in >=3/20 frames AND (interaction>=0.35 in >=3/20 OR ankle contact OR keypoint cue>=0.10)); else window probability 0
 V2  PRIMARY: full gate = V1 + passive-proximity veto (>=3 of the last 5 consecutive rolling evaluations ending at the window's last sampled frame; buffer cleared when V1 fails)
 V3  secondary, as-deployed input: V2 + all-zero features for frames with no counted person
Comparisons: exact McNemar on video-level decisions vs V0; Wilson 95% CIs; window and video level; AUC; share of windows where the classifier is invoked, by class.
Known simplifications: stream buffer reset affects only periods without two people and is not allowed to change which 20 frames a window contains; runtime threshold 0.40 / IR 0.02 and 5-of-7 rule not applied; ultralytics 8.4.222 (original version not recorded).
