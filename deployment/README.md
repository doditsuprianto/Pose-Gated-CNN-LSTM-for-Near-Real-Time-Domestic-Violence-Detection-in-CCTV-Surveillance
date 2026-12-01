# Live detection service

A research prototype that reads CCTV streams over RTSP, applies YOLOv8n-Pose and the interaction gate, classifies 20-frame windows, raises alerts and stores evidence in Firebase. A web interface is served from `web/`.

**This code is not hardened for production use. Run it only on a trusted network.**

## Setup

1. Install the dependencies:
   ```bash
   pip install -r deployment/requirements.txt
   ```
2. Create your own Firebase project (Firestore, Storage, Cloud Messaging). Save its service account key as `deployment/firebase-key.json`.
3. Copy `deployment/.env.example` to `deployment/.env` and fill in your values.
4. Start the server from the repository root:
   ```bash
   python deployment/server_cnn_lstm.py --port 5000
   ```
5. Open `http://localhost:5000`.

Never commit `.env` or the Firebase key. Both are listed in `.gitignore`.

## Secrets you must supply

| What | Where to put it | Needed for |
|---|---|---|
| Firebase service account key | `deployment/firebase-key.json` | required to start the server |
| `DV_SECRET_KEY` | `deployment/.env` | logins that survive a restart |
| `DV_ADMIN_PASSWORD`, `DV_USER_PASSWORD` | `deployment/.env` | bootstrap accounts |
| `DV_FIREBASE_*` web values and VAPID key | `deployment/.env` | web push alerts only |

The server stops with an explanatory message if the key file is missing.

## Accounts

No default password is shipped. An `admin` or `user` bootstrap account exists only if its password is set in `.env`. If `DV_SECRET_KEY` is empty, a random key is generated at each start, so sessions do not survive a restart.

## Model files

`model/hybrid_model.h5` is included. `model/yolov8n-pose.pt` is downloaded by Ultralytics on the first start, and the MobileNetV2 ImageNet weights by Keras, so the first start needs internet access.

## Settings

Most gate and alert constants can be overridden with `DV_*` environment variables. The defaults include a real-time threshold of 0.40 (0.02 in infrared mode) and a base threshold of 0.10 for uploaded videos. These values were set for an earlier prototype and were not recalibrated for the released classifier, whose offline threshold is 0.68.

Outputs (evidence clips, logs) are written to a `dv_output` folder in the system temporary directory; override with `DV_OUTPUT_FOLDER` and `DV_EVIDENCE_FOLDER`.
