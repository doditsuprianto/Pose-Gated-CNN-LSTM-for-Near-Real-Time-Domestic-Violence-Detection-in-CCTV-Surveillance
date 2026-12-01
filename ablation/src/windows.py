"""Window sampling and motion-based window selection of the feature extraction code.

The functions and constant assignments below are the same as in feature_extraction/extract_features.py.
"""
import cv2
import numpy as np

SEQUENCE_LENGTH = 20
IMAGE_SIZE = 224


def candidate_windows(total_frames, fps, target_fps, stride):
    step = max(1.0, fps / target_fps) if fps > 0 else 1.0
    sampled = np.unique(np.rint(np.arange(0, total_frames, step)).astype(np.int32))
    if len(sampled) < SEQUENCE_LENGTH:
        sampled = np.pad(sampled, (0, SEQUENCE_LENGTH - len(sampled)), mode="edge")
    starts = list(range(0, max(1, len(sampled) - SEQUENCE_LENGTH + 1), stride))
    last = max(0, len(sampled) - SEQUENCE_LENGTH)
    if starts[-1] != last:
        starts.append(last)
    return [sampled[start:start + SEQUENCE_LENGTH] for start in starts]


def select_windows(windows, maximum):
    if len(windows) <= maximum:
        return windows
    selected = np.rint(np.linspace(0, len(windows) - 1, maximum)).astype(int)
    return [windows[index] for index in np.unique(selected)]


def motion_score(capture, indices):
    previous = None
    values = []
    for frame_index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        success, frame = capture.read()
        if not success:
            continue
        gray = cv2.resize(
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (96, 96),
            interpolation=cv2.INTER_AREA,
        )
        if previous is not None:
            values.append(float(np.mean(cv2.absdiff(gray, previous))))
        previous = gray
    return float(np.mean(values)) if values else 0.0


def select_motion_windows(capture, windows, maximum, candidate_cap):
    candidates = select_windows(windows, candidate_cap)
    scored = [(motion_score(capture, indices), indices) for indices in candidates]
    selected = sorted(
        sorted(scored, key=lambda item: item[0], reverse=True)[:maximum],
        key=lambda item: int(item[1][0]),
    )
    return [item[1] for item in selected], {int(item[1][0]): item[0] for item in selected}


def read_frames(capture, indices):
    frames = []
    for frame_index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        success, frame = capture.read()
        if not success:
            frame = frames[-1].copy() if frames else np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
        frames.append(frame)
    return np.asarray(frames, dtype=np.uint8)
