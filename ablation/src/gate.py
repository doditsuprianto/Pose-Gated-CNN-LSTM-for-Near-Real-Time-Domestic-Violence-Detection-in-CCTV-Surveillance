"""Pose and interaction functions of the live detection service (archived prototype).
Constants can be overridden by DV_* environment variables; leave them unset to reproduce the reported results.

The functions and constant assignments below are the same as in deployment/server_cnn_lstm.py.
"""
import os

import numpy as np

STAGE1_THRESHOLD = float(os.environ.get("DV_STAGE1_THRESHOLD", "0.10"))
MIN_PERSONS = 2
MIN_KEYPOINT_CONF = 0.3
MIN_INTERACTION_SCORE = 0.35
YOLO_INFER_SIZE = 416
MIN_BBOX_AREA_RATIO = 0.005
MAX_PERSON_SIZE_RATIO = 4.0
REALTIME_INTERACTION_MIN_COUNT = int(os.environ.get("DV_REALTIME_INTERACTION_MIN_COUNT", "3"))
REALTIME_PERSON_MIN_COUNT = int(os.environ.get("DV_REALTIME_PERSON_MIN_COUNT", "3"))
PASSIVE_PROXIMITY_WINDOW = int(os.environ.get("DV_PASSIVE_PROXIMITY_WINDOW", "5"))
PASSIVE_PROXIMITY_MIN_COUNT = int(os.environ.get("DV_PASSIVE_PROXIMITY_MIN_COUNT", "3"))
PASSIVE_MIN_POSE_SUPPORT_RATIO = float(
    os.environ.get("DV_PASSIVE_MIN_POSE_SUPPORT_RATIO", "0.60")
)
PASSIVE_MAX_KEYPOINT_VIOLENCE = float(
    os.environ.get("DV_PASSIVE_MAX_KEYPOINT_VIOLENCE", "0.05")
)
PASSIVE_PROXIMITY_WINDOW = max(1, PASSIVE_PROXIMITY_WINDOW)
PASSIVE_PROXIMITY_MIN_COUNT = max(
    1, min(PASSIVE_PROXIMITY_WINDOW, PASSIVE_PROXIMITY_MIN_COUNT)
)
PASSIVE_MIN_POSE_SUPPORT_RATIO = min(1.0, max(0.0, PASSIVE_MIN_POSE_SUPPORT_RATIO))
PASSIVE_MAX_KEYPOINT_VIOLENCE = max(0.0, PASSIVE_MAX_KEYPOINT_VIOLENCE)
MIN_AGGRESSIVE_MOTION_SCORE = 0.035
STATIC_CONTACT_MAX_AVG_MOTION = 0.010
STATIC_CONTACT_MAX_PEAK_MOTION = 0.025
PASSIVE_OVERLAP_IOU = 0.18
CONTACT_DENSITY_THRESHOLD = int(os.environ.get("DV_CONTACT_DENSITY_THRESHOLD", "5"))
CONTACT_SCALE_MULTIPLIER = float(os.environ.get("DV_CONTACT_SCALE_MULTIPLIER", "1.5"))
KEYPOINT_VIOLENCE_THRESHOLD = float(os.environ.get("DV_KEYPOINT_VIOLENCE_THRESHOLD", "0.10"))
NUM_FRAMES = 20
REALTIME_INTERACTION_MIN_COUNT = max(
    1, min(NUM_FRAMES, REALTIME_INTERACTION_MIN_COUNT)
)
REALTIME_PERSON_MIN_COUNT = max(1, min(NUM_FRAMES, REALTIME_PERSON_MIN_COUNT))


def clamp01(value):
    return float(max(0.0, min(1.0, value)))


def extract_keypoint_snapshot(result, max_people=4):
    if result.keypoints is None or len(result.keypoints.data) == 0:
        return None

    kps = result.keypoints.data.cpu().numpy()
    if len(kps) > max_people and result.boxes is not None:
        boxes = result.boxes.xyxy.cpu().numpy()
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        top_indices = np.argsort(areas)[-max_people:]
        kps = kps[top_indices]
    return kps


def _keypoint_person_center(person_keypoints):
    """Return a confidence-filtered pose center for temporal person matching."""
    if person_keypoints is None or len(person_keypoints) == 0:
        return None
    valid = person_keypoints[:, 2] >= MIN_KEYPOINT_CONF
    if not np.any(valid):
        return None
    return np.mean(person_keypoints[valid, :2], axis=0)


def match_keypoint_people(previous_keypoints, current_keypoints):
    """Match people between adjacent frames by nearest valid pose center."""
    if previous_keypoints is None or current_keypoints is None:
        return []

    previous_centers = [
        _keypoint_person_center(person) for person in previous_keypoints
    ]
    current_centers = [
        _keypoint_person_center(person) for person in current_keypoints
    ]
    available_current = {
        idx for idx, center in enumerate(current_centers) if center is not None
    }
    matched_pairs = []

    for previous_idx, previous_center in enumerate(previous_centers):
        if previous_center is None or not available_current:
            continue
        current_idx = min(
            available_current,
            key=lambda idx: float(
                np.sum((current_centers[idx] - previous_center) ** 2)
            ),
        )
        available_current.remove(current_idx)
        matched_pairs.append(
            (
                previous_idx,
                current_idx,
                previous_keypoints[previous_idx],
                current_keypoints[current_idx],
            )
        )

    return matched_pairs


def compute_pose_support_ratio(keypoint_window):
    """Measure how often at least two people have usable limb and core keypoints."""
    valid_window = [snapshot for snapshot in keypoint_window if snapshot is not None]
    if not valid_window:
        return 0.0

    core_indices = [0, 5, 6, 11, 12]
    extremity_indices = [9, 10, 15, 16]
    supported_frames = 0

    for snapshot in valid_window:
        reliable_people = 0
        for person in snapshot:
            core_conf = person[core_indices, 2]
            extremity_conf = person[extremity_indices, 2]
            if (
                np.count_nonzero(core_conf >= MIN_KEYPOINT_CONF) >= 3
                and np.count_nonzero(extremity_conf >= MIN_KEYPOINT_CONF) >= 2
            ):
                reliable_people += 1
        if reliable_people >= MIN_PERSONS:
            supported_frames += 1

    return float(supported_frames / max(len(keypoint_window), 1))


def is_passive_realtime_interaction(
    pose_support_ratio,
    keypoint_violence_score,
    contact_density,
    motion_context,
    kick_contact,
):
    """Return True only when multiple reliable signals describe a passive interaction."""
    contact_is_passive = (
        contact_density < CONTACT_DENSITY_THRESHOLD
        or motion_context["static_contact"]
        or motion_context["passive_overlap"]
    )
    return bool(
        pose_support_ratio >= PASSIVE_MIN_POSE_SUPPORT_RATIO
        and keypoint_violence_score < PASSIVE_MAX_KEYPOINT_VIOLENCE
        and contact_is_passive
        and not kick_contact
    )


def compute_temporal_motion_context(keypoint_window, frame_diag, interaction_detail, recent_contact):
    """Summarize limb motion so static contact/overlap is not treated as violence."""
    empty = {
        "avg_extremity_velocity": 0.0,
        "max_extremity_velocity": 0.0,
        "max_leg_velocity": 0.0,
        "closing_speed_norm": 0.0,
        "interaction_score": 0.0,
        "overlap_iou": 0.0,
        "aggressive_motion_score": 0.0,
        "motion_passed": False,
        "static_contact": False,
        "passive_overlap": False,
        "effective_threshold": STAGE1_THRESHOLD,
        "low_light": False,
    }
    valid_window = [k for k in keypoint_window if k is not None and len(k) > 0]
    if len(valid_window) < 2 or frame_diag <= 0:
        return empty

    limb_indices = [9, 10, 13, 14, 15, 16]
    leg_indices = [15, 16]
    limb_velocities = []
    leg_velocities = []

    for prev, cur in zip(valid_window[:-1], valid_window[1:]):
        for _, _, previous_person, current_person in match_keypoint_people(prev, cur):
            for kp_idx in limb_indices:
                if kp_idx >= len(previous_person) or kp_idx >= len(current_person):
                    continue
                px, py, pc = previous_person[kp_idx]
                cx, cy, cc = current_person[kp_idx]
                if pc < MIN_KEYPOINT_CONF or cc < MIN_KEYPOINT_CONF:
                    continue
                velocity = float(np.sqrt((cx - px) ** 2 + (cy - py) ** 2) / frame_diag)
                limb_velocities.append(velocity)
                if kp_idx in leg_indices:
                    leg_velocities.append(velocity)

    avg_velocity = float(np.mean(limb_velocities)) if limb_velocities else 0.0
    max_velocity = float(np.max(limb_velocities)) if limb_velocities else 0.0
    max_leg_velocity = float(np.max(leg_velocities)) if leg_velocities else 0.0

    closing_speed = interaction_detail.get("closing_speed_px", 0.0) if interaction_detail else 0.0
    avg_diag = interaction_detail.get("avg_bbox_diagonal_px", 0.0) if interaction_detail else 0.0
    try:
        closing_norm = max(0.0, float(closing_speed) / max(float(avg_diag), 1.0))
    except (TypeError, ValueError):
        closing_norm = 0.0

    aggressive_score = max(
        (0.70 * max_velocity) + (0.30 * closing_norm),
        0.90 * max_leg_velocity,
    )
    overlap_iou = float(interaction_detail.get("overlap_iou", 0.0) or 0.0) if interaction_detail else 0.0
    interaction_score = float(interaction_detail.get("interaction_score", 0.0) or 0.0) if interaction_detail else 0.0
    static_contact = (
        recent_contact and
        avg_velocity <= STATIC_CONTACT_MAX_AVG_MOTION and
        max_velocity <= STATIC_CONTACT_MAX_PEAK_MOTION
    )
    passive_overlap = (
        overlap_iou >= PASSIVE_OVERLAP_IOU and
        max_velocity <= STATIC_CONTACT_MAX_PEAK_MOTION and
        closing_norm <= 0.02
    )

    return {
        "avg_extremity_velocity": round(avg_velocity, 5),
        "max_extremity_velocity": round(max_velocity, 5),
        "max_leg_velocity": round(max_leg_velocity, 5),
        "closing_speed_norm": round(closing_norm, 5),
        "interaction_score": round(interaction_score, 5),
        "overlap_iou": round(overlap_iou, 5),
        "aggressive_motion_score": round(float(aggressive_score), 5),
        "motion_passed": bool(aggressive_score >= MIN_AGGRESSIVE_MOTION_SCORE),
        "static_contact": bool(static_contact),
        "passive_overlap": bool(passive_overlap),
        "effective_threshold": STAGE1_THRESHOLD,
        "low_light": False,
    }


def compute_keypoint_violence_score(keypoint_window, frame_diag):
    """Check if extremities are moving TOWARD other persons' cores (PHASE G/H).

    Unlike compute_temporal_motion_context which only measures velocity magnitude,
    this function also checks DIRECTION — is a wrist/ankle moving toward another
    person's head/torso/hips? This distinguishes:
    - Violence: fast arm motion directed at another person
    - Non-violence: arm motion but not aimed at anyone (waving, gesturing)

    PHASE H fix: proximity is used as a BINARY GATE (close enough to hit?),
    not as a multiplier. Previous formula `velocity * alignment * proximity`
    inflated scores when people stood close — ANY arm movement scored high
    because proximity was always ~1.0. New formula: `velocity * alignment`
    only if within striking distance.

    Returns a score 0.0-1.0. Higher = more violence-like directed motion.
    """
    valid_window = [k for k in keypoint_window if k is not None and len(k) > 0]
    if len(valid_window) < 2 or frame_diag <= 0:
        return 0.0

    violence_scores = []
    extremity_indices = [9, 10, 15, 16]  # left/right wrist, left/right ankle
    core_indices = [0, 5, 6, 11, 12]     # nose, left/right shoulder, left/right hip
    # Striking distance: extremity must be within 15% of frame diagonal from target
    # to be considered capable of violence. Beyond this, motion is not a threat.
    STRIKING_DIST_FRAC = 0.15
    MIN_VIOLENT_VELOCITY = 0.12  # ~12% of frame diagonal per frame pair
    MIN_ALIGNMENT = 0.5          # must be moving at >60° toward target

    for prev, cur in zip(valid_window[:-1], valid_window[1:]):
        if min(len(prev), len(cur)) < 2:
            continue

        for _, attacker_idx, previous_attacker, current_attacker in match_keypoint_people(prev, cur):
            for extremity_idx in extremity_indices:
                if (
                    extremity_idx >= len(previous_attacker)
                    or extremity_idx >= len(current_attacker)
                ):
                    continue

                px, py, pc = previous_attacker[extremity_idx]
                cx, cy, cc = current_attacker[extremity_idx]
                if pc < MIN_KEYPOINT_CONF or cc < MIN_KEYPOINT_CONF:
                    continue

                # Velocity vector (normalized by frame diagonal)
                dx = cx - px
                dy = cy - py
                velocity = float(np.sqrt(dx ** 2 + dy ** 2) / frame_diag)
                if velocity < MIN_VIOLENT_VELOCITY:
                    continue  # too slow to be violent (waving/filter noise)

                # Check if moving TOWARD any other person's core
                for victim_idx in range(len(cur)):
                    if victim_idx == attacker_idx:
                        continue

                    for core_idx in core_indices:
                        if core_idx >= len(cur[victim_idx]):
                            continue
                        tx, ty, tc = cur[victim_idx][core_idx]
                        if tc < MIN_KEYPOINT_CONF:
                            continue

                        # Direction from extremity current position to target
                        dir_x = tx - cx
                        dir_y = ty - cy
                        dir_mag = float(np.sqrt(dir_x ** 2 + dir_y ** 2))
                        if dir_mag < 5:
                            continue

                        # Striking distance gate: only count if within reach
                        dist_frac = dir_mag / frame_diag
                        if dist_frac > STRIKING_DIST_FRAC:
                            continue  # too far to be a strike

                        # Alignment: cosine of angle between velocity and direction
                        vel_mag = float(np.sqrt(dx ** 2 + dy ** 2))
                        if vel_mag < 1:
                            continue
                        alignment = (dx * dir_x + dy * dir_y) / (vel_mag * dir_mag)
                        alignment = max(0.0, alignment)

                        if alignment < MIN_ALIGNMENT:
                            continue  # not directly aimed at target

                        # Score = velocity * alignment (NO proximity multiplier)
                        score = velocity * alignment
                        violence_scores.append(score)

    if not violence_scores:
        return 0.0

    return float(np.max(violence_scores))


def count_persons(result, frame_area=None):
    """Count number of real persons detected by YOLO.
    Filters out tiny bounding boxes and objects with low keypoint confidence."""
    if result.boxes is None or len(result.boxes) == 0:
        return 0
        
    has_kps = result.keypoints is not None and result.keypoints.conf is not None
    boxes = result.boxes.xyxy.cpu().numpy()
    count = 0
    
    for i, b in enumerate(boxes):
        # 1. Area filter (ignore tiny people from TV screens)
        if frame_area and frame_area > 0:
            area = (b[2] - b[0]) * (b[3] - b[1])
            if area < frame_area * MIN_BBOX_AREA_RATIO:
                continue
                
        # 2. Keypoint confidence filter (ignore curtains/ghost objects)
        if has_kps:
            kp_conf = result.keypoints.conf[i].cpu().numpy()
            if np.mean(kp_conf) < MIN_KEYPOINT_CONF:
                continue
                
        count += 1
        
    return count


def check_physical_contact(result, img_w, img_h, return_details=False):
    """
    Check if any person's extremities (wrists/ankles) are very close to another person's body.
    Returns True if physical contact is detected. This is a strict semantic check.
    Uses scale-invariant distance (shoulder width or bbox size) to avoid perspective overlap errors.
    """
    no_contact_detail = {
        "contact_person": "",
        "core_person": "",
        "extremity_keypoint": "",
        "core_keypoint": "",
        "contact_distance_px": "",
        "contact_threshold_px": "",
    }
    if result.keypoints is None or len(result.keypoints.data) < 2:
        return (False, no_contact_detail) if return_details else False
        
    kps = result.keypoints.data.cpu().numpy() # (N, 17, 3)
    
    # OPTIMIZATION: with more than 4 people, keep only the 4 largest (closest to the camera).
    # This avoids an O(N^2) loop bottleneck that lowers FPS in crowded scenes.
    if len(kps) > 4 and result.boxes is not None:
        boxes = result.boxes.xyxy.cpu().numpy()
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        top_indices = np.argsort(areas)[-4:]
        kps = kps[top_indices]
    
    best_detail = no_contact_detail.copy()
    best_distance = float("inf")

    for i in range(len(kps)):
        for j in range(len(kps)):
            if i == j: continue
            
            # Estimate Person j's scale (Shoulder width)
            ls_x, ls_y, ls_c = kps[j, 5]
            rs_x, rs_y, rs_c = kps[j, 6]
            
            scale = img_w * 0.05 # default 5%
            if ls_c > MIN_KEYPOINT_CONF and rs_c > MIN_KEYPOINT_CONF:
                shoulder_width = np.sqrt((ls_x - rs_x)**2 + (ls_y - rs_y)**2)
                if shoulder_width > 10: 
                    # PHASE F: contact occurs when an extremity (wrist or ankle) lies within
                    # CONTACT_SCALE_MULTIPLIER x shoulder width of the other person's core.
                    # Default 1.5x (previously 2.5x, which was too wide and triggered false contact
                    # when people only stood close together without real contact).
                    scale = shoulder_width * CONTACT_SCALE_MULTIPLIER
            
            # Clip the scale so it is neither too small (min 5% of the width) nor too large (max 15%).
            # 15% of 640 px = 96 px (reach of a strike in the 2D frame).
            scale = np.clip(scale, img_w * 0.05, img_w * 0.15)
            
            # Person i's extremities
            for limb_idx in [9, 10, 15, 16]: 
                if limb_idx >= len(kps[i]): continue
                lx, ly, lc = kps[i, limb_idx]
                if lc < MIN_KEYPOINT_CONF: continue
                
                # Person j's core (head to hips)
                for core_idx in [0, 1, 2, 3, 4, 5, 6, 11, 12]:
                    if core_idx >= len(kps[j]): continue
                    cx, cy, cc = kps[j, core_idx]
                    if cc < MIN_KEYPOINT_CONF: continue
                    
                    dist = np.sqrt((lx - cx)**2 + (ly - cy)**2)
                    if dist < best_distance:
                        best_distance = dist
                        best_detail = {
                            "contact_person": int(i),
                            "core_person": int(j),
                            "extremity_keypoint": int(limb_idx),
                            "core_keypoint": int(core_idx),
                            "contact_distance_px": round(float(dist), 4),
                            "contact_threshold_px": round(float(scale), 4),
                        }
                    if dist < scale:
                        return (True, best_detail) if return_details else True
                        
    return (False, best_detail) if return_details else False


def compute_interaction_score(result, prev_boxes=None, frame_area=None, return_details=False):
    """Compute interaction intensity between closest pair of detected persons.
    Returns (score 0.0-1.0, current_boxes).
    Score components: proximity (0-0.5), velocity (0-0.25), overlap (0-0.25).
    Filters out screen-displayed people by bbox size checks & keypoint confidence.
    """
    empty_detail = {
        "proximity_score": 0.0,
        "velocity_score": 0.0,
        "overlap_score": 0.0,
        "interaction_score": 0.0,
        "center_distance_px": "",
        "avg_bbox_diagonal_px": "",
        "previous_distance_px": "",
        "closing_speed_px": "",
        "overlap_iou": 0.0,
        "interaction_pair": "",
    }
    if result.boxes is None or len(result.boxes) < 2:
        return (0.0, None, empty_detail) if return_details else (0.0, None)

    all_boxes = result.boxes.xyxy.cpu().numpy()  # (N, 4) x1,y1,x2,y2
    has_kps = result.keypoints is not None and result.keypoints.conf is not None

    # Filter: remove tiny bounding boxes AND invalid keypoints (ghost objects)
    valid_boxes = []
    for i, b in enumerate(all_boxes):
        # 1. Area filter
        if frame_area and frame_area > 0:
            area = (b[2]-b[0])*(b[3]-b[1])
            if area < frame_area * MIN_BBOX_AREA_RATIO:
                continue
                
        # 2. Keypoint filter
        if has_kps:
            kp_conf = result.keypoints.conf[i].cpu().numpy()
            if np.mean(kp_conf) < MIN_KEYPOINT_CONF:
                continue
                
        valid_boxes.append(b)

    boxes = np.array(valid_boxes)
    n = len(boxes)
    if n < 2:
        result_tuple = (0.0, boxes if len(boxes) > 0 else None)
        return (*result_tuple, empty_detail) if return_details else result_tuple

    # Find closest pair by center distance
    centers = np.array([(b[0]+b[2])/2 for b in boxes]), np.array([(b[1]+b[3])/2 for b in boxes])
    cx, cy = centers

    best_score = 0.0
    best_pair = (0, 1)
    min_dist = float('inf')

    for i in range(n):
        for j in range(i+1, n):
            dist = np.sqrt((cx[i]-cx[j])**2 + (cy[i]-cy[j])**2)
            if dist < min_dist:
                min_dist = dist
                best_pair = (i, j)

    i, j = best_pair

    # Size ratio check: reject if one person is much larger than the other
    area_i = (boxes[i][2]-boxes[i][0]) * (boxes[i][3]-boxes[i][1])
    area_j = (boxes[j][2]-boxes[j][0]) * (boxes[j][3]-boxes[j][1])
    if area_i > 0 and area_j > 0:
        size_ratio = max(area_i, area_j) / min(area_i, area_j)
        if size_ratio > MAX_PERSON_SIZE_RATIO:
            # One person is much bigger → smaller one is likely from a screen
            return (0.0, boxes, empty_detail) if return_details else (0.0, boxes)

    # 1. Proximity score (0-0.5): closer = higher
    # Normalize by average box diagonal
    diag_i = np.sqrt((boxes[i][2]-boxes[i][0])**2 + (boxes[i][3]-boxes[i][1])**2)
    diag_j = np.sqrt((boxes[j][2]-boxes[j][0])**2 + (boxes[j][3]-boxes[j][1])**2)
    avg_diag = (diag_i + diag_j) / 2
    if avg_diag > 0:
        proximity = max(0, 1.0 - min_dist / (avg_diag * 3))  # Close within 3x body size
    else:
        proximity = 0.0
    proximity_score = proximity * 0.5

    # 2. Velocity score (0-0.25): how fast they moved toward each other
    velocity_score = 0.0
    prev_dist = ""
    closing_speed = ""
    if prev_boxes is not None and len(prev_boxes) >= 2:
        prev_cx = np.array([(b[0]+b[2])/2 for b in prev_boxes])
        prev_cy = np.array([(b[1]+b[3])/2 for b in prev_boxes])
        # Match by closest previous box
        pi = min(range(len(prev_boxes)), key=lambda k: (prev_cx[k]-cx[i])**2 + (prev_cy[k]-cy[i])**2)
        pj = min(range(len(prev_boxes)), key=lambda k: (prev_cx[k]-cx[j])**2 + (prev_cy[k]-cy[j])**2)
        prev_dist = np.sqrt((prev_cx[pi]-prev_cx[pj])**2 + (prev_cy[pi]-prev_cy[pj])**2)
        closing_speed = prev_dist - min_dist  # Positive = getting closer
        if avg_diag > 0:
            velocity_score = max(0, min(0.25, (closing_speed / avg_diag) * 0.5))

    # 3. Overlap score (0-0.25): bounding box IoU
    x1 = max(boxes[i][0], boxes[j][0])
    y1 = max(boxes[i][1], boxes[j][1])
    x2 = min(boxes[i][2], boxes[j][2])
    y2 = min(boxes[i][3], boxes[j][3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    area_i = (boxes[i][2]-boxes[i][0]) * (boxes[i][3]-boxes[i][1])
    area_j = (boxes[j][2]-boxes[j][0]) * (boxes[j][3]-boxes[j][1])
    union = area_i + area_j - inter
    iou = inter / union if union > 0 else 0
    overlap_score = min(0.25, iou * 0.5)

    total = proximity_score + velocity_score + overlap_score
    detail = {
        "proximity_score": round(float(proximity_score), 4),
        "velocity_score": round(float(velocity_score), 4),
        "overlap_score": round(float(overlap_score), 4),
        "interaction_score": round(float(total), 4),
        "center_distance_px": round(float(min_dist), 4),
        "avg_bbox_diagonal_px": round(float(avg_diag), 4),
        "previous_distance_px": round(float(prev_dist), 4) if prev_dist != "" else "",
        "closing_speed_px": round(float(closing_speed), 4) if closing_speed != "" else "",
        "overlap_iou": round(float(iou), 4),
        "interaction_pair": f"{i}-{j}",
    }
    return (round(float(total), 3), boxes, detail) if return_details else (round(float(total), 3), boxes)
