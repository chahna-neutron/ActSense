import numpy as np

SEQUENCE_LENGTH = 30
NUM_LANDMARKS = 33
VALUES_PER_LANDMARK = 4
FRAME_FEATURE_SIZE = NUM_LANDMARKS * VALUES_PER_LANDMARK  # 132
VIS_THRESH = 0.45


def _angle_series(a, b, c):
    """Vectorized 2D joint angle in degrees at vertex b across all 30 frames."""
    ba = a - b
    bc = c - b
    dot = np.sum(ba * bc, axis=1)
    denom = np.linalg.norm(ba, axis=1) * np.linalg.norm(bc, axis=1) + 1e-6
    return np.degrees(np.arccos(np.clip(dot / denom, -1.0, 1.0)))


def _masked_speed(norm_xy, vis, joint_indices):
    """Computes frame-to-frame speed ONLY on frames where joints are actually visible."""
    valid_speeds = []
    for idx in joint_indices:
        diffs = np.linalg.norm(np.diff(norm_xy[:, idx, :], axis=0), axis=1)
        valid = (vis[:-1, idx] >= VIS_THRESH) & (vis[1:, idx] >= VIS_THRESH)
        if np.sum(valid) >= 5:
            valid_speeds.append(diffs[valid])
    if not valid_speeds:
        return 0.0, 0.0
    combined = np.concatenate(valid_speeds)
    return float(combined.mean()), float(np.percentile(combined, 90))


def extract_sequence_features(sequence_frames):
    """
    Converts 30 consecutive frames of 33 MediaPipe landmarks into 28 scale-invariant,
    angle-invariant, visibility-safe biomechanical features.
    """
    seq = np.asarray(sequence_frames, dtype=np.float32).reshape(
        SEQUENCE_LENGTH, NUM_LANDMARKS, VALUES_PER_LANDMARK
    )
    coords = seq[:, :, :2]  # (30, 33, 2) -> x, y only
    vis = seq[:, :, 3]      # (30, 33)

    if vis.max() < 0.1:
        vis = np.ones_like(vis)

    shoulder_mid = (coords[:, 11, :] + coords[:, 12, :]) / 2.0
    hip_mid = (coords[:, 23, :] + coords[:, 24, :]) / 2.0
    knee_mid = (coords[:, 25, :] + coords[:, 26, :]) / 2.0

    # Normalize everything by torso length so camera distance never biases features
    torso_lengths = np.linalg.norm(shoulder_mid - hip_mid, axis=1)
    scale = float(np.median(torso_lengths))
    if scale < 1e-4:
        scale = 1.0

    norm_xy = (coords - hip_mid[:, None, :]) / scale
    ankles_visible = (vis[:, 27].mean() >= VIS_THRESH) or (vis[:, 28].mean() >= VIS_THRESH)

    # 1. Sitting vs Standing posture geometry (3 features) — works from front OR side view
    thigh_dy = (knee_mid[:, 1] - hip_mid[:, 1]) / scale
    thigh_len_2d = np.linalg.norm(knee_mid - hip_mid, axis=1) / scale
    posture_feats = [
        float(thigh_dy.mean()),      # ~0.7-1.0 Standing, ~0.0-0.4 Sitting
        float(thigh_dy.std()),
        float(thigh_len_2d.mean()),  # Foreshortened when seated facing camera
    ]

    # 2. Symmetric joint angles: mean, min, std (9 features)
    hip_ang = (
        _angle_series(norm_xy[:, 11], norm_xy[:, 23], norm_xy[:, 25])
        + _angle_series(norm_xy[:, 12], norm_xy[:, 24], norm_xy[:, 26])
    ) / 2.0

    if ankles_visible:
        knee_ang = (
            _angle_series(norm_xy[:, 23], norm_xy[:, 25], norm_xy[:, 27])
            + _angle_series(norm_xy[:, 24], norm_xy[:, 26], norm_xy[:, 28])
        ) / 2.0
    else:
        # Avoid hallucinated ankle angles when feet are cropped out
        knee_ang = hip_ang

    elbow_ang = (
        _angle_series(norm_xy[:, 11], norm_xy[:, 13], norm_xy[:, 15])
        + _angle_series(norm_xy[:, 12], norm_xy[:, 14], norm_xy[:, 16])
    ) / 2.0

    angle_feats = []
    for ang in (hip_ang, knee_ang, elbow_ang):
        angle_feats.extend([float(ang.mean()), float(ang.min()), float(ang.std())])

    # 3. Vertical torso motion — separates Jumping & Running bounce from Walking/Static (6 features)
    hip_y = hip_mid[:, 1] / scale
    sh_y = shoulder_mid[:, 1] / scale
    hip_y_vel = np.abs(np.diff(hip_y))
    sh_y_vel = np.abs(np.diff(sh_y))

    vertical_feats = [
        float(hip_y.max() - hip_y.min()),
        float(hip_y.std()),
        float(np.percentile(hip_y_vel, 90)),
        float(sh_y.max() - sh_y.min()),
        float(sh_y.std()),
        float(np.percentile(sh_y_vel, 90)),
    ]

    # 4. Visibility-masked limb speeds & leg cadence (10 features)
    arm_spd_mean, arm_spd_p90 = _masked_speed(norm_xy, vis, [13, 14, 15, 16])
    knee_spd_mean, knee_spd_p90 = _masked_speed(norm_xy, vis, [25, 26])
    ankle_spd_mean, ankle_spd_p90 = _masked_speed(norm_xy, vis, [27, 28])

    knee_y_diff = norm_xy[:, 25, 1] - norm_xy[:, 26, 1]
    knee_alt_mean = float(np.abs(knee_y_diff).mean())
    knee_alt_std = float(knee_y_diff.std())
    knee_cadence = float(np.sum(np.diff(np.signbit(knee_y_diff)))) / SEQUENCE_LENGTH
    ankle_x_spread = (
        float(np.abs(norm_xy[:, 27, 0] - norm_xy[:, 28, 0]).std())
        if ankles_visible
        else 0.0
    )

    motion_feats = [
        arm_spd_mean,
        arm_spd_p90,
        knee_spd_mean,
        knee_spd_p90,
        ankle_spd_mean,
        ankle_spd_p90,
        knee_alt_mean,
        knee_alt_std,
        knee_cadence,
        ankle_x_spread,
    ]

    features = np.array(
        posture_feats + angle_feats + vertical_feats + motion_feats,
        dtype=np.float32,
    )
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)