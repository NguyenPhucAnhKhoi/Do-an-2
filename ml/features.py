"""Feature extraction and 3D keypoint/occlusion augmentation for MediaPipe HandLandmarker.

Converts 21 3D hand landmarks into a 107-dimensional float32 feature vector:
  - 63 scale- and translation-invariant 3D coordinates (21 landmarks * 3)
  - 14 normalized 3D finger joint flexion angles in [0, 1]
  - 30 occlusion-robust vector features:
      * 10x 2D-only extension & hook/foreshortening ratios (immune to Z occlusion noise)
      * 10x pairwise fingertip distances (all C(5,2) pairs, rotation-invariant topology)
      * 10x 2D palm-center-relative fingertip vectors (stable when wrist/Z jitters)
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

FEATURE_DIM = 107

# 22 unaccented Vietnamese Sign Language (VSL) alphabet letters
VSL_LABELS: list[str] = [
    "A", "B", "C", "D", "E", "G", "H", "I", "K", "L",
    "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "X", "Y",
]
UNKNOWN_LABEL = "UNKNOWN"

# 14 finger joint triplets (a, b, c) where the angle is measured at vertex b
JOINT_TRIPLETS: list[tuple[int, int, int]] = [
    (0, 1, 2), (1, 2, 3), (2, 3, 4),        # Thumb
    (0, 5, 6), (5, 6, 7), (6, 7, 8),        # Index
    (0, 9, 10), (9, 10, 11), (10, 11, 12),  # Middle
    (0, 13, 14), (13, 14, 15), (14, 15, 16),  # Ring
    (0, 17, 18), (17, 18, 19),              # Pinky
]

_TRIPLET_A = np.array([t[0] for t in JOINT_TRIPLETS], dtype=np.intp)
_TRIPLET_B = np.array([t[1] for t in JOINT_TRIPLETS], dtype=np.intp)
_TRIPLET_C = np.array([t[2] for t in JOINT_TRIPLETS], dtype=np.intp)

# Occlusion-robust landmark index tables
_FINGERTIPS = np.array([4, 8, 12, 16, 20], dtype=np.intp)
_FINGER_MCPS = np.array([2, 5, 9, 13, 17], dtype=np.intp)
_FINGER_PIPS = np.array([3, 6, 10, 14, 18], dtype=np.intp)
_PALM_IDXS = np.array([0, 5, 9, 13, 17], dtype=np.intp)
_TIP_PAIR_A = np.array([4, 4, 4, 4, 8, 8, 8, 12, 12, 16], dtype=np.intp)
_TIP_PAIR_B = np.array([8, 12, 16, 20, 12, 16, 20, 16, 20, 20], dtype=np.intp)

# Finger groups for simulated self-occlusion augmentation
_FINGER_GROUPS = [
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [9, 10, 11, 12],
    [13, 14, 15, 16],
    [17, 18, 19, 20],
]


def extract_features_from_coords(coords: np.ndarray) -> np.ndarray:
    """Extract a 107-dim float32 feature vector from a (21, 3) coordinate array."""
    coords = np.asarray(coords, dtype=np.float32)
    if coords.shape != (21, 3):
        raise ValueError(f"Expected coords shape (21, 3), got {coords.shape}")

    # 1. 63 normalized 3D coordinates relative to wrist (landmark 0)
    rel_coords = coords - coords[0]
    max_dist = float(np.max(np.linalg.norm(rel_coords, axis=1)))
    if max_dist < 1e-6:
        max_dist = 1.0
    unit_coords = rel_coords / max_dist
    norm_coords = unit_coords.reshape(-1)  # 63 dims

    # 2. 14 normalized 3D joint flexion angles in [0, 1]
    v1 = rel_coords[_TRIPLET_A] - rel_coords[_TRIPLET_B]
    v2 = rel_coords[_TRIPLET_C] - rel_coords[_TRIPLET_B]
    denom = np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1)
    safe_denom = np.where(denom < 1e-8, 1.0, denom)
    cos_theta = np.clip(np.sum(v1 * v2, axis=1) / safe_denom, -1.0, 1.0)
    angles = np.where(denom < 1e-8, 0.0, np.arccos(cos_theta) / np.pi).astype(np.float32)  # 14 dims

    # 3. 30 occlusion-robust vector features (2D XY ratios + pairwise topology + palm-relative)
    xy = rel_coords[:, :2]
    max_2d = float(np.max(np.linalg.norm(xy, axis=1)))
    if max_2d < 1e-6:
        max_2d = 1.0
    xy_norm = xy / max_2d

    # 3a. 2D extension ratio: dist_2d(tip, wrist) / dist_2d(mcp, wrist) (5 dims)
    tip_wrist_2d = np.linalg.norm(xy_norm[_FINGERTIPS], axis=1)
    mcp_wrist_2d = np.maximum(np.linalg.norm(xy_norm[_FINGER_MCPS], axis=1), 0.15)
    ext_ratios = np.clip(tip_wrist_2d / mcp_wrist_2d, 0.0, 3.0).astype(np.float32)

    # 3b. 2D hook/foreshortening ratio: dist_2d(tip, pip) / dist_2d(pip, mcp) (5 dims)
    # Strongly distinguishes hooked fingers (like X) from straight (D) or fist (A/E)
    tip_pip_2d = np.linalg.norm(xy_norm[_FINGERTIPS] - xy_norm[_FINGER_PIPS], axis=1)
    pip_mcp_2d = np.maximum(
        np.linalg.norm(xy_norm[_FINGER_PIPS] - xy_norm[_FINGER_MCPS], axis=1), 0.08
    )
    hook_ratios = np.clip(tip_pip_2d / pip_mcp_2d, 0.0, 3.0).astype(np.float32)

    # 3c. Pairwise 2D fingertip distances (10 dims, rotation-invariant & Z-noise-free)
    pair_dists = np.linalg.norm(
        xy_norm[_TIP_PAIR_A] - xy_norm[_TIP_PAIR_B], axis=1
    ).astype(np.float32)

    # 3d. 2D palm-center-relative fingertip vectors (5 * 2 = 10 dims)
    palm_center_2d = np.mean(xy_norm[_PALM_IDXS], axis=0, keepdims=True)
    palm_tip_vecs = (xy_norm[_FINGERTIPS] - palm_center_2d).reshape(-1).astype(np.float32)

    return np.concatenate(
        [norm_coords, angles, ext_ratios, hook_ratios, pair_dists, palm_tip_vecs],
        axis=0,
    ).astype(np.float32)


def extract_features(landmarks: Sequence) -> np.ndarray:
    """Extract a 107-dim float32 feature vector from 21 MediaPipe NormalizedLandmarks."""
    if len(landmarks) != 21:
        raise ValueError(f"Expected 21 hand landmarks, got {len(landmarks)}")

    coords = np.array(
        [[lm.x, lm.y, lm.z] for lm in landmarks],
        dtype=np.float32,
    )
    return extract_features_from_coords(coords)


def _rotation_matrix_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
    """Build a 3x3 Euler rotation matrix (radians) around X, Y, Z axes."""
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)

    rot_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float32)
    rot_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    rot_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return (rot_z @ rot_y @ rot_x).astype(np.float32)


def simulate_occlusion(
    coords: np.ndarray,
    rng: np.random.Generator,
    z_flatten_prob: float = 0.4,
    finger_drop_prob: float = 0.5,
) -> np.ndarray:
    """Simulate real MediaPipe self-occlusion artifacts on (21, 3) hand coordinates.

    Models what happens when fingers curl behind the palm or hook toward the camera:
      - Z-depth flattening / strong Z-noise on occluded joints
      - Pulling occluded distal joints (DIP/TIP) slightly toward their parent PIP/MCP
      - Extra XY jitter on occluded fingertips
    """
    occ = np.asarray(coords, dtype=np.float32).copy()

    # 1. Depth compression / Z-noise (common when fingertips point toward camera, e.g. X)
    if rng.random() < z_flatten_prob:
        z_scale = float(rng.uniform(0.15, 0.65))
        occ[:, 2] *= z_scale
        occ[1:, 2] += rng.normal(0.0, 0.04, size=20).astype(np.float32)

    # 2. Occlude 1-2 random fingers' distal joints (DIP/TIP pulled slightly toward PIP + jitter)
    if rng.random() < finger_drop_prob:
        num_fingers = int(rng.integers(1, 3))
        chosen = rng.choice(len(_FINGER_GROUPS), size=num_fingers, replace=False)
        for f_idx in chosen:
            grp = _FINGER_GROUPS[int(f_idx)]
            pip_idx, dip_idx, tip_idx = grp[1], grp[2], grp[3]
            pull = float(rng.uniform(0.15, 0.45))
            occ[dip_idx] = (1.0 - pull * 0.5) * occ[dip_idx] + (pull * 0.5) * occ[pip_idx]
            occ[tip_idx] = (1.0 - pull) * occ[tip_idx] + pull * occ[pip_idx]
            occ[[dip_idx, tip_idx], :2] += rng.normal(0.0, 0.025, size=(2, 2)).astype(np.float32)
            occ[[dip_idx, tip_idx], 2] += rng.normal(0.0, 0.05, size=2).astype(np.float32)

    occ[0] = 0.0
    return occ


def augment_coords(
    coords: np.ndarray,
    rng: np.random.Generator,
    max_rot_z_deg: float = 15.0,
    max_rot_xy_deg: float = 10.0,
    jitter_std: float = 0.015,
    scale_jitter: float = 0.05,
    occlusion_prob: float = 0.4,
) -> np.ndarray:
    """Apply 3D wrist rotation, anisotropic scale jitter, Gaussian noise, and optional occlusion."""
    rel = np.asarray(coords, dtype=np.float32) - coords[0]

    rz = np.deg2rad(rng.uniform(-max_rot_z_deg, max_rot_z_deg))
    rx = np.deg2rad(rng.uniform(-max_rot_xy_deg, max_rot_xy_deg))
    ry = np.deg2rad(rng.uniform(-max_rot_xy_deg, max_rot_xy_deg))
    rot = _rotation_matrix_xyz(rx, ry, rz)

    aug = rel @ rot.T

    axis_scale = rng.uniform(1.0 - scale_jitter, 1.0 + scale_jitter, size=(1, 3)).astype(
        np.float32
    )
    aug = aug * axis_scale

    noise = rng.normal(0.0, jitter_std, size=aug.shape).astype(np.float32)
    noise[0] = 0.0
    aug = aug + noise

    if occlusion_prob > 0.0 and rng.random() < occlusion_prob:
        aug = simulate_occlusion(aug, rng=rng)

    return aug


def augment_feature_vector(
    feature_vec: np.ndarray,
    rng: np.random.Generator,
    max_rot_z_deg: float = 15.0,
    max_rot_xy_deg: float = 10.0,
    jitter_std: float = 0.015,
    scale_jitter: float = 0.05,
    occlusion_prob: float = 0.45,
) -> np.ndarray:
    """Augment a 107-dim feature vector in 3D landmark space (including occlusion) and recompute."""
    coords = np.asarray(feature_vec[:63], dtype=np.float32).reshape(21, 3)
    aug_coords = augment_coords(
        coords,
        rng=rng,
        max_rot_z_deg=max_rot_z_deg,
        max_rot_xy_deg=max_rot_xy_deg,
        jitter_std=jitter_std,
        scale_jitter=scale_jitter,
        occlusion_prob=occlusion_prob,
    )
    return extract_features_from_coords(aug_coords)
