"""360-degree SO(3)-invariant Palm-Canonical feature extraction and natural articulation augmentation.

Converts 21 3D hand landmarks into a 112-dimensional float32 feature vector:
  Part A — Pure 360-degree 3D rotation-invariant hand shape (107 dims, indices 0..106):
    -  0..62  (63 dims): 21 3D landmarks projected into the orthonormal Palm-Canonical frame
                         (e_x = pinky->index across knuckles, e_y = wrist->middle MCP, e_z = e_x x e_y)
    - 63..76  (14 dims): Normalized 3D finger joint flexion angles in [0, 1]
    - 77..81   (5 dims): 3D extension ratios dist3d(tip, wrist) / dist3d(mcp, wrist)
    - 82..86   (5 dims): 3D hook ratios dist3d(tip, pip) / dist3d(pip, mcp)
    - 87..96  (10 dims): 3D pairwise fingertip distances (all C(5,2) pairs)
    - 97..100  (4 dims): 3D thumb-tip-to-knuckle distances d(4,5), d(4,9), d(4,13), d(4,17)
    - 101..105 (5 dims): 3D fingertip-to-palm-center distances (thumb..pinky)
    - 106      (1 dim) : 3D thumb-tip-to-index-PIP distance d(4,6)

  Part B — Camera-space hand orientation cues (5 dims, indices 107..111):
    - 107: e_y[1]      (verticality: -1=up, 0=sideways, +1=down — invariant to 360-deg yaw!)
    - 108: |e_y[0]|    (horizontal magnitude, L/R mirror-symmetric — invariant to 360-deg yaw!)
    - 109: e_y[2]      (forward/backward pitch tilt)
    - 110: e_x[1]      (wrist edge roll)
    - 111: |e_z[2]|    (palm flat-to-camera vs side profile)

Because Part A (0..106) is mathematically invariant to arbitrary 360-degree 3D rotations:
  - OOD prototypes (global + per-finger) operate strictly on Part A (0..106), so valid signs
    never suffer false OOD rejections at wide angles (30 deg, 90 deg, 180 deg, 360 deg).
  - Wrong finger shapes (e.g. open-thumb B) violate Part A at EVERY 360-degree angle.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

SHAPE_DIM = 111
ORIENT_DIM = 5
FEATURE_DIM = SHAPE_DIM + ORIENT_DIM  # 116

# 22 unaccented Vietnamese Sign Language (VSL) alphabet letters
VSL_LABELS: list[str] = [
    "A", "B", "C", "D", "E", "G", "H", "I", "K", "L",
    "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "X", "Y",
]
UNKNOWN_LABEL = "UNKNOWN"

# Letters whose pointing direction (UP vs SIDEWAYS vs DOWN) is semantically distinctive in VSL
DIRECTIONAL_LABELS: frozenset[str] = frozenset({"U", "R", "N", "D", "G", "K", "P", "C", "Q", "M"})

# 14 finger joint triplets (a, b, c) where the angle is measured at vertex b
JOINT_TRIPLETS: list[tuple[int, int, int]] = [
    (0, 1, 2), (1, 2, 3), (2, 3, 4),          # Thumb
    (0, 5, 6), (5, 6, 7), (6, 7, 8),          # Index
    (0, 9, 10), (9, 10, 11), (10, 11, 12),    # Middle
    (0, 13, 14), (13, 14, 15), (14, 15, 16),  # Ring
    (0, 17, 18), (17, 18, 19),                # Pinky
]

_TRIPLET_A = np.array([t[0] for t in JOINT_TRIPLETS], dtype=np.intp)
_TRIPLET_B = np.array([t[1] for t in JOINT_TRIPLETS], dtype=np.intp)
_TRIPLET_C = np.array([t[2] for t in JOINT_TRIPLETS], dtype=np.intp)

_FINGERTIPS = np.array([4, 8, 12, 16, 20], dtype=np.intp)
_FINGER_MCPS = np.array([2, 5, 9, 13, 17], dtype=np.intp)
_FINGER_PIPS = np.array([3, 6, 10, 14, 18], dtype=np.intp)
_PALM_IDXS = np.array([0, 5, 9, 13, 17], dtype=np.intp)
_KNUCKLE_IDXS = np.array([5, 9, 13, 17], dtype=np.intp)
_TIP_PAIR_A = np.array([4, 4, 4, 4, 8, 8, 8, 12, 12, 16], dtype=np.intp)
_TIP_PAIR_B = np.array([8, 12, 16, 20, 12, 16, 20, 16, 20, 20], dtype=np.intp)

# Finger groups for occlusion & articulation jitter
_FINGER_GROUPS = [
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [9, 10, 11, 12],
    [13, 14, 15, 16],
    [17, 18, 19, 20],
]

# Per-finger 360-degree-invariant feature slices inside Part A (indices 0..110)
# Every single index here is 100% invariant to arbitrary 3D rotation (SO(3))!
FINGER_SHAPE_INDICES: tuple[np.ndarray, ...] = (
    np.array([*range(3, 15), 63, 64, 65, 77, 82, 87, 88, 89, 90, 97, 98, 99, 100, 101, 106, 107, 108, 109, 110], dtype=np.intp),  # Thumb
    np.array([*range(15, 27), 66, 67, 68, 78, 83, 87, 91, 92, 93, 97, 102, 106, 107, 110], dtype=np.intp),                        # Index
    np.array([*range(27, 39), 69, 70, 71, 79, 84, 88, 91, 94, 95, 98, 103, 108], dtype=np.intp),                                  # Middle
    np.array([*range(39, 51), 72, 73, 74, 80, 85, 89, 92, 94, 96, 99, 104, 109], dtype=np.intp),                                  # Ring
    np.array([*range(51, 63), 75, 76, 81, 86, 90, 93, 95, 96, 100, 105], dtype=np.intp),                                          # Pinky
)
# Backward-compatible aliases
FINGER_FEATURE_INDICES = FINGER_SHAPE_INDICES
FINGER_INTRINSIC_INDICES = FINGER_SHAPE_INDICES


def apply_aspect_ratio(coords: np.ndarray, height: int | float, width: int | float) -> np.ndarray:
    """Convert MediaPipe image-normalized (x/W, y/H, z/W) into isotropic physical coordinates."""
    arr = np.asarray(coords, dtype=np.float32).copy()
    if width > 0 and height > 0:
        arr[:, 1] *= float(height) / float(width)
    return arr


def _compute_palm_basis(u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build orthonormal Palm-Canonical basis (e_x, e_y, e_z) from wrist-relative landmarks u."""
    ey = u[9]
    ey_n = float(np.linalg.norm(ey))
    if ey_n < 1e-6:
        ey = np.array([0.0, -1.0, 0.0], dtype=np.float32)
    else:
        ey = (ey / ey_n).astype(np.float32)

    raw_x = u[5] - u[17]
    raw_x = raw_x - float(np.dot(raw_x, ey)) * ey
    rx_n = float(np.linalg.norm(raw_x))
    if rx_n < 1e-6:
        fallback = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if abs(float(np.dot(fallback, ey))) > 0.9:
            fallback = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        raw_x = fallback - float(np.dot(fallback, ey)) * ey
        ex = (raw_x / max(float(np.linalg.norm(raw_x)), 1e-6)).astype(np.float32)
    else:
        ex = (raw_x / rx_n).astype(np.float32)

    ez = np.cross(ex, ey).astype(np.float32)
    ez_n = float(np.linalg.norm(ez))
    if ez_n < 1e-6:
        ez = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    else:
        ez = (ez / ez_n).astype(np.float32)

    return ex, ey, ez


def extract_features_from_coords(coords: np.ndarray) -> np.ndarray:
    """Extract a 112-dim float32 feature vector (107 SO(3)-invariant shape + 5 orientation)."""
    coords = np.asarray(coords, dtype=np.float32)
    if coords.shape != (21, 3):
        raise ValueError(f"Expected coords shape (21, 3), got {coords.shape}")

    # Normalize translation (wrist=0) and global scale (max_dist=1)
    rel = coords - coords[0]
    max_dist = float(np.max(np.linalg.norm(rel, axis=1)))
    if max_dist < 1e-6:
        max_dist = 1.0
    u = (rel / max_dist).astype(np.float32)

    # Orthonormal Palm-Canonical basis (exact SO(3) 360-degree invariance)
    ex, ey, ez = _compute_palm_basis(u)
    basis = np.stack([ex, ey, ez], axis=1)  # (3, 3)
    canon = (u @ basis).astype(np.float32)  # (21, 3)

    # 1. 63 Palm-Canonical 3D coordinates (dims 0..62)
    canon_flat = canon.reshape(-1)

    # 2. 14 normalized 3D joint flexion angles in [0, 1] (dims 63..76)
    v1 = u[_TRIPLET_A] - u[_TRIPLET_B]
    v2 = u[_TRIPLET_C] - u[_TRIPLET_B]
    denom = np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1)
    safe_denom = np.where(denom < 1e-8, 1.0, denom)
    cos_theta = np.clip(np.sum(v1 * v2, axis=1) / safe_denom, -1.0, 1.0)
    angles = np.where(denom < 1e-8, 0.0, np.arccos(cos_theta) / np.pi).astype(np.float32)

    # 3. 5x 3D extension ratios (dims 77..81)
    tip_wrist = np.linalg.norm(u[_FINGERTIPS], axis=1)
    mcp_wrist = np.maximum(np.linalg.norm(u[_FINGER_MCPS], axis=1), 0.15)
    ext_ratios = np.clip(tip_wrist / mcp_wrist, 0.0, 3.0).astype(np.float32)

    # 4. 5x 3D hook ratios (dims 82..86)
    tip_pip = np.linalg.norm(u[_FINGERTIPS] - u[_FINGER_PIPS], axis=1)
    pip_mcp = np.maximum(np.linalg.norm(u[_FINGER_PIPS] - u[_FINGER_MCPS], axis=1), 0.08)
    hook_ratios = np.clip(tip_pip / pip_mcp, 0.0, 3.0).astype(np.float32)

    # 5. 10x 3D pairwise fingertip distances (dims 87..96)
    pair_dists = np.linalg.norm(u[_TIP_PAIR_A] - u[_TIP_PAIR_B], axis=1).astype(np.float32)

    # 6. 4x 3D thumb-tip-to-knuckle distances d(4,5), d(4,9), d(4,13), d(4,17) (dims 97..100)
    thumb_knuckle_dists = np.linalg.norm(u[4][None, :] - u[_KNUCKLE_IDXS], axis=1).astype(np.float32)

    # 7. 5x 3D fingertip-to-palm-center distances (dims 101..105)
    palm_center = np.mean(u[_PALM_IDXS], axis=0, keepdims=True)
    palm_tip_dists = np.linalg.norm(u[_FINGERTIPS] - palm_center, axis=1).astype(np.float32)

    # 8. 1x 3D thumb-tip-to-index-PIP distance (dim 106)
    thumb_idx_pip = np.array([float(np.linalg.norm(u[4] - u[6]))], dtype=np.float32)

    # 8b. 4x 360-deg & L/R-invariant thumb-protrusion features (dims 107..110)
    # Cleanly separates O (fingertips touch thumb TIP 4: d3>d4, cos~+0.92)
    # from S (fingertips rest on thumb IP 3 while tip 4 sticks out: d3<d4, cos~+0.16)
    d3_8_diff = float(np.linalg.norm(u[3] - u[8]) - np.linalg.norm(u[4] - u[8]))
    d3_12_diff = float(np.linalg.norm(u[3] - u[12]) - np.linalg.norm(u[4] - u[12]))
    d3_16_diff = float(np.linalg.norm(u[3] - u[16]) - np.linalg.norm(u[4] - u[16]))
    v34 = u[4] - u[3]
    v38 = u[8] - u[3]
    v_denom = float(np.linalg.norm(v34) * np.linalg.norm(v38))
    thumb_dir_cos = (
        float(np.clip(float(np.dot(v34, v38)) / v_denom, -1.0, 1.0)) if v_denom > 1e-8 else 0.0
    )
    thumb_protrusion = np.array(
        [d3_8_diff, d3_12_diff, d3_16_diff, thumb_dir_cos],
        dtype=np.float32,
    )

    # 9. 5x camera-space orientation cues (dims 111..115)
    orient = np.array(
        [
            float(ey[1]),          # verticality (-1=up, 0=side, +1=down), yaw-invariant
            abs(float(ey[0])),     # horizontal magnitude, yaw-invariant & L/R symmetric
            float(ey[2]),          # pitch forward/back
            float(ex[1]),          # side-roll of palm axis
            abs(float(ez[2])),     # palm facing camera vs side profile
        ],
        dtype=np.float32,
    )

    return np.concatenate(
        [
            canon_flat,
            angles,
            ext_ratios,
            hook_ratios,
            pair_dists,
            thumb_knuckle_dists,
            palm_tip_dists,
            thumb_idx_pip,
            thumb_protrusion,
            orient,
        ],
        axis=0,
    ).astype(np.float32)


def extract_features(landmarks: Sequence) -> np.ndarray:
    """Extract a 112-dim float32 feature vector from 21 MediaPipe NormalizedLandmarks."""
    if len(landmarks) != 21:
        raise ValueError(f"Expected 21 hand landmarks, got {len(landmarks)}")

    coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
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


def _rodrigues(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """3x3 Rodrigues rotation matrix around a unit axis."""
    ax = axis / max(float(np.linalg.norm(axis)), 1e-6)
    x, y, z = float(ax[0]), float(ax[1]), float(ax[2])
    c, s = float(np.cos(angle_rad)), float(np.sin(angle_rad))
    t = 1.0 - c
    return np.array(
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ],
        dtype=np.float32,
    )


def jitter_finger_articulation(
    coords: np.ndarray,
    rng: np.random.Generator,
    max_bend_deg: float = 10.0,
    max_splay_deg: float = 4.5,
    max_thumb_deg: float = 7.5,
) -> np.ndarray:
    """Apply natural, anatomically valid per-finger articulation tolerance around a reference pose.

    Allows human signers whose fingers are slightly looser/tighter or slightly shifted from
    a single studio photo to still be recognized reliably, while keeping finger shapes valid.
    """
    c = np.asarray(coords, dtype=np.float32).copy()
    rel = c - c[0]
    ex, ey, ez = _compute_palm_basis(rel)

    # 1. Gentle natural thumb articulation around MCP (2) and IP (3)
    if max_thumb_deg > 0.0:
        r_mcp = _rodrigues(ez, float(np.deg2rad(rng.normal(0.0, max_thumb_deg * 0.45)))) @ _rodrigues(
            ey, float(np.deg2rad(rng.normal(0.0, max_thumb_deg * 0.45)))
        )
        for j in (3, 4):
            c[j] = c[2] + (c[j] - c[2]) @ r_mcp.T
        r_ip = _rodrigues(ey, float(np.deg2rad(rng.normal(0.0, max_thumb_deg * 0.55))))
        c[4] = c[3] + (c[4] - c[3]) @ r_ip.T

    # 2. Gentle natural flexion & splay tolerance on each of the 4 fingers
    for mcp in (5, 9, 13, 17):
        pip, dip, tip = mcp + 1, mcp + 2, mcp + 3
        bend_mcp = float(np.deg2rad(rng.normal(0.0, max_bend_deg * 0.45)))
        splay_mcp = float(np.deg2rad(rng.normal(0.0, max_splay_deg * 0.55)))
        r1 = _rodrigues(ex, bend_mcp) @ _rodrigues(ez, splay_mcp)
        for j in (pip, dip, tip):
            c[j] = c[mcp] + (c[j] - c[mcp]) @ r1.T

        bend_pip = float(np.deg2rad(rng.normal(0.0, max_bend_deg * 0.55)))
        r2 = _rodrigues(ex, bend_pip)
        for j in (dip, tip):
            c[j] = c[pip] + (c[j] - c[pip]) @ r2.T

        bend_dip = float(np.deg2rad(rng.normal(0.0, max_bend_deg * 0.45)))
        r3 = _rodrigues(ex, bend_dip)
        c[tip] = c[dip] + (c[tip] - c[dip]) @ r3.T

    return c


def simulate_occlusion(
    coords: np.ndarray,
    rng: np.random.Generator,
    z_flatten_prob: float = 0.4,
    finger_drop_prob: float = 0.45,
) -> np.ndarray:
    """Simulate real MediaPipe self-occlusion artifacts on (21, 3) hand coordinates."""
    occ = np.asarray(coords, dtype=np.float32).copy()

    if rng.random() < z_flatten_prob:
        z_scale = float(rng.uniform(0.25, 0.75))
        occ[:, 2] *= z_scale
        occ[1:, 2] += rng.normal(0.0, 0.03, size=20).astype(np.float32)

    if rng.random() < finger_drop_prob:
        num_fingers = int(rng.integers(1, 3))
        chosen = rng.choice(len(_FINGER_GROUPS), size=num_fingers, replace=False)
        for f_idx in chosen:
            grp = _FINGER_GROUPS[int(f_idx)]
            pip_idx, dip_idx, tip_idx = grp[1], grp[2], grp[3]
            pull = float(rng.uniform(0.10, 0.30))
            occ[dip_idx] = (1.0 - pull * 0.5) * occ[dip_idx] + (pull * 0.5) * occ[pip_idx]
            occ[tip_idx] = (1.0 - pull) * occ[tip_idx] + pull * occ[pip_idx]
            occ[[dip_idx, tip_idx], :2] += rng.normal(0.0, 0.018, size=(2, 2)).astype(np.float32)
            occ[[dip_idx, tip_idx], 2] += rng.normal(0.0, 0.035, size=2).astype(np.float32)

    occ[0] = 0.0
    return occ


def augment_coords(
    coords: np.ndarray,
    rng: np.random.Generator,
    max_rot_z_deg: float = 15.0,
    max_rot_xy_deg: float = 10.0,
    max_rot_x_deg: float | None = None,
    max_rot_y_deg: float | None = None,
    jitter_std: float = 0.014,
    scale_jitter: float = 0.05,
    occlusion_prob: float = 0.25,
    articulation_prob: float = 0.0,
    max_bend_deg: float = 10.0,
    max_splay_deg: float = 4.5,
    max_thumb_deg: float = 7.5,
    finger_len_jitter: float = 0.0,
    z_scale_range: tuple[float, float] | None = None,
) -> np.ndarray:
    """Apply finger-length/articulation jitter, 3D rotation, scale jitter, webcam Z-drift & occlusion."""
    base = np.asarray(coords, dtype=np.float32).copy()

    # Cross-person per-finger length variation (short vs long fingers)
    if finger_len_jitter > 0.0:
        for grp in _FINGER_GROUPS:
            f_scale = float(rng.uniform(1.0 - finger_len_jitter, 1.0 + finger_len_jitter))
            anchor = base[grp[0]].copy()
            for j in grp[1:]:
                base[j] = anchor + (base[j] - anchor) * f_scale

    if articulation_prob > 0.0 and rng.random() < articulation_prob:
        base = jitter_finger_articulation(
            base,
            rng=rng,
            max_bend_deg=max_bend_deg,
            max_splay_deg=max_splay_deg,
            max_thumb_deg=max_thumb_deg,
        )

    rel = base - base[0]
    max_d = float(np.max(np.linalg.norm(rel, axis=1)))
    if max_d > 1e-6:
        rel = (rel / max_d).astype(np.float32)

    rx_lim = max_rot_xy_deg if max_rot_x_deg is None else max_rot_x_deg
    ry_lim = max_rot_xy_deg if max_rot_y_deg is None else max_rot_y_deg

    rz = float(np.deg2rad(rng.uniform(-max_rot_z_deg, max_rot_z_deg)))
    rx = float(np.deg2rad(rng.uniform(-rx_lim, rx_lim)))
    ry = float(np.deg2rad(rng.uniform(-ry_lim, ry_lim)))
    rot = _rotation_matrix_xyz(rx, ry, rz)

    aug = rel @ rot.T

    axis_scale = rng.uniform(1.0 - scale_jitter, 1.0 + scale_jitter, size=(1, 3)).astype(
        np.float32
    )
    aug = aug * axis_scale

    # Simulate real live-webcam MediaPipe Z-depth scale variation (camera Z axis)
    if z_scale_range is not None:
        z_mult = float(rng.uniform(z_scale_range[0], z_scale_range[1]))
        aug[:, 2] *= z_mult

    noise = rng.normal(0.0, jitter_std, size=aug.shape).astype(np.float32)
    noise[0] = 0.0
    aug = aug + noise

    if occlusion_prob > 0.0 and rng.random() < occlusion_prob:
        aug = simulate_occlusion(aug, rng=rng)

    return aug


def augment_feature_vector(
    feature_vec: np.ndarray,
    rng: np.random.Generator,
    noise_std: float = 0.012,
    **_kwargs,
) -> np.ndarray:
    """Fallback feature-space jitter when raw 3D coords are unavailable."""
    aug = np.asarray(feature_vec, dtype=np.float32).copy()
    aug += rng.normal(0.0, noise_std, size=aug.shape).astype(np.float32)
    return aug
