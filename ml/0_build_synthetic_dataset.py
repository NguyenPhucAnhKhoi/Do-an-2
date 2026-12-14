"""Step 0: Build full 22-letter VSL hand_dataset.npz prioritizing assets/Pose/*.png.

Smart image catching pipeline:
  1. Primary source: assets/Pose/<LABEL>.(png|jpg|jpeg|webp) — automatically detects
     and inpaints teal skeleton overlays (if present), downscales to optimal MediaPipe
     size (max 800px), adds clean white padding, and extracts both orig & flipped poses.
  2. Secondary source: assets/synthetic/<LABEL>/* — adds multi-signer diversity.
  3. Fallback / angle diversity: calibrated 3D kinematic poses (vsl_poses.py).

Output:
  hand_dataset.npz with 22 classes x 200 samples = 4,400 samples (X: 4400 x 107, coords: 4400 x 21 x 3).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from features import (
    DIRECTIONAL_LABELS,
    FINGER_SHAPE_INDICES,
    UNKNOWN_LABEL,
    VSL_LABELS,
    apply_aspect_ratio,
    augment_coords,
    extract_features_from_coords,
)
from vsl_poses import synthesize_pose_coords, synthesize_unknown_pose_coords

LABELS = VSL_LABELS
SAMPLES_PER_CLASS = 360
UNKNOWN_SAMPLES = 1200
RANDOM_SEED = 42

DEFAULT_POSE_WEIGHT = 1.5
DEFAULT_SYNTH_WEIGHT = 1.1
DEFAULT_KINEMATIC_WEIGHT = 0.75
DEFAULT_UNKNOWN_WEIGHT = 1.05
DEFAULT_POSE_RATIO_WITH_SYNTH = 0.55
DEFAULT_POSE_RATIO_NO_SYNTH = 0.80

# Letters whose canonical pose has a tucked thumb (E.png has side-bent thumb, so exclude E)
TUCKED_THUMB_LABELS = ("B", "H", "I", "M", "N", "R", "U", "V")
# Letters with tightly closed adjacent extended fingers — NEVER include 'U' (splaying U produces valid 'V'!)
TIGHT_FINGER_LABELS = ("B", "M", "N")
# Letters where flipping one finger's curl state creates a common real-world wrong pose
SINGLE_FINGER_FLIP_LABELS = ("A", "B", "D", "E", "I", "L", "U", "V", "Y")

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
DATA_DIR = ROOT_DIR / "data"
MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
ASSETS_DIR = ROOT_DIR / "assets"
POSE_DIRS = [ASSETS_DIR / "pose_sample", ASSETS_DIR / "Pose"]
SYNTHETIC_DIR = ASSETS_DIR / "synthetic"
DATASET_PATH = DATA_DIR / "hand_dataset.npz"

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def preprocess_for_mediapipe(path: Path, max_side: int = 800, pad: int = 60) -> np.ndarray:
    """Load image safely on Windows Unicode paths, remove teal skeleton overlay if present, and pad."""
    raw = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Failed to decode image: {path}")

    h, w = bgr.shape[:2]
    scale = min(1.0, float(max_side) / max(h, w, 1))
    if scale < 1.0:
        bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    # Detect teal/cyan skeleton overlay (H in [70, 120], S >= 35, V >= 40) and inpaint cleanly
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    teal_mask = cv2.inRange(hsv, (70, 35, 40), (120, 255, 255))
    teal_ratio = float(np.count_nonzero(teal_mask)) / max(teal_mask.size, 1)
    if teal_ratio > 0.002:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        dilated = cv2.dilate(teal_mask, kernel, iterations=1)
        bgr = cv2.inpaint(bgr, dilated, 7, cv2.INPAINT_TELEA)

    if pad > 0:
        bgr = cv2.copyMakeBorder(
            bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255)
        )
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def create_image_landmarker() -> vision.HandLandmarker:
    """Initialize MediaPipe HandLandmarker in IMAGE mode."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing MediaPipe model: {MODEL_PATH}")

    base_options = mp_python.BaseOptions(model_asset_buffer=MODEL_PATH.read_bytes())
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.15,
    )
    return vision.HandLandmarker.create_from_options(options)


def find_pose_images(label: str) -> list[Path]:
    """Find user-provided reference pose photos in assets/pose_sample/ (or assets/Pose/)."""
    matches: list[Path] = []
    seen: set[Path] = set()
    for pose_dir in POSE_DIRS:
        if not pose_dir.exists():
            continue
        for ext in sorted(IMAGE_EXTS):
            cand = pose_dir / f"{label}{ext}"
            if cand.exists() and cand.resolve() not in seen:
                seen.add(cand.resolve())
                matches.append(cand)
        sub = pose_dir / label
        if sub.is_dir():
            for p in sorted(sub.iterdir()):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS and p.resolve() not in seen:
                    seen.add(p.resolve())
                    matches.append(p)
    return matches


def find_synthetic_images(label: str) -> list[Path]:
    """Find additional photos in assets/synthetic/<LABEL>/."""
    synth_folder = SYNTHETIC_DIR / label
    synth_folder.mkdir(parents=True, exist_ok=True)
    return [
        p
        for p in sorted(synth_folder.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]


def _mirror_x_coords(coords: np.ndarray) -> np.ndarray:
    """Exact 3D horizontal mirror (Left hand <-> Right hand) preserving exact geometry."""
    m = coords.copy()
    m[:, 0] = -m[:, 0]
    return m


def extract_poses_from_paths(
    landmarker: vision.HandLandmarker,
    paths: list[Path],
    pad: int = 60,
    use_image_flip: bool = True,
) -> list[np.ndarray]:
    """Run MediaPipe and return exact L/R 3D-mirrored isotropic coordinate pairs.

    Pairing every detected pose with its exact 3D mirror guarantees 100% Left/Right-hand
    symmetry (fixing asymmetric MediaPipe detections on side-profile letters like O and S).
    """
    detected: list[np.ndarray] = []
    for img_path in paths:
        rgb = preprocess_for_mediapipe(img_path, pad=pad)
        h, w = rgb.shape[:2]
        variants = (rgb, np.ascontiguousarray(cv2.flip(rgb, 1))) if use_image_flip else (rgb,)
        for variant_rgb in variants:
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=variant_rgb)
            res = landmarker.detect(mp_img)
            if res.hand_landmarks:
                coords = np.array(
                    [[lm.x, lm.y, lm.z] for lm in res.hand_landmarks[0]],
                    dtype=np.float32,
                )
                iso = apply_aspect_ratio(coords, h, w)
                detected.append(iso)
                detected.append(_mirror_x_coords(iso))
    return detected


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-6 else np.array([0.0, -1.0, 0.0], dtype=np.float32)


def _palm_frame(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return orthonormal palm basis (out_thumb_dir, up_dir, palm_normal)."""
    up_dir = _unit(coords[9] - coords[0])
    raw_out = coords[5] - coords[17]
    raw_out = raw_out - float(np.dot(raw_out, up_dir)) * up_dir
    out_dir = _unit(raw_out)
    normal = _unit(np.cross(out_dir, up_dir))
    return out_dir, up_dir, normal


def _rotation_limits_for_label(label: str) -> tuple[float, float, float]:
    """Return (max_rot_x_pitch, max_rot_y_yaw, max_rot_z_roll) in degrees.

    - Non-directional letters (A, B, E, H, I, L, O, S, T, V, X, Y): full 360-deg yaw & roll!
    - Directional letters (U/R/N, D/G, K/P, C/Q, M): full 360-deg yaw + wide pitch + safe +-35 deg roll
      so pointing direction stays unambiguous (e.g. U up vs R sideways vs N down).
    """
    if label in DIRECTIONAL_LABELS:
        return 65.0, 180.0, 35.0
    return 80.0, 180.0, 180.0


def perturb_open_thumb(coords: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Take a tucked-thumb pose (e.g., B, E, U, V) and stick the thumb straight OUT.

    Starts at 24 deg outward so naturally relaxed valid tucked thumbs (+-7.5 deg tolerance)
    are accepted while clearly open thumbs (like flat-palm B) are strictly rejected as UNKNOWN.
    """
    c = coords.copy()
    out_dir, up_dir, _ = _palm_frame(c)
    out_deg = float(rng.uniform(24.0, 80.0))
    rad = np.deg2rad(out_deg)
    thumb_dir = _unit(np.sin(rad) * out_dir + np.cos(rad) * up_dir)
    l23 = max(float(np.linalg.norm(c[3] - c[2])), 0.08)
    l34 = max(float(np.linalg.norm(c[4] - c[3])), 0.07)
    # Slight realistic outward shift of MCP when opening thumb
    c[2] = c[2] + out_dir * float(rng.uniform(0.0, 0.03))
    c[3] = c[2] + thumb_dir * l23
    c[4] = c[3] + thumb_dir * l34
    return c, 0  # finger index 0 = Thumb


def perturb_splay_fingers(coords: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Spread extended fingers wide apart on tight-finger letters (e.g., B, U, M, N)."""
    c = coords.copy()
    out_dir, up_dir, _ = _palm_frame(c)
    palm_scale = max(float(np.linalg.norm(c[9] - c[0])), 0.2)
    # Identify extended non-thumb fingers by tip-to-wrist distance
    splay_signs = {1: 1.0, 2: 0.25, 3: -0.45, 4: -1.15}
    mcps = {1: 5, 2: 9, 3: 13, 4: 17}
    spread_strength = float(rng.uniform(0.22, 0.42))
    moved_finger = 1
    for f_idx, mcp in mcps.items():
        tip = mcp + 3
        ext_len = float(np.linalg.norm(c[tip] - c[mcp]))
        if ext_len > 0.45 * palm_scale:
            moved_finger = f_idx
            ang = splay_signs[f_idx] * spread_strength
            # Rotate segments around palm normal (in out_dir / up_dir plane)
            for j in (mcp + 1, mcp + 2, tip):
                rel = c[j] - c[mcp]
                proj_out = float(np.dot(rel, out_dir))
                proj_up = float(np.dot(rel, up_dir))
                rem = rel - proj_out * out_dir - proj_up * up_dir
                ca, sa = float(np.cos(ang)), float(np.sin(ang))
                new_out = proj_out * ca + proj_up * sa
                new_up = -proj_out * sa + proj_up * ca
                c[j] = c[mcp] + new_out * out_dir + new_up * up_dir + rem
    return c, moved_finger


def perturb_flip_one_finger(coords: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Flip one non-thumb finger between straight and curled to create a 1-finger-wrong pose."""
    c = coords.copy()
    out_dir, up_dir, normal = _palm_frame(c)
    palm_scale = max(float(np.linalg.norm(c[9] - c[0])), 0.2)
    f_idx = int(rng.integers(1, 5))  # 1=Index, 2=Middle, 3=Ring, 4=Pinky
    mcp = [5, 9, 13, 17][f_idx - 1]
    pip, dip, tip = mcp + 1, mcp + 2, mcp + 3
    l1 = max(float(np.linalg.norm(c[pip] - c[mcp])), 0.12 * palm_scale)
    l2 = max(float(np.linalg.norm(c[dip] - c[pip])), 0.08 * palm_scale)
    l3 = max(float(np.linalg.norm(c[tip] - c[dip])), 0.07 * palm_scale)

    cur_ext = float(np.linalg.norm(c[tip] - c[mcp]))
    if cur_ext > 0.55 * palm_scale:
        # Currently extended -> curl tightly into palm
        curl_dir = _unit(-0.35 * up_dir + 0.94 * normal)
        back_dir = _unit(-0.92 * up_dir - 0.38 * normal)
        c[pip] = c[mcp] + 0.65 * l1 * curl_dir
        c[dip] = c[pip] + 0.85 * l2 * back_dir
        c[tip] = c[dip] + 0.85 * l3 * back_dir
    else:
        # Currently curled -> extend straight out along finger axis
        splay = float(rng.uniform(-0.22, 0.22))
        ext_dir = _unit(up_dir + splay * out_dir)
        c[pip] = c[mcp] + l1 * ext_dir
        c[dip] = c[pip] + l2 * ext_dir
        c[tip] = c[dip] + l3 * ext_dir
    return c, f_idx


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build VSL hand_dataset.npz from assets/pose_sample + assets/synthetic + kinematic fallback."
    )
    parser.add_argument(
        "--pose-weight",
        type=float,
        default=DEFAULT_POSE_WEIGHT,
        help=f"Per-sample training loss weight for pose_sample data (default: {DEFAULT_POSE_WEIGHT})",
    )
    parser.add_argument(
        "--synth-weight",
        type=float,
        default=DEFAULT_SYNTH_WEIGHT,
        help=f"Per-sample training loss weight for assets/synthetic data (default: {DEFAULT_SYNTH_WEIGHT})",
    )
    parser.add_argument(
        "--kinematic-weight",
        type=float,
        default=DEFAULT_KINEMATIC_WEIGHT,
        help=f"Per-sample training loss weight for 3D kinematic fallback (default: {DEFAULT_KINEMATIC_WEIGHT})",
    )
    parser.add_argument(
        "--unknown-weight",
        type=float,
        default=DEFAULT_UNKNOWN_WEIGHT,
        help=f"Per-sample training loss weight for UNKNOWN negatives (default: {DEFAULT_UNKNOWN_WEIGHT})",
    )
    parser.add_argument(
        "--pose-ratio",
        type=float,
        default=DEFAULT_POSE_RATIO_WITH_SYNTH,
        help=f"Share of samples per class from pose_sample when synthetic photos exist (default: {DEFAULT_POSE_RATIO_WITH_SYNTH})",
    )
    return parser.parse_args()


def _render_progress(step: int, total: int, info: str, bar_width: int = 24) -> None:
    ratio = min(max(step / max(total, 1), 0.0), 1.0)
    filled = int(round(bar_width * ratio))
    bar = "#" * filled + "-" * (bar_width - filled)
    pct = ratio * 100.0
    line = f"\r  [Dataset] [{bar}] {pct:5.1f}% ({step:2d}/{total}) | {info}"
    sys.stdout.write(line.ljust(92))
    sys.stdout.flush()


def main() -> None:
    args = parse_args()
    pose_weight = float(args.pose_weight)
    synth_weight = float(args.synth_weight)
    kinematic_weight = float(args.kinematic_weight)
    unknown_weight = float(args.unknown_weight)
    pose_ratio_with_synth = float(np.clip(args.pose_ratio, 0.1, 0.95))
    total_classes = len(LABELS) + 1  # 22 VSL letters + UNKNOWN

    print(
        f"Building VSL dataset | weights: pose={pose_weight:.2f}, "
        f"synthetic={synth_weight:.2f}, kinematic={kinematic_weight:.2f}, "
        f"unknown={unknown_weight:.2f} | pose_ratio(with synth)={pose_ratio_with_synth:.0%}"
    )
    _render_progress(0, total_classes, "Khoi tao MediaPipe...")

    rng = np.random.default_rng(RANDOM_SEED)
    all_x: list[np.ndarray] = []
    all_coords: list[np.ndarray] = []
    all_y: list[int] = []
    all_weights: list[float] = []
    all_ood_clean: list[bool] = []

    with create_image_landmarker() as landmarker:
        # Build 22 real VSL letter classes first
        vsl_clean_cores: list[np.ndarray] = []
        pose_coords_by_label: dict[str, list[np.ndarray]] = {}
        pose_feats_by_label: dict[str, list[np.ndarray]] = {}

        for class_idx, label in enumerate(LABELS):
            pose_paths = find_pose_images(label)
            synth_paths = find_synthetic_images(label)

            pose_coords = extract_poses_from_paths(landmarker, pose_paths, pad=60, use_image_flip=True)
            # For large synthetic folders (e.g. 100 photos/class), extract orig + exact 3D mirror for clean 50/50 L/R balance
            synth_coords = extract_poses_from_paths(landmarker, synth_paths, pad=20, use_image_flip=False)
            pose_coords_by_label[label] = pose_coords
            pose_feats_by_label[label] = [extract_features_from_coords(c) for c in pose_coords]

            class_coords: list[np.ndarray] = []
            class_weights: list[float] = []
            class_ood_clean: list[bool] = []

            # 1. Primary quota from user's assets/pose_sample/<LABEL>
            rx_lim, ry_lim, rz_lim = _rotation_limits_for_label(label)
            pose_count = 0
            if pose_coords:
                pose_quota = int(
                    SAMPLES_PER_CLASS
                    * (pose_ratio_with_synth if synth_coords else DEFAULT_POSE_RATIO_NO_SYNTH)
                )
                for c in pose_coords:
                    if len(class_coords) < pose_quota:
                        class_coords.append(c.copy())
                        class_weights.append(pose_weight)
                        class_ood_clean.append(True)
                while len(class_coords) < pose_quota:
                    src = pose_coords[int(rng.integers(0, len(pose_coords)))]
                    # 25% front-focused + 75% wide 360-deg coverage, with natural cross-person finger tolerance
                    use_wide = rng.random() < 0.75
                    use_occ = rng.random() < 0.16
                    # Allow wide natural splay variation on V while keeping U tight so U and V separate cleanly
                    splay_tol = 11.0 if label == "V" else (2.5 if label == "U" else 5.5)
                    class_coords.append(
                        augment_coords(
                            src,
                            rng=rng,
                            max_rot_x_deg=rx_lim if use_wide else 25.0,
                            max_rot_y_deg=ry_lim if use_wide else 35.0,
                            max_rot_z_deg=rz_lim if use_wide else min(rz_lim, 25.0),
                            jitter_std=0.016,
                            scale_jitter=0.09,
                            occlusion_prob=1.0 if use_occ else 0.0,
                            articulation_prob=0.78,
                            max_bend_deg=12.5,
                            max_splay_deg=splay_tol,
                            max_thumb_deg=8.5,
                            finger_len_jitter=0.10,
                            z_scale_range=(0.45, 1.40),
                        )
                    )
                    class_weights.append(pose_weight)
                    class_ood_clean.append(not use_occ)
                pose_count = len(class_coords)

            # 2. Secondary quota from assets/synthetic/<LABEL> (evenly shuffled across ALL images, L/R paired!)
            synth_count = 0
            if synth_coords:
                target_after_synth = int(
                    SAMPLES_PER_CLASS * (0.90 if pose_coords else 0.75)
                )
                synth_quota = max(0, target_after_synth - len(class_coords))
                # synth_coords is stored as [orig_0, mirror_0, orig_1, mirror_1, ...]
                n_pairs = len(synth_coords) // 2
                pair_order = rng.permutation(n_pairs)
                picked_pairs = pair_order[: max(1, synth_quota // 2)]
                for p_idx in picked_pairs:
                    for off in (0, 1):
                        if len(class_coords) < target_after_synth:
                            class_coords.append(synth_coords[int(p_idx) * 2 + off].copy())
                            class_weights.append(synth_weight)
                            class_ood_clean.append(True)
                while len(class_coords) < target_after_synth:
                    src = synth_coords[int(rng.integers(0, len(synth_coords)))]
                    use_wide = rng.random() < 0.75
                    use_occ = rng.random() < 0.16
                    splay_tol = 10.0 if label == "V" else (2.5 if label == "U" else 5.0)
                    class_coords.append(
                        augment_coords(
                            src,
                            rng=rng,
                            max_rot_x_deg=rx_lim if use_wide else 25.0,
                            max_rot_y_deg=ry_lim if use_wide else 35.0,
                            max_rot_z_deg=rz_lim if use_wide else min(rz_lim, 25.0),
                            jitter_std=0.016,
                            scale_jitter=0.09,
                            occlusion_prob=1.0 if use_occ else 0.0,
                            articulation_prob=0.65,
                            max_bend_deg=11.0,
                            max_splay_deg=splay_tol,
                            max_thumb_deg=7.5,
                            finger_len_jitter=0.09,
                            z_scale_range=(0.50, 1.35),
                        )
                    )
                    class_weights.append(synth_weight)
                    class_ood_clean.append(not use_occ)
                synth_count = len(class_coords) - pose_count

            # 3. Fill remaining quota with calibrated 3D kinematic poses for cross-person hand diversity
            rem = max(0, SAMPLES_PER_CLASS - len(class_coords))
            for i in range(rem):
                base_c = synthesize_pose_coords(
                    label, mirror_x=(i % 2) == 1, rng=rng, pose_jitter_deg=6.0
                )
                use_occ = rng.random() < 0.12
                class_coords.append(
                    augment_coords(
                        base_c,
                        rng=rng,
                        max_rot_x_deg=rx_lim * 0.85,
                        max_rot_y_deg=ry_lim,
                        max_rot_z_deg=rz_lim,
                        jitter_std=0.016,
                        scale_jitter=0.09,
                        occlusion_prob=1.0 if use_occ else 0.0,
                        articulation_prob=0.0,
                        finger_len_jitter=0.09,
                        z_scale_range=(0.50, 1.35),
                    )
                )
                class_weights.append(kinematic_weight)
                # Include un-occluded kinematic samples in OOD prototypes so cross-person hands pass smoothly!
                class_ood_clean.append(not use_occ)

            class_coords = class_coords[:SAMPLES_PER_CLASS]
            class_weights = class_weights[:SAMPLES_PER_CLASS]
            class_ood_clean = class_ood_clean[:SAMPLES_PER_CLASS]
            class_features = [extract_features_from_coords(c) for c in class_coords]

            clean_feats = [f for f, ok in zip(class_features, class_ood_clean) if ok]
            vsl_clean_cores.append(
                np.asarray(clean_feats if clean_feats else class_features, dtype=np.float32)
            )

            all_coords.extend(class_coords)
            all_x.extend(class_features)
            all_y.extend([class_idx] * len(class_features))
            all_weights.extend(class_weights)
            all_ood_clean.extend(class_ood_clean)
            _render_progress(
                class_idx + 1,
                total_classes,
                f"Chu {label:<2s} ({len(class_features)} mau: Pose {pose_count}, Synth {synth_count}, Kin {rem})",
            )

        # Build negative UNKNOWN class:
        #   - Real photos in assets/synthetic/UNKNOWN/
        #   - Programmatic 1-finger-wrong hard negatives directly from real pose_sample poses
        #   - Explicit near-miss & non-VSL kinematic specs (vsl_poses.py)
        #   - Random unstructured hand poses
        vsl_core_matrix = np.concatenate(vsl_clean_cores, axis=0)
        # Subsample clean VSL core bank (every 2nd sample) for fast & accurate collision checks
        vsl_ref = vsl_core_matrix[::2]
        unknown_idx = len(LABELS)
        unknown_paths = find_synthetic_images(UNKNOWN_LABEL)
        unknown_photo_coords = extract_poses_from_paths(landmarker, unknown_paths, pad=20)

        unknown_coords: list[np.ndarray] = []
        unknown_features: list[np.ndarray] = []
        for c in unknown_photo_coords:
            unknown_coords.append(c)
            unknown_features.append(extract_features_from_coords(c))

        hard_neg_target = int(UNKNOWN_SAMPLES * 0.45)
        hard_neg_count = 0
        hard_attempts = 0
        while hard_neg_count < hard_neg_target and hard_attempts < hard_neg_target * 12:
            hard_attempts += 1
            mode = float(rng.random())
            if mode < 0.50:
                # 50%: Open-thumb hard negatives (strongly prioritizes B, plus E/U/V/I/H/M/N/R)
                lbl = "B" if rng.random() < 0.35 else TUCKED_THUMB_LABELS[int(rng.integers(0, len(TUCKED_THUMB_LABELS)))]
                bases = pose_coords_by_label.get(lbl, [])
                if not bases:
                    continue
                src_idx = int(rng.integers(0, len(bases)))
                cand_c, perturbed_finger = perturb_open_thumb(bases[src_idx], rng)
                base_feat = pose_feats_by_label[lbl][src_idx]
            elif mode < 0.72:
                # 22%: Splayed-finger hard negatives (B, U, M, N, R)
                lbl = TIGHT_FINGER_LABELS[int(rng.integers(0, len(TIGHT_FINGER_LABELS)))]
                bases = pose_coords_by_label.get(lbl, [])
                if not bases:
                    continue
                src_idx = int(rng.integers(0, len(bases)))
                cand_c, perturbed_finger = perturb_splay_fingers(bases[src_idx], rng)
                base_feat = pose_feats_by_label[lbl][src_idx]
            else:
                # 28%: Flip 1 finger curl state on real poses (A, B, D, E, I, L, U, V, Y)
                lbl = SINGLE_FINGER_FLIP_LABELS[int(rng.integers(0, len(SINGLE_FINGER_FLIP_LABELS)))]
                bases = pose_coords_by_label.get(lbl, [])
                if not bases:
                    continue
                src_idx = int(rng.integers(0, len(bases)))
                cand_c, perturbed_finger = perturb_flip_one_finger(bases[src_idx], rng)
                base_feat = pose_feats_by_label[lbl][src_idx]

            cand_c = augment_coords(
                cand_c,
                rng=rng,
                max_rot_x_deg=75.0,
                max_rot_y_deg=180.0,
                max_rot_z_deg=180.0,
                jitter_std=0.014,
                scale_jitter=0.06,
                occlusion_prob=0.10,
            )
            cand_f = extract_features_from_coords(cand_c)

            # Verify the perturbed finger actually moved significantly AND stays safely away from ALL 22 VSL letters
            f_idxs = FINGER_SHAPE_INDICES[perturbed_finger]
            finger_shift = float(np.linalg.norm(cand_f[f_idxs] - base_feat[f_idxs]))
            if finger_shift < 0.62:
                continue
            min_dist_all = float(np.min(np.linalg.norm(vsl_ref - cand_f[None, :], axis=1)))
            if min_dist_all >= 0.72:
                unknown_coords.append(cand_c)
                unknown_features.append(cand_f)
                hard_neg_count += 1

        spec_and_rand_attempts = 0
        while len(unknown_features) < UNKNOWN_SAMPLES and spec_and_rand_attempts < UNKNOWN_SAMPLES * 10:
            spec_and_rand_attempts += 1
            if unknown_photo_coords and rng.random() < 0.25:
                src = unknown_photo_coords[int(rng.integers(0, len(unknown_photo_coords)))]
                cand_c = augment_coords(
                    src,
                    rng=rng,
                    max_rot_x_deg=65.0,
                    max_rot_y_deg=180.0,
                    max_rot_z_deg=180.0,
                    occlusion_prob=0.12,
                )
                min_safe = 0.68
            else:
                cand_c = synthesize_unknown_pose_coords(rng=rng, mirror_x=(spec_and_rand_attempts % 2 == 1))
                # Rotate non-VSL shapes across wide 3D angles (keep upright-3 orientation distinct from M-down)
                cand_c = augment_coords(
                    cand_c,
                    rng=rng,
                    max_rot_x_deg=65.0,
                    max_rot_y_deg=180.0,
                    max_rot_z_deg=35.0 if rng.random() < 0.45 else 180.0,
                    jitter_std=0.014,
                    scale_jitter=0.06,
                    occlusion_prob=0.12,
                    z_scale_range=(0.55, 1.35),
                )
                min_safe = 0.86
            cand_f = extract_features_from_coords(cand_c)
            dists = np.linalg.norm(vsl_ref - cand_f[None, :], axis=1)
            if float(np.min(dists)) >= min_safe:
                unknown_coords.append(cand_c)
                unknown_features.append(cand_f)

        all_coords.extend(unknown_coords)
        all_x.extend(unknown_features)
        all_y.extend([unknown_idx] * len(unknown_features))
        all_weights.extend([unknown_weight] * len(unknown_features))
        all_ood_clean.extend([True] * len(unknown_features))
        _render_progress(
            total_classes,
            total_classes,
            f"UNKNOWN ({len(unknown_features)} mau) - Hoan tat!",
        )
        sys.stdout.write("\n")
        sys.stdout.flush()

    final_labels = [*LABELS, UNKNOWN_LABEL]
    X = np.asarray(all_x, dtype=np.float32)
    coords_arr = np.asarray(all_coords, dtype=np.float32)
    y = np.asarray(all_y, dtype=np.int64)
    sample_weights = np.asarray(all_weights, dtype=np.float32)
    ood_clean_mask = np.asarray(all_ood_clean, dtype=np.bool_)
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        DATASET_PATH,
        X=X,
        coords=coords_arr,
        y=y,
        sample_weights=sample_weights,
        ood_clean_mask=ood_clean_mask,
        labels=np.asarray(final_labels),
    )
    print(
        f"\nSaved open-set VSL dataset to {DATASET_PATH} | "
        f"X={X.shape}, coords={coords_arr.shape}, y={y.shape}, "
        f"ood_clean={int(ood_clean_mask.sum())}/{len(ood_clean_mask)}, "
        f"weights(min={sample_weights.min():.2f}, max={sample_weights.max():.2f}), "
        f"classes={len(final_labels)}"
    )


if __name__ == "__main__":
    main()
