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
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from features import UNKNOWN_LABEL, VSL_LABELS, augment_coords, extract_features_from_coords
from vsl_poses import synthesize_pose_coords, synthesize_unknown_pose_coords

LABELS = VSL_LABELS
SAMPLES_PER_CLASS = 200
UNKNOWN_SAMPLES = 400
RANDOM_SEED = 42

DEFAULT_POSE_WEIGHT = 1.5
DEFAULT_SYNTH_WEIGHT = 1.1
DEFAULT_KINEMATIC_WEIGHT = 0.6
DEFAULT_POSE_RATIO_WITH_SYNTH = 0.55
DEFAULT_POSE_RATIO_NO_SYNTH = 0.85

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


def extract_poses_from_paths(
    landmarker: vision.HandLandmarker, paths: list[Path], pad: int = 60
) -> list[np.ndarray]:
    """Run MediaPipe on orig + horizontally flipped variants of each image."""
    detected: list[np.ndarray] = []
    for img_path in paths:
        rgb = preprocess_for_mediapipe(img_path, pad=pad)
        for variant_rgb in (rgb, np.ascontiguousarray(cv2.flip(rgb, 1))):
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=variant_rgb)
            res = landmarker.detect(mp_img)
            if res.hand_landmarks:
                coords = np.array(
                    [[lm.x, lm.y, lm.z] for lm in res.hand_landmarks[0]],
                    dtype=np.float32,
                )
                detected.append(coords)
    return detected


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
        "--pose-ratio",
        type=float,
        default=DEFAULT_POSE_RATIO_WITH_SYNTH,
        help=f"Share of samples per class from pose_sample when synthetic photos exist (default: {DEFAULT_POSE_RATIO_WITH_SYNTH})",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pose_weight = float(args.pose_weight)
    synth_weight = float(args.synth_weight)
    kinematic_weight = float(args.kinematic_weight)
    pose_ratio_with_synth = float(np.clip(args.pose_ratio, 0.1, 0.95))

    print(
        f"Building VSL dataset | weights: pose={pose_weight:.2f}, "
        f"synthetic={synth_weight:.2f}, kinematic={kinematic_weight:.2f} | "
        f"pose_ratio(with synth)={pose_ratio_with_synth:.0%}"
    )

    rng = np.random.default_rng(RANDOM_SEED)
    all_x: list[np.ndarray] = []
    all_coords: list[np.ndarray] = []
    all_y: list[int] = []
    all_weights: list[float] = []

    with create_image_landmarker() as landmarker:
        # Build 22 real VSL letter classes first
        vsl_feature_bank: list[np.ndarray] = []
        for class_idx, label in enumerate(LABELS):
            pose_paths = find_pose_images(label)
            synth_paths = find_synthetic_images(label)

            pose_coords = extract_poses_from_paths(landmarker, pose_paths, pad=60)
            synth_coords = extract_poses_from_paths(landmarker, synth_paths, pad=20)

            class_coords: list[np.ndarray] = []
            class_weights: list[float] = []

            # 1. Primary quota from user's assets/pose_sample/<LABEL>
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
                while len(class_coords) < pose_quota:
                    src = pose_coords[int(rng.integers(0, len(pose_coords)))]
                    class_coords.append(
                        augment_coords(
                            src,
                            rng=rng,
                            max_rot_z_deg=15.0,
                            max_rot_xy_deg=18.0,
                            jitter_std=0.016,
                            scale_jitter=0.06,
                            occlusion_prob=0.45,
                        )
                    )
                    class_weights.append(pose_weight)
                pose_count = len(class_coords)

            # 2. Secondary quota from assets/synthetic/<LABEL>
            synth_count = 0
            if synth_coords:
                target_after_synth = int(
                    SAMPLES_PER_CLASS * (0.90 if pose_coords else 0.75)
                )
                for c in synth_coords:
                    if len(class_coords) < target_after_synth:
                        class_coords.append(c.copy())
                        class_weights.append(synth_weight)
                while len(class_coords) < target_after_synth:
                    src = synth_coords[int(rng.integers(0, len(synth_coords)))]
                    class_coords.append(
                        augment_coords(
                            src,
                            rng=rng,
                            max_rot_z_deg=15.0,
                            max_rot_xy_deg=16.0,
                            jitter_std=0.016,
                            scale_jitter=0.06,
                            occlusion_prob=0.45,
                        )
                    )
                    class_weights.append(synth_weight)
                synth_count = len(class_coords) - pose_count

            # 3. Fill remaining quota with calibrated 3D kinematic poses for extra yaw diversity
            rem = max(0, SAMPLES_PER_CLASS - len(class_coords))
            for i in range(rem):
                base_c = synthesize_pose_coords(
                    label, mirror_x=(i % 2) == 1, rng=rng, pose_jitter_deg=4.5
                )
                class_coords.append(
                    augment_coords(
                        base_c,
                        rng=rng,
                        max_rot_z_deg=15.0,
                        max_rot_xy_deg=15.0,
                        jitter_std=0.016,
                        scale_jitter=0.06,
                        occlusion_prob=0.45,
                    )
                )
                class_weights.append(kinematic_weight)

            class_coords = class_coords[:SAMPLES_PER_CLASS]
            class_weights = class_weights[:SAMPLES_PER_CLASS]
            class_features = [extract_features_from_coords(c) for c in class_coords]
            vsl_feature_bank.append(np.asarray(class_features, dtype=np.float32))
            all_coords.extend(class_coords)
            all_x.extend(class_features)
            all_y.extend([class_idx] * len(class_features))
            all_weights.extend(class_weights)
            print(
                f"  [{label:>2s}] {len(class_features)} samples <- "
                f"Pose({len(pose_coords)} img -> {pose_count}x, w={pose_weight:.1f}) + "
                f"Synth({len(synth_coords)} img -> {synth_count}x, w={synth_weight:.1f}) + "
                f"Kinematic({rem}x, w={kinematic_weight:.1f})"
            )

        # Build negative UNKNOWN class (non-VSL gestures) with safety distance from all 22 VSL classes
        vsl_matrix = np.concatenate(vsl_feature_bank, axis=0)
        # Subsample VSL bank for fast nearest-neighbor collision check
        vsl_ref = vsl_matrix[::4]
        unknown_idx = len(LABELS)
        unknown_paths = find_synthetic_images(UNKNOWN_LABEL)
        unknown_photo_coords = extract_poses_from_paths(landmarker, unknown_paths, pad=20)

        unknown_coords: list[np.ndarray] = []
        unknown_features: list[np.ndarray] = []
        for c in unknown_photo_coords:
            unknown_coords.append(c)
            unknown_features.append(extract_features_from_coords(c))

        attempts = 0
        min_safe_dist = 1.15
        while len(unknown_features) < UNKNOWN_SAMPLES and attempts < UNKNOWN_SAMPLES * 8:
            attempts += 1
            if unknown_photo_coords and rng.random() < 0.35:
                src = unknown_photo_coords[int(rng.integers(0, len(unknown_photo_coords)))]
                cand_c = augment_coords(src, rng=rng, max_rot_z_deg=20.0, max_rot_xy_deg=20.0)
            else:
                cand_c = synthesize_unknown_pose_coords(rng=rng, mirror_x=(attempts % 2 == 1))
                cand_c = augment_coords(
                    cand_c,
                    rng=rng,
                    max_rot_z_deg=15.0,
                    max_rot_xy_deg=15.0,
                    jitter_std=0.018,
                    scale_jitter=0.06,
                    occlusion_prob=0.30,
                )
            cand_f = extract_features_from_coords(cand_c)
            # Ensure UNKNOWN sample does not collide with any of the 22 real VSL letters
            dists = np.linalg.norm(vsl_ref - cand_f[None, :], axis=1)
            if float(np.min(dists)) >= min_safe_dist:
                unknown_coords.append(cand_c)
                unknown_features.append(cand_f)

        all_coords.extend(unknown_coords)
        all_x.extend(unknown_features)
        all_y.extend([unknown_idx] * len(unknown_features))
        all_weights.extend([1.0] * len(unknown_features))
        print(
            f"  [UNKNOWN] {len(unknown_features)} negative samples "
            f"(filtered from {attempts} candidates, min_dist>={min_safe_dist}, w=1.0)"
        )

    final_labels = [*LABELS, UNKNOWN_LABEL]
    X = np.asarray(all_x, dtype=np.float32)
    coords_arr = np.asarray(all_coords, dtype=np.float32)
    y = np.asarray(all_y, dtype=np.int64)
    sample_weights = np.asarray(all_weights, dtype=np.float32)
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        DATASET_PATH,
        X=X,
        coords=coords_arr,
        y=y,
        sample_weights=sample_weights,
        labels=np.asarray(final_labels),
    )
    print(
        f"\nSaved open-set VSL dataset to {DATASET_PATH} | "
        f"X={X.shape}, coords={coords_arr.shape}, y={y.shape}, "
        f"weights(min={sample_weights.min():.2f}, max={sample_weights.max():.2f}), "
        f"classes={len(final_labels)}"
    )


if __name__ == "__main__":
    main()
