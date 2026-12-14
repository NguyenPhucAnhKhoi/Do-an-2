"""Step 2: Collect hand landmark dataset for all 23 unaccented VSL alphabet letters via webcam.

Letters (23):
  A, B, C, D, DD (Đ), E, G, H, I, K, L, M, N, O, P, Q, R, S, T, U, V, X, Y

Features:
  - Displays the official VSL hand pose reference image on the top-right corner
  - Auto-loads existing hand_dataset.npz so you can resume across multiple sessions

Controls:
  SPACE : Start / pause recording samples for the current letter
  N     : Next letter
  P     : Previous letter
  R     : Reset (clear) samples for the current letter only
  Q     : Save dataset to hand_dataset.npz and quit
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from features import VSL_LABELS, apply_aspect_ratio, extract_features_from_coords

LABELS = VSL_LABELS
SAMPLES_PER_CLASS = 200

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
DATA_DIR = ROOT_DIR / "data"
MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
ASSETS_DIR = ROOT_DIR / "assets"
POSE_DIR = ASSETS_DIR / "pose_sample"
VSL_REF_DIR = ASSETS_DIR / "vsl_ref"
DATASET_PATH = DATA_DIR / "hand_dataset.npz"

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def load_reference_images(target_width: int = 160) -> dict[str, np.ndarray]:
    """Load VSL reference images (prefers high-res assets/Pose/<LABEL>.png)."""
    refs: dict[str, np.ndarray] = {}
    for label in LABELS:
        candidates = [
            POSE_DIR / f"{label}.png",
            POSE_DIR / f"{label}.jpg",
            VSL_REF_DIR / f"pose_{label}.png",
            ASSETS_DIR / f"pose_{label}.png",
        ]
        img_path = next((p for p in candidates if p.exists()), None)
        if img_path is None:
            continue
        raw = np.fromfile(str(img_path), dtype=np.uint8)
        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        scale = target_width / max(w, 1)
        resized = cv2.resize(
            bgr, (target_width, int(h * scale)), interpolation=cv2.INTER_AREA
        )
        refs[label] = resized
    return refs


def draw_reference_panel(
    frame: np.ndarray,
    label: str,
    ref_images: dict[str, np.ndarray],
) -> None:
    """Overlay reference VSL hand pose image on the top-right corner."""
    fh, fw = frame.shape[:2]
    panel_w = 190
    margin = 12
    x1 = fw - panel_w - margin
    y1 = margin
    if x1 < 0:
        return

    ref_img = ref_images.get(label)
    img_h = ref_img.shape[0] if ref_img is not None else 0
    panel_h = 34 + img_h + 14
    y2 = min(fh - margin, y1 + panel_h)

    cv2.rectangle(frame, (x1, y1), (x1 + panel_w, y2), (25, 25, 25), -1)
    cv2.rectangle(frame, (x1, y1), (x1 + panel_w, y2), (90, 180, 220), 1)
    cv2.putText(
        frame,
        f"VSL Pose: {label}",
        (x1 + 10, y1 + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (120, 220, 255),
        2,
    )

    cursor_y = y1 + 32
    if ref_img is not None:
        rh, rw = ref_img.shape[:2]
        rx = x1 + (panel_w - rw) // 2
        if cursor_y + rh < fh - margin:
            frame[cursor_y : cursor_y + rh, rx : rx + rw] = ref_img


def draw_hand_landmarks(frame: np.ndarray, landmarks) -> None:
    """Draw 21 hand landmarks and skeleton connections onto a BGR frame."""
    h, w = frame.shape[:2]
    points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(frame, points[start_idx], points[end_idx], (0, 220, 120), 2)

    for idx, (px, py) in enumerate(points):
        color = (0, 0, 255) if idx == 0 else (255, 180, 0)
        cv2.circle(frame, (px, py), 4, color, -1)


def create_landmarker() -> vision.HandLandmarker:
    """Initialize MediaPipe HandLandmarker in VIDEO mode."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Missing MediaPipe model: {MODEL_PATH}. "
            "Please download hand_landmarker.task first."
        )

    base_options = mp_python.BaseOptions(model_asset_buffer=MODEL_PATH.read_bytes())
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.60,
        min_hand_presence_confidence=0.60,
        min_tracking_confidence=0.60,
    )
    return vision.HandLandmarker.create_from_options(options)


def load_existing_dataset() -> dict[str, list[np.ndarray]]:
    """Load previously saved samples from hand_dataset.npz for seamless resuming."""
    per_class: dict[str, list[np.ndarray]] = {label: [] for label in LABELS}
    if not DATASET_PATH.exists():
        return per_class

    try:
        data = np.load(DATASET_PATH, allow_pickle=False)
        X = data["X"].astype(np.float32)
        y = data["y"].astype(np.int64)
        saved_labels = [str(lbl) for lbl in data["labels"].tolist()]
        for feat, cls_idx in zip(X, y):
            lbl = saved_labels[int(cls_idx)]
            if lbl in per_class:
                per_class[lbl].append(feat)
        loaded_total = sum(len(v) for v in per_class.values())
        if loaded_total > 0:
            done = sum(1 for v in per_class.values() if len(v) >= SAMPLES_PER_CLASS)
            print(
                f"Loaded existing dataset ({loaded_total} samples, "
                f"{done}/{len(LABELS)} letters complete)."
            )
    except Exception as exc:
        print(f"Could not load existing dataset ({exc}); starting fresh.")
    return per_class


def main() -> None:
    ref_images = load_reference_images(target_width=155)
    per_class = load_existing_dataset()

    # Jump to the first incomplete letter automatically
    current_idx = next(
        (i for i, lbl in enumerate(LABELS) if len(per_class[lbl]) < SAMPLES_PER_CLASS),
        0,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam (cv2.VideoCapture(0)).")

    recording = False
    last_timestamp_ms = -1

    print("=== VSL 23-Letter Data Collection ===")
    print("SPACE: Record/Pause | N: Next | P: Prev | R: Reset current | Q: Save & Quit")

    try:
        with create_landmarker() as landmarker:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Failed to grab frame from webcam.")
                    break

                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                timestamp_ms = int(time.monotonic() * 1000)
                if timestamp_ms <= last_timestamp_ms:
                    timestamp_ms = last_timestamp_ms + 1
                last_timestamp_ms = timestamp_ms

                result = landmarker.detect_for_video(mp_image, timestamp_ms)
                current_label = LABELS[current_idx]

                if result.hand_landmarks:
                    hand_landmarks = result.hand_landmarks[0]
                    draw_hand_landmarks(frame, hand_landmarks)

                    if recording and len(per_class[current_label]) < SAMPLES_PER_CLASS:
                        fh, fw = frame.shape[:2]
                        raw_c = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks], dtype=np.float32)
                        feat = extract_features_from_coords(apply_aspect_ratio(raw_c, fh, fw))
                        per_class[current_label].append(feat)

                        if len(per_class[current_label]) >= SAMPLES_PER_CLASS:
                            recording = False
                            print(
                                f"Completed {SAMPLES_PER_CLASS} samples for '{current_label}'. "
                                "Press N for next letter or Q to save & quit."
                            )

                # Draw top-left HUD overlay
                status_text = "RECORDING" if recording else "PAUSED"
                status_color = (0, 0, 255) if recording else (0, 200, 255)
                cur_count = len(per_class[current_label])
                completed_letters = sum(
                    1 for lbl in LABELS if len(per_class[lbl]) >= SAMPLES_PER_CLASS
                )

                cv2.rectangle(frame, (10, 10), (420, 128), (25, 25, 25), -1)
                cv2.putText(
                    frame,
                    f"Letter {current_idx + 1}/{len(LABELS)}: {current_label}  [{status_text}]",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    status_color,
                    2,
                )
                cv2.putText(
                    frame,
                    f"Samples: {cur_count}/{SAMPLES_PER_CLASS}  |  Done: {completed_letters}/{len(LABELS)} letters",
                    (20, 72),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (255, 255, 255),
                    2,
                )

                # Progress bar for current letter
                bar_x, bar_y, bar_w, bar_h = 20, 84, 380, 10
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (70, 70, 70), -1)
                fill_w = int(bar_w * min(cur_count / SAMPLES_PER_CLASS, 1.0))
                if fill_w > 0:
                    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), (0, 220, 100), -1)

                cv2.putText(
                    frame,
                    "SPACE: Rec | N: Next | P: Prev | R: Reset | Q: Save",
                    (20, 116),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.43,
                    (195, 195, 195),
                    1,
                )

                draw_reference_panel(frame, current_label, ref_images)

                cv2.imshow("VSL Alphabet (23 Letters) - Data Collection", frame)
                key = cv2.waitKey(1) & 0xFF

                if key == ord(" "):
                    if len(per_class[current_label]) >= SAMPLES_PER_CLASS:
                        print(
                            f"Letter '{current_label}' already has {SAMPLES_PER_CLASS} samples. "
                            "Press R to re-record or N for next letter."
                        )
                    else:
                        recording = not recording
                        print(
                            f"{'Started' if recording else 'Paused'} recording for '{current_label}'."
                        )
                elif key in (ord("n"), ord("N")):
                    recording = False
                    current_idx = (current_idx + 1) % len(LABELS)
                    print(f"Switched to '{LABELS[current_idx]}'.")
                elif key in (ord("p"), ord("P")):
                    recording = False
                    current_idx = (current_idx - 1) % len(LABELS)
                    print(f"Switched to '{LABELS[current_idx]}'.")
                elif key in (ord("r"), ord("R")):
                    recording = False
                    per_class[current_label].clear()
                    print(f"Cleared samples for '{current_label}'.")
                elif key in (ord("q"), ord("Q")):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    # Pack all non-empty classes cleanly
    active_labels: list[str] = []
    all_x: list[np.ndarray] = []
    all_y: list[int] = []
    for lbl in LABELS:
        feats = per_class[lbl]
        if feats:
            cls_idx = len(active_labels)
            active_labels.append(lbl)
            all_x.extend(feats)
            all_y.extend([cls_idx] * len(feats))

    if all_x:
        X = np.asarray(all_x, dtype=np.float32)
        y = np.asarray(all_y, dtype=np.int64)
        DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.savez(DATASET_PATH, X=X, y=y, labels=np.asarray(active_labels))
        print(
            f"\nSaved {len(X)} samples across {len(active_labels)}/{len(LABELS)} "
            f"letters to {DATASET_PATH}"
        )
        for lbl in active_labels:
            print(f"  {lbl}: {len(per_class[lbl])} samples")
    else:
        print("No samples collected. Dataset file was not written.")


if __name__ == "__main__":
    main()
