"""Step 4: Optimized real-time sign language recognition (MediaPipe + ONNX Runtime).

Key catching & stability optimizations:
  - Low-latency camera capture (CAP_DSHOW on Windows, buffer size = 1)
  - Tuned MediaPipe detection/presence/tracking confidence thresholds (0.6)
  - Velocity-adaptive EMA landmark smoother (reduces jitter without lag)
  - Motion stability gate (ignores blurry transition frames between signs)
  - Sliding window (7 frames, >= 4 votes) + soft probability averaging
  - Dynamic hand bounding box, confidence bar, top-2 candidates, and live FPS

Press Q to quit.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from features import (
    FINGER_SHAPE_INDICES,
    SHAPE_DIM,
    UNKNOWN_LABEL,
    apply_aspect_ratio,
    extract_features_from_coords,
)

CONFIDENCE_THRESHOLD = 0.72
# Slightly gentler thresholds for self-occluded / spread poses (e.g., hooked 'X', spread 'V')
CLASS_CONFIDENCE_THRESHOLDS: dict[str, float] = {"X": 0.62, "V": 0.66}
# Optional runtime logit bias fine-tuning (default bias for 'X'/'V' is already baked into ONNX)
RUNTIME_LOGIT_BIAS: dict[str, float] = {"X": 0.0}

# Balanced 360-degree open-set rejection gates (high real-user sensitivity + wrong-finger rejection)
MIN_PROB_MARGIN = 0.16        # Top-1 probability must beat Top-2 by at least 16%
MAX_UNKNOWN_PROB = 0.32       # Reject if UNKNOWN class itself has >= 32% probability
OOD_MAX_RATIO = 1.65          # Global 360-deg-invariant shape OOD safety gate
OOD_FINGER_MAX_RATIO = 2.25   # Per-finger gross-outlier safety gate

WINDOW_SIZE = 5
MIN_VOTES = 3

# Frame catching & landmark smoothing parameters
MIN_DETECTION_CONF = 0.60
MIN_PRESENCE_CONF = 0.60
MIN_TRACKING_CONF = 0.60
MOTION_VELOCITY_GATE = 0.060  # Skip unstable transition frames above this speed
MIN_HAND_BBOX_RATIO = 0.08    # Ignore tiny/far background false detections

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
ONNX_PATH = MODELS_DIR / "sign_classifier.onnx"
LABELS_PATH = MODELS_DIR / "labels.json"
OOD_PROTOTYPES_PATH = MODELS_DIR / "ood_prototypes.npz"

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


class LandmarkSmoother:
    """Velocity-adaptive EMA smoother for 21 3D hand landmarks (One-Euro style)."""

    def __init__(self, min_alpha: float = 0.35, max_alpha: float = 0.88, vel_scale: float = 12.0) -> None:
        self.min_alpha = min_alpha
        self.max_alpha = max_alpha
        self.vel_scale = vel_scale
        self.prev: np.ndarray | None = None

    def reset(self) -> None:
        self.prev = None

    def update(self, coords: np.ndarray) -> tuple[np.ndarray, float]:
        """Return (smoothed_coords, mean_xy_velocity)."""
        if self.prev is None:
            self.prev = coords.copy()
            return coords.copy(), 0.0

        velocity = float(np.mean(np.linalg.norm(coords[:, :2] - self.prev[:, :2], axis=1)))
        alpha = float(np.clip(self.min_alpha + velocity * self.vel_scale, self.min_alpha, self.max_alpha))
        smoothed = (alpha * coords + (1.0 - alpha) * self.prev).astype(np.float32)
        self.prev = smoothed
        return smoothed, velocity


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over 1D logits."""
    shifted = logits - np.max(logits)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals)


def open_camera(index: int = 0) -> cv2.VideoCapture:
    """Open webcam with low-latency backend and minimal frame buffering."""
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open webcam (index={index}).")
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    return cap


def draw_hand_and_box(
    frame: np.ndarray,
    coords: np.ndarray,
    box_color: tuple[int, int, int],
    box_caption: str = "",
) -> None:
    """Draw smoothed 21 hand landmarks and a padded bounding box onto the frame."""
    h, w = frame.shape[:2]
    xs = np.clip((coords[:, 0] * w).astype(int), 0, w - 1)
    ys = np.clip((coords[:, 1] * h).astype(int), 0, h - 1)
    points = list(zip(xs.tolist(), ys.tolist()))

    pad = 18
    x1 = max(0, int(xs.min()) - pad)
    y1 = max(0, int(ys.min()) - pad)
    x2 = min(w - 1, int(xs.max()) + pad)
    y2 = min(h - 1, int(ys.max()) + pad)
    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
    if box_caption:
        cv2.putText(
            frame,
            box_caption,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            box_color,
            2,
        )

    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(frame, points[start_idx], points[end_idx], (0, 220, 120), 2)

    for idx, (px, py) in enumerate(points):
        color = (0, 0, 255) if idx == 0 else (255, 180, 0)
        cv2.circle(frame, (px, py), 4, color, -1)


def create_landmarker() -> vision.HandLandmarker:
    """Initialize MediaPipe HandLandmarker in VIDEO mode with tuned catching thresholds."""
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
        min_hand_detection_confidence=MIN_DETECTION_CONF,
        min_hand_presence_confidence=MIN_PRESENCE_CONF,
        min_tracking_confidence=MIN_TRACKING_CONF,
    )
    return vision.HandLandmarker.create_from_options(options)


def load_classifier() -> tuple[ort.InferenceSession, str, list[str]]:
    """Load ONNX Runtime session (CPUExecutionProvider) and class labels."""
    if not ONNX_PATH.exists():
        raise FileNotFoundError(
            f"Missing ONNX model: {ONNX_PATH}. Run 2_train_export.py first."
        )
    if not LABELS_PATH.exists():
        raise FileNotFoundError(
            f"Missing labels file: {LABELS_PATH}. Run 2_train_export.py first."
        )

    session = ort.InferenceSession(
        ONNX_PATH.read_bytes(),
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name

    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        labels = [str(lbl) for lbl in json.load(f)]

    return session, input_name, labels


def load_ood_gate(
    labels: list[str],
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Load multi-prototype global + per-finger OOD centers and radii if available."""
    if not OOD_PROTOTYPES_PATH.exists():
        return None, None, None
    data = np.load(OOD_PROTOTYPES_PATH, allow_pickle=False)
    proto_labels = [str(lbl) for lbl in data["labels"].tolist()]
    if proto_labels != labels:
        return None, None, None
    finger_radii = (
        data["finger_radii"].astype(np.float32) if "finger_radii" in data.files else None
    )
    return data["prototypes"].astype(np.float32), data["radii"].astype(np.float32), finger_radii


def compute_ood_ratio(
    ood_prototypes: np.ndarray,
    ood_radii: np.ndarray,
    ood_finger_radii: np.ndarray | None,
    pred_idx: int,
    feat: np.ndarray,
) -> float:
    """Compute unified 360-deg-invariant global + per-finger shape OOD ratio."""
    cls_protos = ood_prototypes[pred_idx]
    shape_dim = min(SHAPE_DIM, cls_protos.shape[-1], len(feat))
    feat_shape = feat[:shape_dim]
    dists = np.linalg.norm(cls_protos[:, :shape_dim] - feat_shape[None, :], axis=1)
    best_k = int(np.argmin(dists))
    radius = max(float(ood_radii[pred_idx]), 1e-4)
    effective_ratio = float(dists[best_k]) / radius

    if ood_finger_radii is not None:
        best_proto = cls_protos[best_k]
        finger_scale = OOD_MAX_RATIO / OOD_FINGER_MAX_RATIO
        for f_idx, feat_idxs in enumerate(FINGER_SHAPE_INDICES):
            f_dist = float(np.linalg.norm(best_proto[feat_idxs] - feat_shape[feat_idxs]))
            f_rad = max(float(ood_finger_radii[pred_idx, f_idx]), 1e-4)
            scaled_ratio = (f_dist / f_rad) * finger_scale
            if scaled_ratio > effective_ratio:
                effective_ratio = scaled_ratio

    return effective_ratio


def main() -> None:
    session, input_name, labels = load_classifier()
    ood_prototypes, ood_radii, ood_finger_radii = load_ood_gate(labels)
    unknown_cls_idx = labels.index(UNKNOWN_LABEL) if UNKNOWN_LABEL in labels else -1
    cap = open_camera(0)

    smoother = LandmarkSmoother()
    pred_window: deque[str | None] = deque(maxlen=WINDOW_SIZE)
    prob_window: deque[np.ndarray] = deque(maxlen=WINDOW_SIZE)
    last_timestamp_ms = -1
    fps_ema = 30.0
    prev_time = time.monotonic()

    print("=== Real-Time Sign Language Recognition (Optimized Catching) ===")
    print("Press Q to quit.")

    try:
        with create_landmarker() as landmarker:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Failed to grab frame from webcam.")
                    break

                now = time.monotonic()
                dt = max(now - prev_time, 1e-4)
                prev_time = now
                fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / dt)

                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                timestamp_ms = int(now * 1000)
                if timestamp_ms <= last_timestamp_ms:
                    timestamp_ms = last_timestamp_ms + 1
                last_timestamp_ms = timestamp_ms

                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                stable_label = "..."
                display_conf = 0.0
                top2_text = ""

                if result.hand_landmarks:
                    raw_coords = np.array(
                        [[lm.x, lm.y, lm.z] for lm in result.hand_landmarks[0]],
                        dtype=np.float32,
                    )
                    # Reject tiny/distant background false hand detections
                    span = max(
                        float(raw_coords[:, 0].max() - raw_coords[:, 0].min()),
                        float(raw_coords[:, 1].max() - raw_coords[:, 1].min()),
                    )
                    if span < MIN_HAND_BBOX_RATIO:
                        smoother.reset()
                        pred_window.clear()
                        prob_window.clear()
                    else:
                        smooth_coords, velocity = smoother.update(raw_coords)
                        is_moving = velocity > MOTION_VELOCITY_GATE

                        if is_moving:
                            draw_hand_and_box(frame, smooth_coords, (0, 210, 255), "STABILIZING...")
                        else:
                            fh, fw = frame.shape[:2]
                            iso_coords = apply_aspect_ratio(smooth_coords, fh, fw)
                            feat = extract_features_from_coords(iso_coords)
                            input_tensor = feat[np.newaxis, :]

                            logits = session.run(None, {input_name: input_tensor})[0][0].copy()
                            for cls_idx, cls_name in enumerate(labels):
                                shift = RUNTIME_LOGIT_BIAS.get(cls_name, 0.0)
                                if shift != 0.0:
                                    logits[cls_idx] += shift
                            probs = softmax(logits)
                            prob_window.append(probs)

                            # Soft-averaged probabilities over recent stable frames
                            avg_probs = np.mean(np.stack(prob_window, axis=0), axis=0)
                            top2_idx = np.argsort(avg_probs)[::-1][:2]
                            pred_idx = int(top2_idx[0])
                            second_idx = int(top2_idx[1]) if len(top2_idx) > 1 else pred_idx
                            pred_label = labels[pred_idx]
                            conf = float(avg_probs[pred_idx])
                            unknown_prob = (
                                float(avg_probs[unknown_cls_idx]) if unknown_cls_idx >= 0 else 0.0
                            )
                            margin = conf - float(avg_probs[second_idx]) if second_idx != pred_idx else conf
                            display_conf = conf
                            top2_text = " | ".join(
                                f"{labels[int(i)]}: {avg_probs[int(i)] * 100:.0f}%"
                                for i in top2_idx
                            )

                            # OOD global + per-finger multi-prototype distance check
                            ood_ratio = 0.0
                            is_ood = False
                            if ood_prototypes is not None and ood_radii is not None and pred_label != UNKNOWN_LABEL:
                                ood_ratio = compute_ood_ratio(
                                    ood_prototypes, ood_radii, ood_finger_radii, pred_idx, feat
                                )
                                is_ood = ood_ratio > OOD_MAX_RATIO

                            threshold = CLASS_CONFIDENCE_THRESHOLDS.get(
                                pred_label, CONFIDENCE_THRESHOLD
                            )
                            rejected_reason = ""
                            if pred_label == UNKNOWN_LABEL or unknown_prob >= MAX_UNKNOWN_PROB:
                                pred_window.append(None)
                                rejected_reason = "UNKNOWN"
                            elif is_ood:
                                pred_window.append(None)
                                rejected_reason = f"OOD ({ood_ratio:.2f}x)"
                            elif conf < threshold or margin < MIN_PROB_MARGIN:
                                pred_window.append(None)
                                rejected_reason = "CATCHING..."
                            else:
                                pred_window.append(pred_label)

                            valid_preds = [p for p in pred_window if p is not None]
                            if valid_preds:
                                top_label, top_count = Counter(valid_preds).most_common(1)[0]
                                if top_count >= MIN_VOTES:
                                    stable_label = top_label

                            box_color = (0, 255, 100) if stable_label != "..." else (0, 200, 255)
                            box_caption = (
                                f"{stable_label} ({display_conf * 100:.0f}%)"
                                if stable_label != "..."
                                else (rejected_reason or "UNKNOWN")
                            )
                            draw_hand_and_box(frame, smooth_coords, box_color, box_caption)
                else:
                    smoother.reset()
                    pred_window.clear()
                    prob_window.clear()

                # Draw prediction HUD
                cv2.rectangle(frame, (10, 10), (390, 128), (25, 25, 25), -1)
                label_color = (0, 255, 100) if stable_label != "..." else (180, 180, 180)
                cv2.putText(
                    frame,
                    f"Sign: {stable_label}",
                    (22, 52),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.25,
                    label_color,
                    3,
                )
                cv2.putText(
                    frame,
                    f"FPS: {fps_ema:4.1f}",
                    (285, 36),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (170, 220, 255),
                    1,
                )

                # Confidence bar
                bar_x, bar_y, bar_w, bar_h = 22, 66, 345, 10
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (65, 65, 65), -1)
                fill_w = int(bar_w * min(max(display_conf, 0.0), 1.0))
                if fill_w > 0:
                    bar_col = (0, 230, 100) if stable_label != "..." else (0, 190, 255)
                    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), bar_col, -1)

                info_line = top2_text if top2_text else "Show hand to camera"
                cv2.putText(
                    frame,
                    f"{info_line}  |  Q: Quit",
                    (22, 108),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (220, 220, 220),
                    1,
                )

                cv2.imshow("Sign Language - Real-Time Inference", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q")):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
