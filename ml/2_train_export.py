"""Step 3: Train HandPoseMLP with 360-degree Palm-Canonical 3D Augmentation and export to ONNX.

Automatically adapts to any number of collected VSL classes (up to all 22 letters + UNKNOWN).
OOD prototypes (global + per-finger) are fitted strictly on the 107-dim SO(3)-invariant shape
subspace so valid hands pass OOD reliably at ANY 360-degree viewing angle while wrong finger
shapes are caught immediately.
"""

from __future__ import annotations

import inspect
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, TensorDataset

from features import (
    DIRECTIONAL_LABELS,
    FEATURE_DIM,
    FINGER_SHAPE_INDICES,
    SHAPE_DIM,
    UNKNOWN_LABEL,
    augment_coords,
    augment_feature_vector,
    extract_features_from_coords,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
DATA_DIR = ROOT_DIR / "data"
DATASET_PATH = DATA_DIR / "hand_dataset.npz"
ONNX_PATH = MODELS_DIR / "sign_classifier.onnx"
LABELS_PATH = MODELS_DIR / "labels.json"
OOD_PROTOTYPES_PATH = MODELS_DIR / "ood_prototypes.npz"
OOD_CLUSTERS_PER_CLASS = 8
OOD_PERCENTILE = 99.0
OOD_FINGER_PERCENTILE = 99.0
OOD_GLOBAL_MIN_RADIUS = 0.85
OOD_FINGER_MIN_RADIUS = 0.38

EPOCHS = 150
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 2e-4
LABEL_SMOOTHING = 0.025
RANDOM_STATE = 42

# On-the-fly 3D keypoint augmentation parameters (applied to training split only)
AUGMENT_PROB = 0.65
AUG_JITTER_STD = 0.015
AUG_SCALE_JITTER = 0.08
AUG_OCCLUSION_PROB = 0.16

# Per-class loss weights and default output logit bias adjustments (baked into ONNX)
CLASS_LOSS_WEIGHTS: dict[str, float] = {"C": 1.25, "O": 1.25, "S": 1.25, "V": 1.25, "X": 1.35, UNKNOWN_LABEL: 1.05}
DEFAULT_LOGIT_BIAS: dict[str, float] = {"X": 0.60, "V": 0.25, "C": 0.25}


class AugmentedHandDataset(Dataset):
    """Training dataset with on-the-fly 3D rotation (360-deg aware), articulation jitter & weights."""

    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        label_names: list[str],
        coords: np.ndarray | None = None,
        sample_weights: np.ndarray | None = None,
        augment_prob: float = AUGMENT_PROB,
        seed: int = RANDOM_STATE,
    ) -> None:
        self.features = np.asarray(features, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.label_names = label_names
        self.coords = None if coords is None else np.asarray(coords, dtype=np.float32)
        if sample_weights is None:
            self.sample_weights = np.ones(len(self.labels), dtype=np.float32)
        else:
            self.sample_weights = np.asarray(sample_weights, dtype=np.float32)
        self.augment_prob = augment_prob
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cls_id = int(self.labels[idx])
        feat = self.features[idx]
        if self.augment_prob > 0.0 and self.rng.random() < self.augment_prob:
            if self.coords is not None:
                lbl = self.label_names[cls_id]
                is_dir = lbl in DIRECTIONAL_LABELS
                is_unk = lbl == UNKNOWN_LABEL
                # Exact 50% random 3D horizontal mirror guarantees 100% Left/Right-hand symmetry
                base_c = self.coords[idx].copy()
                if self.rng.random() < 0.5:
                    base_c[:, 0] = -base_c[:, 0]
                # Gentle incremental 3D rotation around already-diverse stored coords
                aug_c = augment_coords(
                    base_c,
                    rng=self.rng,
                    max_rot_x_deg=18.0 if is_dir else 45.0,
                    max_rot_y_deg=180.0,
                    max_rot_z_deg=12.0 if is_dir else 180.0,
                    jitter_std=AUG_JITTER_STD,
                    scale_jitter=AUG_SCALE_JITTER,
                    occlusion_prob=0.10 if is_unk else AUG_OCCLUSION_PROB,
                    articulation_prob=0.0,
                    finger_len_jitter=0.0 if is_unk else 0.07,
                    z_scale_range=(0.55, 1.35),
                )
                feat = extract_features_from_coords(aug_c)
            else:
                feat = augment_feature_vector(feat, rng=self.rng)
        return (
            torch.from_numpy(feat.copy()),
            torch.tensor(cls_id, dtype=torch.long),
            torch.tensor(self.sample_weights[idx], dtype=torch.float32),
        )


class HandPoseMLP(nn.Module):
    """MLP classifier for 112-dimensional 360-degree Palm-Canonical hand landmark features."""

    def __init__(self, input_dim: int = FEATURE_DIM, num_classes: int = 23) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 160),
            nn.BatchNorm1d(160),
            nn.ReLU(),
            nn.Dropout(0.18),
            nn.Linear(160, 80),
            nn.BatchNorm1d(80),
            nn.ReLU(),
            nn.Linear(80, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def export_to_onnx(model: nn.Module, output_path: Path, input_dim: int = FEATURE_DIM) -> None:
    """Export trained PyTorch model to ONNX (opset 17, dynamic batch size)."""
    model.eval()
    dummy_input = torch.randn(1, input_dim, dtype=torch.float32)

    export_kwargs: dict = {
        "export_params": True,
        "opset_version": 17,
        "do_constant_folding": True,
        "input_names": ["input"],
        "output_names": ["logits"],
        "dynamic_axes": {
            "input": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
    }

    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(model, dummy_input, str(output_path), **export_kwargs)

    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)


def save_ood_prototypes(
    X: np.ndarray,
    y: np.ndarray,
    labels: list[str],
    output_path: Path,
    ood_clean_mask: np.ndarray | None = None,
    k_clusters: int = OOD_CLUSTERS_PER_CLASS,
    percentile: float = OOD_PERCENTILE,
    finger_percentile: float = OOD_FINGER_PERCENTILE,
) -> None:
    """Fit 360-degree SO(3)-invariant shape OOD prototypes & per-finger radii on X[:, :SHAPE_DIM]."""
    X_shape = X[:, :SHAPE_DIM]
    num_classes = len(labels)
    num_fingers = len(FINGER_SHAPE_INDICES)
    prototypes = np.zeros((num_classes, k_clusters, SHAPE_DIM), dtype=np.float32)
    radii = np.zeros((num_classes,), dtype=np.float32)
    finger_radii = np.zeros((num_classes, num_fingers), dtype=np.float32)

    for cls_idx in range(num_classes):
        cls_mask = y == cls_idx
        if ood_clean_mask is not None:
            clean_cls_x = X_shape[cls_mask & ood_clean_mask]
            cls_x = clean_cls_x if len(clean_cls_x) >= 20 else X_shape[cls_mask]
        else:
            cls_x = X_shape[cls_mask]

        n_k = min(k_clusters, len(cls_x))
        km = KMeans(n_clusters=n_k, random_state=RANDOM_STATE, n_init=10)
        km.fit(cls_x)
        centers = km.cluster_centers_.astype(np.float32)
        if n_k < k_clusters:
            pad = np.repeat(centers[:1], k_clusters - n_k, axis=0)
            centers = np.vstack([centers, pad])
        prototypes[cls_idx] = centers

        # Nearest-prototype Euclidean distance in pure 107-dim 360-degree-invariant shape space
        all_dists = np.linalg.norm(cls_x[:, None, :] - centers[None, :, :], axis=2)
        nearest_idx = np.argmin(all_dists, axis=1)
        min_dists = all_dists[np.arange(len(cls_x)), nearest_idx]
        radii[cls_idx] = max(float(np.percentile(min_dists, percentile)), OOD_GLOBAL_MIN_RADIUS)

        # Per-finger 360-degree-invariant Palm-Canonical distance to each sample's nearest prototype
        assigned_centers = centers[nearest_idx]
        for f_idx, feat_idxs in enumerate(FINGER_SHAPE_INDICES):
            f_dists = np.linalg.norm(cls_x[:, feat_idxs] - assigned_centers[:, feat_idxs], axis=1)
            finger_radii[cls_idx, f_idx] = max(
                float(np.percentile(f_dists, finger_percentile)),
                OOD_FINGER_MIN_RADIUS,
            )

    np.savez(
        output_path,
        prototypes=prototypes,
        radii=radii,
        finger_radii=finger_radii,
        shape_dim=np.int64(SHAPE_DIM),
        labels=np.asarray(labels),
    )

    json_path = output_path.with_suffix(".json")
    payload = {
        "shape_dim": SHAPE_DIM,
        "labels": [str(lbl) for lbl in labels],
        "radii": [round(float(r), 6) for r in radii.tolist()],
        "finger_radii": [
            [round(float(r), 6) for r in cls_fr] for cls_fr in finger_radii.tolist()
        ],
        "prototypes": [
            [[round(float(v), 6) for v in proto] for proto in cls]
            for cls in prototypes.tolist()
        ],
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))


def main() -> None:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATASET_PATH}. "
            "Run 1_collect.py (or 0_build_synthetic_dataset.py) first."
        )

    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    data = np.load(DATASET_PATH, allow_pickle=False)
    X_raw = data["X"].astype(np.float32)
    y_raw = data["y"].astype(np.int64)
    coords_raw = data["coords"].astype(np.float32) if "coords" in data.files else None
    w_raw = (
        data["sample_weights"].astype(np.float32)
        if "sample_weights" in data.files
        else np.ones(len(y_raw), dtype=np.float32)
    )
    ood_clean_mask = (
        data["ood_clean_mask"].astype(np.bool_)
        if "ood_clean_mask" in data.files
        else None
    )
    raw_labels = [str(lbl) for lbl in data["labels"].tolist()]

    if X_raw.ndim != 2 or X_raw.shape[1] != FEATURE_DIM:
        raise ValueError(f"Expected X shape (N, {FEATURE_DIM}), got {X_raw.shape}")

    # Compact to only classes actually present in y_raw (supports incremental collection)
    present_ids = sorted(set(int(v) for v in y_raw.tolist()))
    if len(present_ids) < 2:
        raise ValueError(
            f"Need at least 2 classes with samples to train, found {len(present_ids)}."
        )

    id_remap = {old_id: new_id for new_id, old_id in enumerate(present_ids)}
    labels = [raw_labels[old_id] for old_id in present_ids]
    X = X_raw
    y = np.array([id_remap[int(v)] for v in y_raw], dtype=np.int64)
    num_classes = len(labels)

    indices = np.arange(len(y))
    train_idx, val_idx = train_test_split(
        indices,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]
    w_train = w_raw[train_idx]
    coords_train = coords_raw[train_idx] if coords_raw is not None else None

    train_dataset = AugmentedHandDataset(
        X_train,
        y_train,
        label_names=labels,
        coords=coords_train,
        sample_weights=w_train,
        augment_prob=AUGMENT_PROB,
        seed=RANDOM_STATE,
    )
    val_dataset = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))

    drop_last = len(train_dataset) > BATCH_SIZE and (len(train_dataset) % BATCH_SIZE == 1)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=drop_last,
    )
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HandPoseMLP(input_dim=FEATURE_DIM, num_classes=num_classes).to(device)
    loss_weights = torch.tensor(
        [CLASS_LOSS_WEIGHTS.get(lbl, 1.0) for lbl in labels],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.CrossEntropyLoss(
        weight=loss_weights,
        reduction="none",
        label_smoothing=LABEL_SMOOTHING,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    unknown_cls_id = labels.index(UNKNOWN_LABEL) if UNKNOWN_LABEL in labels else -1

    print(
        f"Training HandPoseMLP ({FEATURE_DIM}D Palm-Canonical) on {device} | "
        f"train={len(X_train)} (3D aug p={AUGMENT_PROB}, occ={AUG_OCCLUSION_PROB}, "
        f"label_smooth={LABEL_SMOOTHING}, weights=[{w_train.min():.2f}..{w_train.max():.2f}]), "
        f"val={len(X_val)}, num_classes={num_classes}"
    )

    train_start = time.monotonic()
    last_val_acc = 0.0
    last_unk_str = ""
    bar_width = 24

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for batch_x, batch_y, batch_w in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            batch_w = batch_w.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            per_sample_loss = criterion(logits, batch_y)
            loss = (per_sample_loss * batch_w).sum() / batch_w.sum().clamp_min(1e-6)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * batch_x.size(0)

        avg_loss = running_loss / max(len(train_dataset), 1)

        if epoch == 1 or epoch % 10 == 0 or epoch == EPOCHS:
            model.eval()
            correct = 0
            total = 0
            unk_correct = 0
            unk_total = 0
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                    preds = model(batch_x).argmax(dim=1)
                    correct += int((preds == batch_y).sum().item())
                    total += batch_y.size(0)
                    if unknown_cls_id >= 0:
                        unk_mask = batch_y == unknown_cls_id
                        unk_total += int(unk_mask.sum().item())
                        unk_correct += int(((preds == batch_y) & unk_mask).sum().item())
            last_val_acc = correct / max(total, 1)
            last_unk_str = (
                f" | UNK: {unk_correct / max(unk_total, 1) * 100:.1f}%"
                if unk_total > 0
                else ""
            )

        ratio = epoch / max(EPOCHS, 1)
        filled = int(round(bar_width * ratio))
        bar = "#" * filled + "-" * (bar_width - filled)
        elapsed = time.monotonic() - train_start
        eta = (elapsed / epoch) * (EPOCHS - epoch)
        line = (
            f"\r  [Train]   [{bar}] {ratio * 100:5.1f}% ({epoch:3d}/{EPOCHS}) "
            f"| Loss: {avg_loss:.4f} | Val: {last_val_acc * 100:5.2f}%{last_unk_str} | ETA: {eta:4.1f}s"
        )
        sys.stdout.write(line.ljust(104))
        sys.stdout.flush()

    sys.stdout.write("\n")
    sys.stdout.flush()

    model_cpu = model.to("cpu")

    # Apply calibrated default output logit bias directly into final Linear layer before ONNX export
    final_linear = model_cpu.net[-1]
    assert isinstance(final_linear, nn.Linear) and final_linear.bias is not None
    with torch.no_grad():
        for idx, lbl in enumerate(labels):
            bias_shift = DEFAULT_LOGIT_BIAS.get(lbl, 0.0)
            if bias_shift != 0.0:
                final_linear.bias[idx] += bias_shift
                print(f"Applied default logit bias {bias_shift:+.2f} to class '{lbl}'")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    export_to_onnx(model_cpu, ONNX_PATH, input_dim=FEATURE_DIM)
    save_ood_prototypes(X, y, labels, OOD_PROTOTYPES_PATH, ood_clean_mask=ood_clean_mask)

    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump(labels, f, ensure_ascii=False, indent=2)

    print(f"Exported ONNX model to: {ONNX_PATH}")
    print(f"Saved OOD prototypes (shape_dim={SHAPE_DIM}, k={OOD_CLUSTERS_PER_CLASS}) to: {OOD_PROTOTYPES_PATH}")
    print(f"Saved {len(labels)} labels to: {LABELS_PATH}")


if __name__ == "__main__":
    main()
