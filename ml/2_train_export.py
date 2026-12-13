"""Step 3: Train HandPoseMLP with 3D Keypoint Augmentation and export to ONNX.

Automatically adapts to any number of collected VSL classes (up to all 23 letters).
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, TensorDataset

from features import FEATURE_DIM, augment_feature_vector

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
DATA_DIR = ROOT_DIR / "data"
DATASET_PATH = DATA_DIR / "hand_dataset.npz"
ONNX_PATH = MODELS_DIR / "sign_classifier.onnx"
LABELS_PATH = MODELS_DIR / "labels.json"
OOD_PROTOTYPES_PATH = MODELS_DIR / "ood_prototypes.npz"
OOD_CLUSTERS_PER_CLASS = 4
OOD_PERCENTILE = 98.0

EPOCHS = 150
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
RANDOM_STATE = 42

# On-the-fly 3D keypoint augmentation parameters (applied to training split only)
AUGMENT_PROB = 0.7
AUG_MAX_ROT_Z_DEG = 15.0
AUG_MAX_ROT_XY_DEG = 10.0
AUG_JITTER_STD = 0.015
AUG_SCALE_JITTER = 0.05

# Per-class loss weights and default output logit bias adjustments (baked into ONNX)
# Helps self-occluded poses like 'X' (hooked index finger) maintain high recall.
CLASS_LOSS_WEIGHTS: dict[str, float] = {"X": 1.6}
DEFAULT_LOGIT_BIAS: dict[str, float] = {"X": 0.9}


class AugmentedHandDataset(Dataset):
    """Training dataset with on-the-fly 3D wrist rotation, keypoint jitter, and per-sample weights."""

    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        sample_weights: np.ndarray | None = None,
        augment_prob: float = AUGMENT_PROB,
        seed: int = RANDOM_STATE,
    ) -> None:
        self.features = np.asarray(features, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.int64)
        if sample_weights is None:
            self.sample_weights = np.ones(len(self.labels), dtype=np.float32)
        else:
            self.sample_weights = np.asarray(sample_weights, dtype=np.float32)
        self.augment_prob = augment_prob
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.features[idx]
        if self.augment_prob > 0.0 and self.rng.random() < self.augment_prob:
            feat = augment_feature_vector(
                feat,
                rng=self.rng,
                max_rot_z_deg=AUG_MAX_ROT_Z_DEG,
                max_rot_xy_deg=AUG_MAX_ROT_XY_DEG,
                jitter_std=AUG_JITTER_STD,
                scale_jitter=AUG_SCALE_JITTER,
            )
        return (
            torch.from_numpy(feat.copy()),
            torch.tensor(self.labels[idx], dtype=torch.long),
            torch.tensor(self.sample_weights[idx], dtype=torch.float32),
        )


class HandPoseMLP(nn.Module):
    """MLP classifier for 77-dimensional hand landmark features."""

    def __init__(self, input_dim: int = FEATURE_DIM, num_classes: int = 23) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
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
    k_clusters: int = OOD_CLUSTERS_PER_CLASS,
    percentile: float = OOD_PERCENTILE,
) -> None:
    """Fit multi-prototype (L/R & angle clusters) OOD distance radii per class."""
    num_classes = len(labels)
    feat_dim = X.shape[1]
    prototypes = np.zeros((num_classes, k_clusters, feat_dim), dtype=np.float32)
    radii = np.zeros((num_classes,), dtype=np.float32)

    for cls_idx in range(num_classes):
        cls_x = X[y == cls_idx]
        n_k = min(k_clusters, len(cls_x))
        km = KMeans(n_clusters=n_k, random_state=RANDOM_STATE, n_init=10)
        km.fit(cls_x)
        centers = km.cluster_centers_.astype(np.float32)
        if n_k < k_clusters:
            pad = np.repeat(centers[:1], k_clusters - n_k, axis=0)
            centers = np.vstack([centers, pad])
        prototypes[cls_idx] = centers

        # Nearest-prototype Euclidean distance for every sample in this class
        dists = np.linalg.norm(cls_x[:, None, :] - centers[None, :, :], axis=2).min(axis=1)
        radii[cls_idx] = float(np.percentile(dists, percentile))

    np.savez(
        output_path,
        prototypes=prototypes,
        radii=radii,
        labels=np.asarray(labels),
    )

    json_path = output_path.with_suffix(".json")
    payload = {
        "labels": [str(lbl) for lbl in labels],
        "radii": [round(float(r), 6) for r in radii.tolist()],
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
    if "sample_weights" in data.files:
        w_raw = data["sample_weights"].astype(np.float32)
    else:
        w_raw = np.ones(len(y_raw), dtype=np.float32)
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

    X_train, X_val, y_train, y_val, w_train, _w_val = train_test_split(
        X,
        y,
        w_raw,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    train_dataset = AugmentedHandDataset(
        X_train,
        y_train,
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
    criterion = nn.CrossEntropyLoss(weight=loss_weights, reduction="none")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    print(
        f"Training HandPoseMLP on {device} | "
        f"train={len(X_train)} (3D keypoint aug p={AUGMENT_PROB}, "
        f"sample_weights=[{w_train.min():.2f}..{w_train.max():.2f}]), "
        f"val={len(X_val)}, num_classes={num_classes} {labels}"
    )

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

        if epoch % 30 == 0 or epoch == EPOCHS:
            model.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                    preds = model(batch_x).argmax(dim=1)
                    correct += int((preds == batch_y).sum().item())
                    total += batch_y.size(0)
            val_acc = correct / max(total, 1)
            avg_loss = running_loss / max(len(train_dataset), 1)
            print(
                f"Epoch [{epoch:3d}/{EPOCHS}] "
                f"Train Loss: {avg_loss:.4f} | Val Accuracy: {val_acc * 100:.2f}%"
            )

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
    save_ood_prototypes(X, y, labels, OOD_PROTOTYPES_PATH)

    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump(labels, f, ensure_ascii=False, indent=2)

    print(f"Exported ONNX model to: {ONNX_PATH}")
    print(f"Saved OOD prototypes to: {OOD_PROTOTYPES_PATH}")
    print(f"Saved {len(labels)} labels to: {LABELS_PATH}")


if __name__ == "__main__":
    main()
