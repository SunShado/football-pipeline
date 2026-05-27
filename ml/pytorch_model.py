"""
ml/pytorch_model.py
────────────────────
PyTorch neural network for match outcome prediction.

Architecture: feedforward MLP with residual connections,
batch normalisation, and dropout for regularisation.

Demonstrates:
  - PyTorch model design with modern best practices
  - Training loop with early stopping
  - torchmetrics for evaluation
  - Comparison against sklearn baseline
  - Model export (ONNX-ready structure)

Usage:
    python -m ml.pytorch_model
"""

from __future__ import annotations

from pathlib import Path

import mlflow
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset
from torchmetrics import Accuracy, F1Score

from ingestion.settings import Settings
from ml.features import FEATURE_COLS, build_features, to_numpy

# ── Reproducibility ───────────────────────────────────────────────────────────

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Model architecture ────────────────────────────────────────────────────────


class ResidualBlock(nn.Module):
    """A single residual block: Linear → BN → ReLU → Dropout → Linear → BN + skip."""

    def __init__(self, dim: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x + self.block(x))  # Skip connection


class MatchPredictor(nn.Module):
    """
    MLP with residual connections for 3-class match outcome prediction.

    Input:  (batch, n_features)
    Output: (batch, 3)  — log-probabilities for [Home Win, Draw, Away Win]
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        n_residual_blocks: int = 3,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()

        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Residual blocks
        self.res_blocks = nn.Sequential(
            *[ResidualBlock(hidden_dim, dropout) for _ in range(n_residual_blocks)]
        )

        # Output head
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(hidden_dim // 2, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        x = self.res_blocks(x)
        return self.head(x)  # Raw logits


# ── Training ──────────────────────────────────────────────────────────────────


class EarlyStopping:
    def __init__(self, patience: int = 15, min_delta: float = 0.001) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.should_stop = False

    def __call__(self, val_loss: float) -> None:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True


def train_pytorch_model(
    settings: Settings | None = None,
    epochs: int = 100,
    batch_size: int = 32,
    lr: float = 1e-3,
    hidden_dim: int = 128,
    dropout: float = 0.3,
    n_residual_blocks: int = 3,
    log_to_mlflow: bool = True,
) -> MatchPredictor:
    """
    Train the PyTorch model and return it.
    Logs all metrics and the final model to MLflow.
    """
    settings = settings or Settings()
    Path("models").mkdir(exist_ok=True)

    # ── Data ────────────────────────────────────────────────────────────────
    feature_df = build_features(settings)
    X_np, y_np = to_numpy(feature_df)

    # Temporal train/val/test split (no shuffle — time series)
    n = len(X_np)
    train_end = int(n * 0.70)
    val_end   = int(n * 0.85)
    X_train, y_train = X_np[:train_end],  y_np[:train_end]
    X_val,   y_val   = X_np[train_end:val_end], y_np[train_end:val_end]
    X_test,  y_test  = X_np[val_end:],    y_np[val_end:]

    # Normalise (fit only on train)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    def to_tensor(arr: np.ndarray, dtype=torch.float32) -> torch.Tensor:
        return torch.tensor(arr, dtype=dtype).to(DEVICE)

    train_loader = DataLoader(
        TensorDataset(to_tensor(X_train), to_tensor(y_train, torch.long)),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(to_tensor(X_val), to_tensor(y_val, torch.long)),
        batch_size=batch_size,
    )

    # ── Model ────────────────────────────────────────────────────────────────
    model = MatchPredictor(
        input_dim=X_train.shape[1],
        hidden_dim=hidden_dim,
        n_residual_blocks=n_residual_blocks,
        dropout=dropout,
    ).to(DEVICE)

    # Class-weighted loss to handle imbalance (draws are underrepresented)
    class_counts = np.bincount(y_train)
    weights = torch.tensor(1.0 / class_counts, dtype=torch.float32).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weights)

    optimiser = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimiser, T_max=epochs)
    early_stop = EarlyStopping(patience=15)

    # Metrics
    acc_metric = Accuracy(task="multiclass", num_classes=3).to(DEVICE)
    f1_metric  = F1Score(task="multiclass", num_classes=3, average="macro").to(DEVICE)

    # ── MLflow run ───────────────────────────────────────────────────────────
    mlflow.set_tracking_uri("mlruns")
    mlflow.set_experiment("football-match-predictor")

    with mlflow.start_run(run_name="pytorch_mlp"):
        mlflow.log_params({
            "model_type": "ResidualMLP",
            "input_dim": X_train.shape[1],
            "hidden_dim": hidden_dim,
            "n_residual_blocks": n_residual_blocks,
            "dropout": dropout,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "n_train": len(X_train),
            "n_val": len(X_val),
            "n_test": len(X_test),
        })

        best_val_loss = float("inf")
        best_state = None

        logger.info(f"Training PyTorch model on {DEVICE} | {len(X_train)} samples")
        for epoch in range(1, epochs + 1):
            # ── Train ────────────────────────────────────────────────────────
            model.train()
            train_loss = 0.0
            for X_batch, y_batch in train_loader:
                optimiser.zero_grad()
                logits = model(X_batch)
                loss = criterion(logits, y_batch)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimiser.step()
                train_loss += loss.item() * len(X_batch)
            train_loss /= len(X_train)
            scheduler.step()

            # ── Validate ─────────────────────────────────────────────────────
            model.eval()
            val_loss = 0.0
            acc_metric.reset()
            f1_metric.reset()
            with torch.no_grad():
                for X_batch, y_batch in val_loader:
                    logits = model(X_batch)
                    val_loss += criterion(logits, y_batch).item() * len(X_batch)
                    preds = logits.argmax(dim=1)
                    acc_metric.update(preds, y_batch)
                    f1_metric.update(preds, y_batch)
            val_loss /= len(X_val)
            val_acc = acc_metric.compute().item()
            val_f1  = f1_metric.compute().item()

            # Save best weights
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

            # Log every 10 epochs
            if epoch % 10 == 0:
                mlflow.log_metrics({
                    "train_loss": train_loss,
                    "val_loss":   val_loss,
                    "val_acc":    val_acc,
                    "val_f1":     val_f1,
                }, step=epoch)
                logger.info(
                    f"Epoch {epoch:3d}/{epochs} | "
                    f"train_loss={train_loss:.4f} | "
                    f"val_loss={val_loss:.4f} | "
                    f"val_acc={val_acc:.3f} | "
                    f"val_f1={val_f1:.3f}"
                )

            early_stop(val_loss)
            if early_stop.should_stop:
                logger.info(f"Early stopping at epoch {epoch}")
                break

        # ── Test-set evaluation ───────────────────────────────────────────
        model.load_state_dict(best_state)
        model.eval()

        X_test_t = to_tensor(X_test)
        y_test_t = to_tensor(y_test, torch.long)
        with torch.no_grad():
            logits = model(X_test_t)
            preds  = logits.argmax(dim=1)

        acc_metric.reset(); f1_metric.reset()
        test_acc = acc_metric(preds, y_test_t).item()
        test_f1  = f1_metric(preds, y_test_t).item()

        mlflow.log_metrics({
            "test_accuracy": test_acc,
            "test_f1_macro": test_f1,
        })
        logger.info(f"\n✅ PyTorch test accuracy: {test_acc:.3f} | F1: {test_f1:.3f}")

        # Save model
        torch.save(model.state_dict(), "models/pytorch_match_predictor.pt")
        mlflow.log_artifact("models/pytorch_match_predictor.pt")

    return model
