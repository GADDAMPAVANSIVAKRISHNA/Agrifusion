"""Phase 6 Step 6: controlled CPU training loop with spatially isolated early stopping,
resumable checkpointing and reproducible seeding.
"""

from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from model_development.metrics import regression_metrics


@dataclass
class TrainConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    max_epochs: int = 100
    patience: int = 12
    grad_clip: float = 1.0
    seed: int = 42
    huber_delta: float = 1.0  # applied to the standardised target
    min_delta: float = 1e-5
    modality_dropout: float = 0.0
    verbose: bool = False


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


def resolve_device(prefer_cuda: bool = False) -> torch.device:
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def predict_normalized(model: nn.Module, loader: Any, device: torch.device) -> np.ndarray:
    model.eval()
    preds: list[np.ndarray] = []
    for batch in loader:
        batch = {k: (v.to(device) if torch.is_tensor(v) else [t.to(device) for t in v]) for k, v in batch.items()}
        out = model(batch)
        preds.append(out.detach().cpu().numpy())
    return np.concatenate(preds, axis=0) if preds else np.zeros((0,), dtype=float)


def predict(model: nn.Module, loader: Any, device: torch.device, target_mean: float, target_std: float) -> np.ndarray:
    z = predict_normalized(model, loader, device)
    return z * target_std + target_mean


def _loader_loss(model: nn.Module, loader: Any, loss_fn: nn.Module, device: torch.device) -> float:
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: (v.to(device) if torch.is_tensor(v) else [t.to(device) for t in v]) for k, v in batch.items()}
            out = model(batch)
            loss = loss_fn(out, batch["label"])
            total += float(loss.item()) * len(batch["label"])
            count += len(batch["label"])
    return total / max(count, 1)


def fit_model(
    model: nn.Module,
    train_loader: Any,
    stop_loader: Any,
    *,
    device: torch.device,
    config: TrainConfig,
    checkpoint_cb: Any | None = None,
) -> dict[str, Any]:
    """Train with inner early stopping on a spatially separated subset.

    Checkpoint selection uses the inner stopping subset ONLY; the caller evaluates the
    selected checkpoint on the untouched fold evaluation records (no leakage).
    """
    seed_everything(config.seed)
    model.to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    loss_fn = nn.HuberLoss(delta=config.huber_delta)

    history: dict[str, list[float]] = {"train_loss": [], "stop_loss": [], "epoch_seconds": []}
    best_state = copy.deepcopy(model.state_dict())
    best_stop = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    t0 = time.perf_counter()

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        ep_loss = 0.0
        n = 0
        e0 = time.perf_counter()
        for batch in train_loader:
            batch = {k: (v.to(device) if torch.is_tensor(v) else [t.to(device) for t in v]) for k, v in batch.items()}
            optim.zero_grad(set_to_none=True)
            out = model(batch)
            loss = loss_fn(out, batch["label"])
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss (NaN/Inf)")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optim.step()
            ep_loss += float(loss.item()) * len(batch["label"])
            n += len(batch["label"])
        ep_loss /= max(n, 1)
        stop_loss = _loader_loss(model, stop_loader, loss_fn, device)
        history["train_loss"].append(ep_loss)
        history["stop_loss"].append(stop_loss)
        history["epoch_seconds"].append(time.perf_counter() - e0)

        improved = stop_loss < (best_stop - config.min_delta)
        if improved:
            best_stop = stop_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if config.verbose:
            print(f"    epoch {epoch:3d} train={ep_loss:.5f} stop={stop_loss:.5f} best={best_stop:.5f}@e{best_epoch}", flush=True)

        if checkpoint_cb is not None:
            checkpoint_cb(epoch, ep_loss, stop_loss, best_epoch)

        if epochs_no_improve >= config.patience:
            break

    total_seconds = time.perf_counter() - t0
    model.load_state_dict(best_state)
    return {
        "history": history,
        "best_epoch": int(best_epoch),
        "best_stop_loss": float(best_stop),
        "epochs_run": int(len(history["train_loss"])),
        "train_seconds": float(total_seconds),
    }


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return regression_metrics(y_true, y_pred)
