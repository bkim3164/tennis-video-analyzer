"""Training loop: checkpointing, early stopping, TensorBoard logging.

One generic supervised loop, config-driven, sized for this project's
reality: a few hundred training clips and a CPU. That means no mixed
precision, no distributed anything — just the pieces that affect result
quality and reproducibility:

- **Early stopping on validation loss** with patience, because with ~500
  training windows a BiGRU can start memorizing within tens of epochs.
- **Best-checkpoint saving** (weights + config + label space in one file),
  so "the model" is always the best-validation one, not the last one.
- **TensorBoard scalars** per epoch (train/val loss, val accuracy) under
  ``runs/`` for loss-curve screenshots in the Day 14 report.
- **Full seeding** of Python/NumPy/torch for repeatable runs.

Usage (Day 11 does the real run)::

    python -m tennis_analyzer.training.loop --cache-dir data/cache
"""

import argparse
import random
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset

from tennis_analyzer.models.stroke_classifier import (
    StrokeClassifier,
    StrokeClassifierConfig,
    load_model_config,
)

#: Default config file, relative to the repo root.
DEFAULT_CONFIG: str = "configs/stroke_classifier.yaml"


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters of the training procedure.

    Attributes:
        lr: Adam learning rate.
        weight_decay: L2 regularization strength.
        batch_size: Minibatch size.
        max_epochs: Upper bound on epochs (early stopping usually wins).
        patience: Epochs without val-loss improvement before stopping.
        seed: Seed for Python, NumPy, and torch RNGs.
    """

    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    max_epochs: int = 100
    patience: int = 10
    seed: int = 42


def load_training_config(path: Path | str) -> TrainingConfig:
    """Load the ``training:`` section of a YAML config file.

    Args:
        path: YAML file with a top-level ``training`` mapping.

    Returns:
        The parsed config.

    Raises:
        ValueError: If the section is missing or has unknown keys.
    """
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text())
    if "training" not in raw:
        raise ValueError(f"{path} has no 'training' section")
    known = {f.name for f in fields(TrainingConfig)}
    unknown = set(raw["training"]) - known
    if unknown:
        raise ValueError(f"unknown training config keys: {sorted(unknown)}")
    return TrainingConfig(**raw["training"])


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and torch for reproducible runs.

    Args:
        seed: The seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate(model: nn.Module, loader: DataLoader) -> tuple[float, float]:
    """Compute mean cross-entropy loss and accuracy over a loader.

    Args:
        model: Classifier producing ``(B, n_classes)`` logits.
        loader: Batches with ``keypoints`` and ``stroke`` keys.

    Returns:
        Tuple of ``(mean_loss, accuracy)``.
    """
    criterion = nn.CrossEntropyLoss(reduction="sum")
    model.eval()
    total_loss, correct, count = 0.0, 0, 0
    with torch.no_grad():
        for batch in loader:
            logits = model(batch["keypoints"])
            total_loss += criterion(logits, batch["stroke"]).item()
            correct += (logits.argmax(dim=1) == batch["stroke"]).sum().item()
            count += len(batch["stroke"])
    return total_loss / max(count, 1), correct / max(count, 1)


def save_checkpoint(
    path: Path, model: StrokeClassifier, extra: dict[str, Any] | None = None
) -> None:
    """Save model weights together with everything needed to rebuild it.

    Args:
        path: Destination ``.pt`` file (parent directories created).
        model: The model to snapshot.
        extra: Additional metadata to store (e.g. epoch, val metrics).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_config": asdict(model.config),
            **(extra or {}),
        },
        path,
    )


def load_checkpoint(path: Path | str) -> tuple[StrokeClassifier, dict[str, Any]]:
    """Rebuild a model from a checkpoint file.

    Args:
        path: Checkpoint written by :func:`save_checkpoint`.

    Returns:
        The restored model (in eval mode) and the checkpoint's metadata.
    """
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = StrokeClassifier(StrokeClassifierConfig(**payload["model_config"]))
    model.load_state_dict(payload["state_dict"])
    model.eval()
    meta = {k: v for k, v in payload.items() if k not in ("state_dict", "model_config")}
    return model, meta


def train(
    model: StrokeClassifier,
    train_dataset: Dataset,
    val_dataset: Dataset,
    config: TrainingConfig | None = None,
    checkpoint_path: Path | str = "models/stroke_classifier.pt",
    log_dir: Path | str | None = None,
) -> dict[str, list[float]]:
    """Train with early stopping, keeping the best-validation checkpoint.

    Args:
        model: The classifier to train (modified in place).
        train_dataset: Training split.
        val_dataset: Validation split (drives early stopping).
        config: Training hyperparameters; defaults to :class:`TrainingConfig`.
        checkpoint_path: Where the best model is saved.
        log_dir: TensorBoard log directory; ``None`` disables logging
            (keeps unit tests free of writer file handles).

    Returns:
        Per-epoch history: ``train_loss``, ``val_loss``, ``val_accuracy``.
    """
    cfg = config or TrainingConfig()
    seed_everything(cfg.seed)
    train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg.batch_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    criterion = nn.CrossEntropyLoss()

    writer = None
    if log_dir is not None:
        from torch.utils.tensorboard import SummaryWriter  # noqa: PLC0415 - optional dep

        writer = SummaryWriter(str(log_dir))

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_accuracy": []}
    best_val_loss = float("inf")
    epochs_since_best = 0
    checkpoint_path = Path(checkpoint_path)

    for epoch in range(cfg.max_epochs):
        model.train()
        running_loss, seen = 0.0, 0
        for batch in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(batch["keypoints"]), batch["stroke"])
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(batch["stroke"])
            seen += len(batch["stroke"])
        train_loss = running_loss / max(seen, 1)
        val_loss, val_accuracy = evaluate(model, val_loader)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)
        if writer is not None:
            writer.add_scalar("loss/train", train_loss, epoch)
            writer.add_scalar("loss/val", val_loss, epoch)
            writer.add_scalar("accuracy/val", val_accuracy, epoch)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_since_best = 0
            save_checkpoint(
                checkpoint_path,
                model,
                extra={"epoch": epoch, "val_loss": val_loss, "val_accuracy": val_accuracy},
            )
        else:
            epochs_since_best += 1
            if epochs_since_best >= cfg.patience:
                break  # early stop: no val improvement for `patience` epochs

    if writer is not None:
        writer.close()
    return history


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: train the StrokeClassifier on the cached dataset.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    from tennis_analyzer.data.dataset import make_datasets  # noqa: PLC0415 - keep CLI lazy

    parser = argparse.ArgumentParser(description="Train the StrokeClassifier.")
    parser.add_argument("--cache-dir", default="data/cache", help="preprocessed cache")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="YAML config path")
    parser.add_argument("--checkpoint", default="models/stroke_classifier.pt")
    parser.add_argument("--log-dir", default="runs/stroke_classifier")
    args = parser.parse_args(argv)

    model = StrokeClassifier(load_model_config(args.config))
    training_config = load_training_config(args.config)
    datasets = make_datasets(args.cache_dir, seed=training_config.seed)
    history = train(
        model,
        datasets["train"],
        datasets["val"],
        training_config,
        checkpoint_path=args.checkpoint,
        log_dir=args.log_dir,
    )
    best = int(np.argmin(history["val_loss"]))
    print(
        f"Trained {len(history['val_loss'])} epochs; best epoch {best}: "
        f"val_loss={history['val_loss'][best]:.4f}, "
        f"val_accuracy={history['val_accuracy'][best]:.1%}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
