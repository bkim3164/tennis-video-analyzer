"""Day 11 experiment: BiGRU vs. logistic baseline on identical folds.

The first real training run, framed as a controlled comparison. Both models
see the *same* player-level train/val/test folds (same seed, same cache),
train with early stopping on the same validation split, and report on the
same held-out test actors — so the only variable is the model class. The
question being answered: does modeling the *temporal* structure of a swing
buy anything over a linear read of the flattened coordinates?

Outputs land in one place per run:

- ``<out-dir>/metrics.json`` — machine-readable results, including per-epoch
  histories (Day 14's report reads this and plots the curves),
- the best BiGRU checkpoint (``models/stroke_classifier.pt`` by default),
- TensorBoard scalars for the loss-curve screenshots.

Usage (after download + preprocess have built the cache)::

    python -m tennis_analyzer.training.experiment --cache-dir data/cache
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from torch.utils.data import DataLoader

from tennis_analyzer.data.dataset import StrokeWindowDataset, make_datasets
from tennis_analyzer.models.stroke_classifier import StrokeClassifier, load_model_config
from tennis_analyzer.training.baseline import LogisticBaseline, load_baseline_config
from tennis_analyzer.training.loop import (
    DEFAULT_CONFIG,
    evaluate,
    load_checkpoint,
    load_training_config,
    train,
)

#: Default output directory for this experiment's metrics.
DEFAULT_OUT_DIR: str = "runs/day11_baseline_vs_bigru"


def dataset_to_arrays(
    dataset: StrokeWindowDataset, target: str = "stroke"
) -> tuple[np.ndarray, np.ndarray]:
    """Materialize a fold as flat NumPy arrays for the linear baseline.

    Args:
        dataset: A fold of cached stroke windows.
        target: Which label to return, ``"stroke"`` or ``"expert"``.

    Returns:
        Tuple of ``(features, labels)``: float32 ``(N, T*F)`` flattened
        windows and int64 ``(N,)`` class indices.
    """
    xs, ys = [], []
    for item in dataset:  # items are already NaN-cleaned float32 tensors
        xs.append(item["keypoints"].numpy().reshape(-1))
        ys.append(int(item[target]))
    return np.stack(xs), np.asarray(ys, dtype=np.int64)


def run_experiment(
    cache_dir: Path | str,
    config_path: Path | str = DEFAULT_CONFIG,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    checkpoint_path: Path | str = "models/stroke_classifier.pt",
    log_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Train both models on identical folds and evaluate on held-out actors.

    Args:
        cache_dir: Preprocessed keypoint cache (with ``index.csv``).
        config_path: YAML holding ``model``, ``training`` and ``baseline``
            sections.
        out_dir: Where ``metrics.json`` is written.
        checkpoint_path: Where the best BiGRU checkpoint is saved.
        log_dir: TensorBoard directory; ``None`` disables logging.

    Returns:
        The metrics mapping that was written to ``metrics.json``.
    """
    model_config = load_model_config(config_path)
    training_config = load_training_config(config_path)
    baseline_config = load_baseline_config(config_path)
    # One split drives everything: the fold seed is the training seed, so
    # rerunning with the same config reproduces the exact same actors per fold.
    datasets = make_datasets(cache_dir, seed=training_config.seed)

    # --- Neural network -------------------------------------------------
    model = StrokeClassifier(model_config)
    history = train(
        model,
        datasets["train"],
        datasets["val"],
        training_config,
        checkpoint_path=checkpoint_path,
        log_dir=log_dir,
    )
    # Evaluate the *best-validation* model, not the last epoch's.
    best_model, meta = load_checkpoint(checkpoint_path)
    nn_val = evaluate(best_model, DataLoader(datasets["val"], batch_size=64))
    nn_test = evaluate(best_model, DataLoader(datasets["test"], batch_size=64))

    # --- Linear baseline (same folds, flattened) ------------------------
    x_train, y_train = dataset_to_arrays(datasets["train"])
    x_val, y_val = dataset_to_arrays(datasets["val"])
    x_test, y_test = dataset_to_arrays(datasets["test"])
    baseline = LogisticBaseline(baseline_config)
    baseline_history = baseline.fit(
        x_train, y_train, x_val, y_val, n_classes=model_config.n_classes
    )
    base_val = baseline.evaluate(x_val, y_val)
    base_test = baseline.evaluate(x_test, y_test)

    metrics: dict[str, Any] = {
        "cache_dir": str(cache_dir),
        "config": str(config_path),
        "seed": training_config.seed,
        "folds": {name: len(ds) for name, ds in datasets.items()},
        "bigru": {
            "epochs_trained": len(history["val_loss"]),
            "best_epoch": int(meta["epoch"]),
            "val_loss": nn_val[0],
            "val_accuracy": nn_val[1],
            "test_loss": nn_test[0],
            "test_accuracy": nn_test[1],
            # Per-epoch curves, so the Day 14 report can plot them without
            # needing the TensorBoard event files.
            "history": history,
        },
        "baseline": {
            "epochs_trained": len(baseline_history["val_loss"]),
            "val_loss": base_val[0],
            "val_accuracy": base_val[1],
            "test_loss": base_test[0],
            "test_accuracy": base_test[1],
            "history": baseline_history,
        },
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def format_comparison(metrics: dict[str, Any]) -> str:
    """Render the headline comparison as a Markdown table.

    Args:
        metrics: Output of :func:`run_experiment`.

    Returns:
        A table ready for the console or the Day 14 report.
    """
    rows = [
        "| model | val acc | test acc | test loss | epochs |",
        "|---|---|---|---|---|",
    ]
    for name, key in (("BiGRU", "bigru"), ("logistic baseline", "baseline")):
        m = metrics[key]
        rows.append(
            f"| {name} | {m['val_accuracy']:.1%} | {m['test_accuracy']:.1%} "
            f"| {m['test_loss']:.4f} | {m['epochs_trained']} |"
        )
    folds = metrics["folds"]
    rows.append(
        f"\nFolds (clips): train={folds['train']}, val={folds['val']}, test={folds['test']} "
        f"- player-level split, seed {metrics['seed']}."
    )
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: run the Day 11 comparison end to end.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description="Train BiGRU + baseline, compare on test.")
    parser.add_argument("--cache-dir", default="data/cache", help="preprocessed cache")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="YAML config path")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="metrics output directory")
    parser.add_argument("--checkpoint", default="models/stroke_classifier.pt")
    parser.add_argument("--log-dir", default="runs/stroke_classifier")
    args = parser.parse_args(argv)

    metrics = run_experiment(
        args.cache_dir,
        config_path=args.config,
        out_dir=args.out_dir,
        checkpoint_path=args.checkpoint,
        log_dir=args.log_dir,
    )
    print(format_comparison(metrics))
    print(f"\nmetrics written to {Path(args.out_dir) / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
