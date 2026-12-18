"""Day 12 experiment: does training-time augmentation earn its keep?

Trains the BiGRU twice on *identical* player-level folds — once on the raw
cached windows (the Day 11 configuration) and once with the Day 12
augmentation pipeline on the training fold — and compares both best-val
checkpoints on the same held-out test actors. The only variable is the
training-fold transform: same model config, same training config, same
seed, and val/test are never augmented in either run.

Outputs land in one place per run:

- ``<out-dir>/metrics.json`` — machine-readable results (Day 14's report
  reads this alongside Day 11's),
- both best checkpoints (``models/stroke_classifier.pt`` plain,
  ``models/stroke_classifier_aug.pt`` augmented),
- optional TensorBoard scalars, one subdirectory per arm.

Usage (after download + preprocess have built the cache)::

    python -m tennis_analyzer.training.augmentation_experiment --cache-dir data/cache
"""

import argparse
import json
from pathlib import Path
from typing import Any

from torch.utils.data import DataLoader

from tennis_analyzer.data.augment import Augmenter, load_augment_config
from tennis_analyzer.data.dataset import make_datasets
from tennis_analyzer.models.stroke_classifier import StrokeClassifier, load_model_config
from tennis_analyzer.training.loop import (
    DEFAULT_CONFIG,
    evaluate,
    load_checkpoint,
    load_training_config,
    train,
)

#: Default output directory for this experiment's metrics.
DEFAULT_OUT_DIR: str = "runs/day12_augmentation"


def run_augmentation_experiment(
    cache_dir: Path | str,
    config_path: Path | str = DEFAULT_CONFIG,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    checkpoint_dir: Path | str = "models",
    log_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Train plain and augmented BiGRUs on identical folds and compare.

    Args:
        cache_dir: Preprocessed keypoint cache (with ``index.csv``).
        config_path: YAML holding ``model``, ``training`` and
            ``augmentation`` sections.
        out_dir: Where ``metrics.json`` is written.
        checkpoint_dir: Directory receiving ``stroke_classifier.pt`` (plain
            arm) and ``stroke_classifier_aug.pt`` (augmented arm).
        log_dir: TensorBoard root; each arm logs to a subdirectory.
            ``None`` disables logging.

    Returns:
        The metrics mapping that was written to ``metrics.json``.
    """
    model_config = load_model_config(config_path)
    training_config = load_training_config(config_path)
    augment_config = load_augment_config(config_path)
    checkpoint_dir = Path(checkpoint_dir)

    arms: dict[str, Any] = {}
    for arm, augment, checkpoint in (
        ("plain", None, checkpoint_dir / "stroke_classifier.pt"),
        (
            "augmented",
            # Augmenter RNG seeded from the training seed: the whole arm is
            # reproducible from the config file alone.
            Augmenter(augment_config, seed=training_config.seed),
            checkpoint_dir / "stroke_classifier_aug.pt",
        ),
    ):
        # Rebuilt per arm with the same seed -> identical actor folds; only
        # the train fold's transform differs between arms.
        datasets = make_datasets(cache_dir, seed=training_config.seed, augment=augment)
        model = StrokeClassifier(model_config)
        history = train(
            model,
            datasets["train"],
            datasets["val"],
            training_config,
            checkpoint_path=checkpoint,
            log_dir=None if log_dir is None else Path(log_dir) / arm,
        )
        # Evaluate the *best-validation* model, not the last epoch's — and
        # note `datasets["val"]`/`datasets["test"]` carry no augmenter.
        best_model, meta = load_checkpoint(checkpoint)
        val_loss, val_accuracy = evaluate(best_model, DataLoader(datasets["val"], batch_size=64))
        test_loss, test_accuracy = evaluate(best_model, DataLoader(datasets["test"], batch_size=64))
        arms[arm] = {
            "checkpoint": str(checkpoint),
            "epochs_trained": len(history["val_loss"]),
            "best_epoch": int(meta["epoch"]),
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
            "history": history,
        }

    folds = make_datasets(cache_dir, seed=training_config.seed)
    metrics: dict[str, Any] = {
        "cache_dir": str(cache_dir),
        "config": str(config_path),
        "seed": training_config.seed,
        "augmentation": {
            "max_shift": augment_config.max_shift,
            "mirror_prob": augment_config.mirror_prob,
            "noise_std": augment_config.noise_std,
        },
        "folds": {name: len(ds) for name, ds in folds.items()},
        **arms,
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def format_comparison(metrics: dict[str, Any]) -> str:
    """Render the augmentation comparison as a Markdown table.

    Args:
        metrics: Output of :func:`run_augmentation_experiment`.

    Returns:
        A table ready for the console or the Day 14 report.
    """
    rows = [
        "| training data | val acc | test acc | test loss | epochs |",
        "|---|---|---|---|---|",
    ]
    for name, key in (("plain", "plain"), ("augmented", "augmented")):
        m = metrics[key]
        rows.append(
            f"| {name} | {m['val_accuracy']:.1%} | {m['test_accuracy']:.1%} "
            f"| {m['test_loss']:.4f} | {m['epochs_trained']} |"
        )
    aug = metrics["augmentation"]
    delta = metrics["augmented"]["test_accuracy"] - metrics["plain"]["test_accuracy"]
    rows.append(
        f"\nAugmentation: shift +/-{aug['max_shift']} frames, mirror p={aug['mirror_prob']}, "
        f"noise sd={aug['noise_std']} - test-accuracy delta {delta:+.1%}. "
        f"Identical folds, seed {metrics['seed']}."
    )
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: run the Day 12 comparison end to end.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(
        description="Retrain the BiGRU with and without augmentation, compare on test."
    )
    parser.add_argument("--cache-dir", default="data/cache", help="preprocessed cache")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="YAML config path")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="metrics output directory")
    parser.add_argument("--checkpoint-dir", default="models", help="checkpoint directory")
    parser.add_argument("--log-dir", default="runs/stroke_classifier_aug")
    args = parser.parse_args(argv)

    metrics = run_augmentation_experiment(
        args.cache_dir,
        config_path=args.config,
        out_dir=args.out_dir,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
    )
    print(format_comparison(metrics))
    print(f"\nmetrics written to {Path(args.out_dir) / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
