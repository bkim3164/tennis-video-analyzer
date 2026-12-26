"""Train the ExpertScorer and measure whether it generalizes to new players.

Three models learn expert-vs-beginner on the same player-level folds:

- ``pretrained``: ExpertScorer whose encoder starts from a StrokeClassifier
  trained on the *same* training players, then fine-tuned end to end;
- ``scratch``: identical architecture, random initialization, which shows
  what reusing the backbone is worth;
- ``baseline``: logistic regression on the flattened window.

**Why several splits.** THETIS has 55 subjects, so a 15% test fold is about
eight people and one unlucky draw moves the result a lot. The whole
comparison is repeated over several split seeds and reported as mean and
spread. The StrokeClassifier is retrained for every split: a backbone from
another split would already have seen some of the test players.

The architecture kept as "the" ExpertScorer is the neural arm with the lower
mean validation loss. Its checkpoint comes from the first split, whose seed
is the config's, so it shares folds with the other experiments. Test results
play no part in either choice.

Outputs:

- ``<out-dir>/metrics.json``: every metric, per split and averaged;
- ``<out-dir>/predictions.csv``: val and test logits of the kept model, the
  input for score calibration;
- ``<checkpoint-dir>/expert_scorer.pt``.

Usage (after download + preprocess have built the cache)::

    python -m tennis_analyzer.training.expert_experiment --cache-dir data/cache
"""

import argparse
import csv
import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from tennis_analyzer.data.augment import Augmenter, load_augment_config
from tennis_analyzer.data.dataset import StrokeWindowDataset, make_datasets
from tennis_analyzer.models.expert_scorer import ExpertScorer
from tennis_analyzer.models.stroke_classifier import StrokeClassifier, load_model_config
from tennis_analyzer.training.baseline import LogisticBaseline, load_baseline_config
from tennis_analyzer.training.experiment import dataset_to_arrays
from tennis_analyzer.training.expert_metrics import ExpertPrediction, summarize
from tennis_analyzer.training.loop import (
    DEFAULT_CONFIG,
    EXPERT_OBJECTIVE,
    evaluate,
    load_checkpoint,
    load_training_config,
    seed_everything,
    train,
)

#: Default output directory for this experiment.
DEFAULT_OUT_DIR: str = "runs/day15_expert_scorer"

#: Independent player-level splits to average over.
DEFAULT_SPLITS: int = 5

#: Neural arms, simplest first (ties in validation loss keep the earlier one).
NEURAL_ARMS: tuple[str, str] = ("scratch", "pretrained")

#: Every arm, in reporting order.
ARMS: tuple[str, ...] = ("baseline", *NEURAL_ARMS)

#: Metrics averaged over splits, all taken from the test fold.
AVERAGED_METRICS: tuple[str, ...] = (
    "auc",
    "accuracy",
    "balanced_accuracy",
    "player_auc",
    "player_accuracy",
)


def _to_predictions(dataset: StrokeWindowDataset, logits: np.ndarray) -> list[ExpertPrediction]:
    """Pair logits with the identity of the clips they came from.

    Args:
        dataset: The fold, in the order it was scored.
        logits: ``(N,)`` expert logits.

    Returns:
        One prediction per clip.
    """
    return [
        ExpertPrediction(
            clip_id=row["clip_id"],
            actor=int(row["actor"]),
            stroke=row["stroke"],
            is_expert=row["is_expert"] == "True",
            logit=float(logit),
        )
        for row, logit in zip(dataset.rows, logits, strict=True)
    ]


def predict_expert(model: ExpertScorer, dataset: StrokeWindowDataset) -> list[ExpertPrediction]:
    """Score every clip of a fold.

    Args:
        model: Trained scorer.
        dataset: Fold to score (must be unaugmented).

    Returns:
        One prediction per clip, in dataset order.
    """
    model.eval()
    with torch.no_grad():
        batches = [model(b["keypoints"]).numpy() for b in DataLoader(dataset, batch_size=64)]
    return _to_predictions(dataset, np.concatenate(batches))


def _run_split(
    cache_dir: Path | str, config_path: Path | str, seed: int, work_dir: Path, augment: bool
) -> tuple[dict[str, Any], dict[str, dict[str, list[ExpertPrediction]]]]:
    """Train and evaluate every arm on one player-level split.

    Args:
        cache_dir: Preprocessed keypoint cache.
        config_path: Experiment YAML.
        seed: Seeds the split, initialization, shuffling and augmentation.
        work_dir: Receives this split's checkpoints.
        augment: Whether to augment the training fold of the neural arms.

    Returns:
        Tuple of the split's metrics and each arm's val/test predictions.
    """
    training = replace(load_training_config(config_path), seed=seed)
    model_config = load_model_config(config_path)
    plain = make_datasets(cache_dir, seed=seed)

    def train_fold() -> StrokeWindowDataset:
        # A fresh Augmenter per model: sharing one would make each arm's
        # random draws depend on how long the previous arm trained.
        if not augment:
            return plain["train"]
        augmenter = Augmenter(load_augment_config(config_path), seed=seed)
        return make_datasets(cache_dir, seed=seed, augment=augmenter)["train"]

    seed_everything(seed)  # train() seeds too, but only after the model exists
    classifier_path = work_dir / "stroke_classifier.pt"
    train(
        StrokeClassifier(model_config),
        train_fold(),
        plain["val"],
        training,
        checkpoint_path=classifier_path,
    )
    classifier, _ = load_checkpoint(classifier_path)
    _, stroke_accuracy = evaluate(classifier, DataLoader(plain["test"], batch_size=64))

    metrics: dict[str, Any] = {
        "seed": seed,
        "folds": {
            name: {"clips": len(ds), "players": len({row["actor"] for row in ds.rows})}
            for name, ds in plain.items()
        },
        "stroke_test_accuracy": stroke_accuracy,
    }
    predictions: dict[str, dict[str, list[ExpertPrediction]]] = {}

    baseline = LogisticBaseline(load_baseline_config(config_path))
    arrays = {name: dataset_to_arrays(ds, target="expert") for name, ds in plain.items()}
    baseline.fit(*arrays["train"], *arrays["val"], n_classes=2)
    predictions["baseline"] = {}
    for fold in ("val", "test"):
        probs = np.clip(baseline.predict_proba(arrays[fold][0]), 1e-12, None)
        predictions["baseline"][fold] = _to_predictions(
            plain[fold], np.log(probs[:, 1]) - np.log(probs[:, 0])
        )
    metrics["baseline"] = {"val_loss": baseline.evaluate(*arrays["val"])[0]}

    for arm in NEURAL_ARMS:
        seed_everything(seed)
        if arm == "pretrained":
            scorer = ExpertScorer.from_classifier(classifier)
        else:
            scorer = ExpertScorer(replace(model_config, n_classes=1))
        path = work_dir / f"expert_scorer_{arm}.pt"
        history = train(
            scorer,
            train_fold(),
            plain["val"],
            training,
            checkpoint_path=path,
            objective=EXPERT_OBJECTIVE,
        )
        best, meta = load_checkpoint(path, ExpertScorer)
        predictions[arm] = {fold: predict_expert(best, plain[fold]) for fold in ("val", "test")}
        metrics[arm] = {
            "epochs_trained": len(history["val_loss"]),
            "best_epoch": int(meta["epoch"]),
            "val_loss": float(meta["val_loss"]),
            "history": history,
        }

    for arm in ARMS:
        for fold in ("val", "test"):
            metrics[arm][fold] = summarize(predictions[arm][fold])
    return metrics, predictions


def select_arm(splits: list[dict[str, Any]]) -> str:
    """Choose the neural arm with the lowest mean validation loss.

    Args:
        splits: Per-split metrics.

    Returns:
        The selected arm's name; ties go to the simpler arm.
    """
    return min(NEURAL_ARMS, key=lambda arm: np.mean([s[arm]["val_loss"] for s in splits]))


def summarize_splits(splits: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, float]]]:
    """Average each arm's test metrics over splits.

    The standard deviation describes how much the result depends on who was
    held out. It is not a standard error: test folds of different splits
    share players.

    Args:
        splits: Per-split metrics.

    Returns:
        ``{arm: {metric: {"mean": ..., "std": ...}}}``.
    """
    summary: dict[str, dict[str, dict[str, float]]] = {}
    for arm in ARMS:
        summary[arm] = {}
        for metric in AVERAGED_METRICS:
            values = [s[arm]["test"][metric] for s in splits if s[arm]["test"][metric] is not None]
            if values:
                summary[arm][metric] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values)),
                }
    return summary


def _write_predictions(path: Path, predictions: dict[str, list[ExpertPrediction]]) -> None:
    """Write one CSV row per val/test clip.

    Args:
        path: Destination CSV.
        predictions: Predictions keyed by fold name.
    """
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["fold", "clip_id", "actor", "stroke", "is_expert", "logit"]
        )
        writer.writeheader()
        for fold, rows in predictions.items():
            writer.writerows({"fold": fold, **asdict(row)} for row in rows)


def run_expert_experiment(
    cache_dir: Path | str,
    config_path: Path | str = DEFAULT_CONFIG,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    checkpoint_dir: Path | str = "models",
    n_splits: int = DEFAULT_SPLITS,
    augment: bool = True,
) -> dict[str, Any]:
    """Compare all arms over repeated player-level splits.

    Args:
        cache_dir: Preprocessed keypoint cache (with ``index.csv``).
        config_path: YAML with ``model``, ``training``, ``baseline`` and
            ``augmentation`` sections.
        out_dir: Where metrics, predictions and per-split checkpoints go.
        checkpoint_dir: Receives ``expert_scorer.pt``.
        n_splits: Number of splits; seeds count up from the config's.
        augment: Whether to augment the training fold of the neural arms.

    Returns:
        The metrics mapping that was written to ``metrics.json``.

    Raises:
        ValueError: If ``n_splits`` is less than 1.
    """
    if n_splits < 1:
        raise ValueError(f"n_splits must be at least 1, got {n_splits}")
    out_dir, checkpoint_dir = Path(out_dir), Path(checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    first_seed = load_training_config(config_path).seed

    splits: list[dict[str, Any]] = []
    first_predictions: dict[str, dict[str, list[ExpertPrediction]]] = {}
    for seed in range(first_seed, first_seed + n_splits):
        split, predictions = _run_split(
            cache_dir, config_path, seed, out_dir / f"split_{seed}", augment
        )
        splits.append(split)
        first_predictions = first_predictions or predictions

    selected = select_arm(splits)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = checkpoint_dir / "expert_scorer.pt"
    shutil.copyfile(out_dir / f"split_{first_seed}" / f"expert_scorer_{selected}.pt", checkpoint)
    _write_predictions(out_dir / "predictions.csv", first_predictions[selected])

    metrics: dict[str, Any] = {
        "cache_dir": str(cache_dir),
        "config": str(config_path),
        "augmented": augment,
        "selected_arm": selected,
        "checkpoint": str(checkpoint),
        "test_summary": summarize_splits(splits),
        "splits": splits,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def format_results(metrics: dict[str, Any]) -> str:
    """Render the comparison as Markdown.

    Args:
        metrics: Output of :func:`run_expert_experiment`.

    Returns:
        A table of test metrics, mean and spread over splits.
    """
    columns = ("auc", "balanced_accuracy", "player_auc", "player_accuracy")

    def cell(arm: str, metric: str) -> str:
        stats = metrics["test_summary"][arm].get(metric)
        return "n/a" if stats is None else f"{stats['mean']:.3f} ± {stats['std']:.3f}"

    rows = [
        "| model | clip AUC | clip balanced acc | player AUC | player acc |",
        "|---|---|---|---|---|",
    ]
    rows += [f"| {arm} | " + " | ".join(cell(arm, m) for m in columns) + " |" for arm in ARMS]
    test_players = metrics["splits"][0]["folds"]["test"]["players"]
    rows.append(
        f"\nTest metrics, mean ± sd over {len(metrics['splits'])} player-level split(s) of "
        f"about {test_players} test players each. "
        f"Kept: {metrics['selected_arm']} (lowest mean validation loss)."
    )
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: train and evaluate the ExpertScorer.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description="Train the ExpertScorer, compare on new players.")
    parser.add_argument("--cache-dir", default="data/cache", help="preprocessed cache")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="YAML config path")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="metrics output directory")
    parser.add_argument("--checkpoint-dir", default="models", help="checkpoint directory")
    parser.add_argument("--splits", type=int, default=DEFAULT_SPLITS, help="player-level splits")
    parser.add_argument("--no-augment", action="store_true", help="train on unaugmented windows")
    args = parser.parse_args(argv)

    metrics = run_expert_experiment(
        args.cache_dir,
        config_path=args.config,
        out_dir=args.out_dir,
        checkpoint_dir=args.checkpoint_dir,
        n_splits=args.splits,
        augment=not args.no_augment,
    )
    print(format_results(metrics))
    print(f"\nmetrics written to {Path(args.out_dir) / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
