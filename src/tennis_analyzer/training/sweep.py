"""Day 13 tuning: a small, honest hyperparameter sweep.

The "tune" half of error-analysis day. Two rules keep this from becoming
the classic portfolio-project mistake of tuning on the test set:

1. **Every trial is scored on validation only.** The test fold is touched
   exactly once, for the single winning configuration, and that number is
   the one the Day 14 report quotes.
2. **Folds are identical across trials** — same cache, same split seed — so
   the only thing varying is the hyperparameter under test.

The grid lives in the YAML config (``sweep:``) rather than in code, and is
deliberately tiny: with a few hundred training clips, a large search would
just be an elaborate way of overfitting the validation fold. Trials run in
a fixed, deterministic order and each writes its own checkpoint, so a
sweep can be interrupted and its partial results still read.

Usage (after download + preprocess have built the cache)::

    python -m tennis_analyzer.training.sweep --cache-dir data/cache
"""

import argparse
import itertools
import json
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

from tennis_analyzer.data.augment import AugmentConfig, Augmenter, load_augment_config

#: Default config file, relative to the repo root.
DEFAULT_CONFIG: str = "configs/stroke_classifier.yaml"

#: Default output directory for sweep results.
DEFAULT_OUT_DIR: str = "runs/day13_sweep"

#: Sweepable keys belonging to the model config.
MODEL_PARAMS: frozenset[str] = frozenset({"hidden_size", "num_layers", "dropout", "bidirectional"})

#: Sweepable keys belonging to the training config.
TRAINING_PARAMS: frozenset[str] = frozenset(
    {"lr", "weight_decay", "batch_size", "max_epochs", "patience"}
)

#: Refuse to run a grid larger than this without an explicit ``--max-trials``.
DEFAULT_MAX_TRIALS: int = 12


def load_sweep_grid(path: Path | str) -> dict[str, list[Any]]:
    """Load the ``sweep:`` section of a YAML config file.

    Args:
        path: YAML file with a top-level ``sweep`` mapping of parameter
            name to a list of candidate values.

    Returns:
        The grid, with keys sorted for deterministic trial ordering.

    Raises:
        ValueError: If the section is missing, names an unsweepable
            parameter, or maps a parameter to something other than a
            non-empty list.
    """
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text())
    if "sweep" not in raw:
        raise ValueError(f"{path} has no 'sweep' section")
    grid: dict[str, Any] = raw["sweep"]
    unknown = set(grid) - MODEL_PARAMS - TRAINING_PARAMS
    if unknown:
        raise ValueError(f"unsweepable parameters: {sorted(unknown)}")
    for name, values in grid.items():
        if not isinstance(values, list) or not values:
            raise ValueError(f"sweep parameter {name!r} must be a non-empty list, got {values!r}")
    return {name: list(grid[name]) for name in sorted(grid)}


def load_optional_augment_config(path: Path | str) -> AugmentConfig | None:
    """Load the ``augmentation:`` section if the config has one.

    Unlike :func:`~tennis_analyzer.data.augment.load_augment_config`, a
    missing section is not an error here — it just means "sweep without
    augmentation". Malformed sections still fail loudly.

    Args:
        path: YAML config file.

    Returns:
        The parsed config, or ``None`` when the section is absent.
    """
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text())
    if "augmentation" not in raw:
        return None
    return load_augment_config(path)


def iter_grid(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """Expand a parameter grid into the full list of trial overrides.

    Args:
        grid: Mapping of parameter name to candidate values.

    Returns:
        One override dict per combination, in a deterministic order (keys
        sorted, last key varying fastest). An empty grid yields a single
        empty override, i.e. "just train the config as written".
    """
    if not grid:
        return [{}]
    names = sorted(grid)
    return [
        dict(zip(names, values, strict=True))
        for values in itertools.product(*(grid[name] for name in names))
    ]


def split_overrides(overrides: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Route a trial's overrides to the model and training configs.

    Args:
        overrides: One combination from :func:`iter_grid`.

    Returns:
        Tuple of ``(model_overrides, training_overrides)``.
    """
    model = {k: v for k, v in overrides.items() if k in MODEL_PARAMS}
    training = {k: v for k, v in overrides.items() if k in TRAINING_PARAMS}
    return model, training


def trial_name(overrides: dict[str, Any]) -> str:
    """Build a filesystem-safe identifier for a trial.

    Args:
        overrides: One combination from :func:`iter_grid`.

    Returns:
        A name like ``dropout0.5_hidden_size64``; ``"baseline"`` when the
        override set is empty.
    """
    if not overrides:
        return "baseline"
    return "_".join(f"{name}{overrides[name]}" for name in sorted(overrides))


def run_sweep(
    cache_dir: Path | str,
    config_path: Path | str = DEFAULT_CONFIG,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    checkpoint_dir: Path | str | None = None,
    best_checkpoint: Path | str = "models/stroke_classifier_tuned.pt",
    max_trials: int = DEFAULT_MAX_TRIALS,
    augment: bool = True,
) -> dict[str, Any]:
    """Train one model per grid point, select on validation, report on test.

    Args:
        cache_dir: Preprocessed keypoint cache (with ``index.csv``).
        config_path: YAML holding ``model``, ``training`` and ``sweep``.
        out_dir: Where ``sweep.json`` is written; also holds per-trial
            checkpoints unless ``checkpoint_dir`` says otherwise.
        checkpoint_dir: Directory for per-trial checkpoints; defaults to
            ``<out_dir>/checkpoints``.
        best_checkpoint: Where the winning trial's checkpoint is copied.
        max_trials: Refuse to start if the grid exceeds this many trials —
            a guard against a config typo launching an overnight run.
        augment: Apply the config's ``augmentation:`` section to the train
            fold (Day 12's recipe), so the sweep tunes the model that will
            actually ship. Ignored when the config has no such section.

    Returns:
        The results mapping that was written to ``sweep.json``.

    Raises:
        ValueError: If the grid is larger than ``max_trials``.
    """
    # Lazy imports: everything above this line works without torch.
    from dataclasses import replace  # noqa: PLC0415

    from torch.utils.data import DataLoader  # noqa: PLC0415

    from tennis_analyzer.data.dataset import make_datasets  # noqa: PLC0415
    from tennis_analyzer.models.stroke_classifier import (  # noqa: PLC0415
        StrokeClassifier,
        load_model_config,
    )
    from tennis_analyzer.training.loop import (  # noqa: PLC0415
        evaluate,
        load_checkpoint,
        load_training_config,
        train,
    )

    grid = load_sweep_grid(config_path)
    trials = iter_grid(grid)
    if len(trials) > max_trials:
        raise ValueError(
            f"grid expands to {len(trials)} trials, above max_trials={max_trials}; "
            "shrink the sweep section or raise --max-trials"
        )

    base_model_config = load_model_config(config_path)
    base_training_config = load_training_config(config_path)
    out_dir = Path(out_dir)
    checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)

    augment_config = load_optional_augment_config(config_path) if augment else None

    # One split for the whole sweep: trials differ only in hyperparameters.
    datasets = make_datasets(cache_dir, seed=base_training_config.seed)
    val_loader = DataLoader(datasets["val"], batch_size=64)

    results: list[dict[str, Any]] = []
    for overrides in trials:
        model_overrides, training_overrides = split_overrides(overrides)
        model_config = replace(base_model_config, **model_overrides)
        training_config = replace(base_training_config, **training_overrides)
        if augment_config is not None:
            # A fresh, identically seeded Augmenter per trial: sharing one
            # would make trial k's augmentation stream depend on how many
            # draws trials 0..k-1 consumed, breaking the "only the
            # hyperparameter varies" guarantee. Same seed -> same actor folds.
            datasets = make_datasets(
                cache_dir,
                seed=base_training_config.seed,
                augment=Augmenter(augment_config, seed=base_training_config.seed),
            )
        checkpoint = checkpoint_dir / f"{trial_name(overrides)}.pt"
        history = train(
            StrokeClassifier(model_config),
            datasets["train"],
            datasets["val"],
            training_config,
            checkpoint_path=checkpoint,
            log_dir=None,  # a sweep's per-trial curves aren't worth the clutter
        )
        best_model, meta = load_checkpoint(checkpoint)
        val_loss, val_accuracy = evaluate(best_model, val_loader)
        results.append(
            {
                "trial": trial_name(overrides),
                "overrides": overrides,
                "checkpoint": str(checkpoint),
                "epochs_trained": len(history["val_loss"]),
                "best_epoch": int(meta["epoch"]),
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
            }
        )

    # Selection rule, fixed in advance: highest val accuracy, ties broken by
    # lower val loss, then by trial order. Stated here so nobody (including
    # future me) has to guess how the winner was picked.
    best = min(results, key=lambda r: (-r["val_accuracy"], r["val_loss"]))
    best_model, _ = load_checkpoint(best["checkpoint"])
    test_loss, test_accuracy = evaluate(best_model, DataLoader(datasets["test"], batch_size=64))
    best_checkpoint = Path(best_checkpoint)
    best_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(best["checkpoint"], best_checkpoint)

    summary: dict[str, Any] = {
        "cache_dir": str(cache_dir),
        "config": str(config_path),
        "seed": base_training_config.seed,
        "folds": {name: len(ds) for name, ds in datasets.items()},
        "grid": grid,
        "augmentation": None if augment_config is None else asdict(augment_config),
        "trials": results,
        "best": {
            **best,
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
            "checkpoint_copy": str(best_checkpoint),
        },
    }
    (out_dir / "sweep.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def format_sweep(summary: dict[str, Any]) -> str:
    """Render sweep results as a Markdown table, best first.

    Args:
        summary: Output of :func:`run_sweep`.

    Returns:
        A table plus the winner's held-out test score.
    """
    rows = ["| trial | val acc | val loss | best epoch | epochs |", "|---|---|---|---|---|"]
    ranked = sorted(summary["trials"], key=lambda r: (-r["val_accuracy"], r["val_loss"]))
    for r in ranked:
        rows.append(
            f"| {r['trial']} | {r['val_accuracy']:.1%} | {r['val_loss']:.4f} "
            f"| {r['best_epoch']} | {r['epochs_trained']} |"
        )
    best = summary["best"]
    rows.append(
        f"\nSelected `{best['trial']}` on validation; held-out test accuracy "
        f"{best['test_accuracy']:.1%} (loss {best['test_loss']:.4f}). "
        f"Test was evaluated once, for the winner only."
    )
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: run the tuning sweep end to end.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description="Small val-selected hyperparameter sweep.")
    parser.add_argument("--cache-dir", default="data/cache", help="preprocessed cache")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="YAML config path")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="results output directory")
    parser.add_argument("--best-checkpoint", default="models/stroke_classifier_tuned.pt")
    parser.add_argument("--max-trials", type=int, default=DEFAULT_MAX_TRIALS)
    parser.add_argument(
        "--no-augment",
        action="store_true",
        help="ignore the config's augmentation section (sweep the plain model)",
    )
    args = parser.parse_args(argv)

    summary = run_sweep(
        args.cache_dir,
        config_path=args.config,
        out_dir=args.out_dir,
        best_checkpoint=args.best_checkpoint,
        max_trials=args.max_trials,
        augment=not args.no_augment,
    )
    print(format_sweep(summary))
    print(f"\nresults written to {Path(args.out_dir) / 'sweep.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
