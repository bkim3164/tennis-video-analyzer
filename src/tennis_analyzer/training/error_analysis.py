"""Day 13 error analysis: where the classifier is wrong, and why.

Aggregate accuracy is the least interesting number a classifier produces.
This module turns a trained checkpoint into the artifacts that actually
drive the next iteration:

- a **confusion matrix** (rows = truth, columns = prediction), which says
  *which* strokes get swapped — forehand/backhand confusion would mean the
  model is broken, backhand/two-handed-backhand confusion is expected and
  arguably a labeling technicality;
- **per-class precision/recall/F1**, because with unequal class support a
  single accuracy hides a class the model has effectively given up on;
- **per-clip predictions** with the full probability vector, so the worst
  mistakes can be ranked by *confidence* — a confidently wrong clip is far
  more diagnostic than a 0.26-vs-0.25 coin flip;
- a **misclassified CSV** listing the source ``.avi`` for each error, which
  is the "watch the misclassified clips" step: sort by confidence, open the
  top few, and see whether the model is wrong or the segmentation was;
- **skill-group and per-actor breakdowns**, the leakage check — if accuracy
  is wildly uneven across held-out actors, the model is keyed on body shape
  or court position rather than technique.

Everything except prediction collection is plain NumPy, so the metric math
is importable and testable without torch.

Usage (after training has written a checkpoint)::

    python -m tennis_analyzer.training.error_analysis --cache-dir data/cache
"""

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from tennis_analyzer.data.thetis import V1_CLASSES, StrokeClass, clip_path, parse_clip_name

if TYPE_CHECKING:  # pragma: no cover - typing only, keeps torch import lazy
    from tennis_analyzer.data.dataset import StrokeWindowDataset
    from tennis_analyzer.models.stroke_classifier import StrokeClassifier

#: Default config file, relative to the repo root.
DEFAULT_CONFIG: str = "configs/stroke_classifier.yaml"

#: Default output directory for this analysis' artifacts.
DEFAULT_OUT_DIR: str = "runs/day13_error_analysis"

#: Columns of the misclassified-clips CSV, in order.
MISCLASSIFIED_COLUMNS: tuple[str, ...] = (
    "clip_id",
    "actor",
    "skill",
    "true_class",
    "predicted_class",
    "confidence",
    "true_probability",
    "margin",
    "video_path",
)


@dataclass(frozen=True)
class ClipPrediction:
    """One clip's prediction, keeping enough identity to go back to the video.

    Attributes:
        clip_id: Cache/video identifier (e.g. ``p10_foreflat_s2``).
        actor: Subject index the clip belongs to.
        is_expert: Whether the actor is in THETIS's expert group.
        true_index: Ground-truth class index.
        predicted_index: Argmax class index.
        probabilities: Softmax probabilities over all classes.
    """

    clip_id: str
    actor: int
    is_expert: bool
    true_index: int
    predicted_index: int
    probabilities: tuple[float, ...]

    @property
    def correct(self) -> bool:
        """Whether the argmax matched the label."""
        return self.true_index == self.predicted_index

    @property
    def confidence(self) -> float:
        """Probability assigned to the predicted class."""
        return self.probabilities[self.predicted_index]

    @property
    def true_probability(self) -> float:
        """Probability assigned to the *correct* class."""
        return self.probabilities[self.true_index]

    @property
    def margin(self) -> float:
        """How far the prediction beat the truth (0.0 when correct).

        Ranking errors by this rather than raw confidence separates "the
        model is confidently wrong" from "the model nearly had it".
        """
        return 0.0 if self.correct else self.confidence - self.true_probability


@dataclass(frozen=True)
class ClassMetrics:
    """Precision/recall/F1 for a single class.

    Attributes:
        name: Class name.
        support: Number of clips whose ground truth is this class.
        precision: TP / (TP + FP); 0.0 when the class is never predicted.
        recall: TP / (TP + FN); 0.0 when the class has no support.
        f1: Harmonic mean of precision and recall.
    """

    name: str
    support: int
    precision: float
    recall: float
    f1: float


def class_names(classes: tuple[StrokeClass, ...] = V1_CLASSES) -> list[str]:
    """Return class names in label-index order.

    Args:
        classes: The label space (must match training's ordering).

    Returns:
        Names indexed by class label.
    """
    return [str(stroke) for stroke in classes]


def confusion_matrix(predictions: list[ClipPrediction], n_classes: int) -> np.ndarray:
    """Count predictions per (true, predicted) pair.

    Args:
        predictions: Per-clip predictions.
        n_classes: Size of the label space.

    Returns:
        ``(n_classes, n_classes)`` int array; rows are ground truth,
        columns are predictions, so row sums are class support.
    """
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    for prediction in predictions:
        matrix[prediction.true_index, prediction.predicted_index] += 1
    return matrix


def accuracy(predictions: list[ClipPrediction]) -> float:
    """Fraction of clips predicted correctly.

    Args:
        predictions: Per-clip predictions.

    Returns:
        Accuracy in ``[0, 1]``; 0.0 for an empty list.
    """
    if not predictions:
        return 0.0
    return sum(p.correct for p in predictions) / len(predictions)


def per_class_metrics(matrix: np.ndarray, names: list[str]) -> list[ClassMetrics]:
    """Derive precision/recall/F1 per class from a confusion matrix.

    Zero denominators yield 0.0 rather than NaN: a class that is never
    predicted has 0 precision by convention, and reporting NaN in a table
    that gets read at a glance invites misreading.

    Args:
        matrix: Output of :func:`confusion_matrix`.
        names: Class names in label order.

    Returns:
        One :class:`ClassMetrics` per class, in label order.

    Raises:
        ValueError: If the matrix and names disagree on class count.
    """
    if matrix.shape != (len(names), len(names)):
        raise ValueError(f"matrix {matrix.shape} does not match {len(names)} class names")
    metrics = []
    for i, name in enumerate(names):
        true_positive = int(matrix[i, i])
        predicted = int(matrix[:, i].sum())
        support = int(matrix[i, :].sum())
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / support if support else 0.0
        denominator = precision + recall
        f1 = 2 * precision * recall / denominator if denominator else 0.0
        metrics.append(ClassMetrics(name, support, precision, recall, f1))
    return metrics


def macro_f1(metrics: list[ClassMetrics]) -> float:
    """Average F1 across classes, ignoring class support.

    The metric to watch when one class is rare: it drops as soon as any
    single class is being ignored, which overall accuracy will not.

    Args:
        metrics: Per-class metrics.

    Returns:
        Unweighted mean F1; 0.0 for an empty list.
    """
    if not metrics:
        return 0.0
    return float(np.mean([m.f1 for m in metrics]))


def top_confusions(matrix: np.ndarray, names: list[str], k: int = 5) -> list[tuple[str, str, int]]:
    """Rank the most frequent off-diagonal (true, predicted) pairs.

    Args:
        matrix: Output of :func:`confusion_matrix`.
        names: Class names in label order.
        k: Maximum number of pairs to return.

    Returns:
        Up to ``k`` tuples of ``(true_name, predicted_name, count)`` sorted
        by count descending, then by class order for stable output. Pairs
        with zero count are omitted.
    """
    pairs = [
        (names[i], names[j], int(matrix[i, j]))
        for i in range(len(names))
        for j in range(len(names))
        if i != j and matrix[i, j] > 0
    ]
    pairs.sort(key=lambda pair: -pair[2])
    return pairs[:k]


def worst_errors(predictions: list[ClipPrediction], k: int = 10) -> list[ClipPrediction]:
    """Return the most confidently wrong clips — the ones worth watching.

    Args:
        predictions: Per-clip predictions.
        k: Maximum number of clips to return.

    Returns:
        Up to ``k`` misclassified predictions sorted by :attr:`margin`
        descending (ties broken by ``clip_id`` for deterministic output).
    """
    errors = [p for p in predictions if not p.correct]
    errors.sort(key=lambda p: (-p.margin, p.clip_id))
    return errors[:k]


def accuracy_by_actor(predictions: list[ClipPrediction]) -> dict[int, float]:
    """Break accuracy down per held-out subject.

    A wide spread here is the tell for subject-specific overfitting or a
    tracking failure concentrated on one person (baggy clothing, unusual
    court position); a flat profile is evidence the model learned technique.

    Args:
        predictions: Per-clip predictions.

    Returns:
        Mapping of actor index to accuracy, sorted by actor.
    """
    buckets: dict[int, list[bool]] = defaultdict(list)
    for prediction in predictions:
        buckets[prediction.actor].append(prediction.correct)
    return {actor: float(np.mean(hits)) for actor, hits in sorted(buckets.items())}


def accuracy_by_skill(predictions: list[ClipPrediction]) -> dict[str, float]:
    """Break accuracy down by THETIS skill group.

    Beginners' strokes are more variable, so the classifier is expected to
    do worse on them; a *large* gap is worth knowing before the ExpertScorer
    (Day 15) trains on the very same distinction.

    Args:
        predictions: Per-clip predictions.

    Returns:
        Mapping ``{"beginner": acc, "expert": acc}`` (absent groups omitted).
    """
    buckets: dict[str, list[bool]] = defaultdict(list)
    for prediction in predictions:
        buckets["expert" if prediction.is_expert else "beginner"].append(prediction.correct)
    return {group: float(np.mean(hits)) for group, hits in sorted(buckets.items())}


def source_video_path(clip_id: str, thetis_root: Path | str | None) -> str:
    """Resolve a clip id back to its THETIS ``.avi``.

    Args:
        clip_id: Cache identifier (e.g. ``p10_foreflat_s2``).
        thetis_root: THETIS checkout directory; ``None`` returns "".

    Returns:
        Path to the source clip as a string, or "" when no root was given
        or the id doesn't parse as a THETIS name.
    """
    if thetis_root is None:
        return ""
    try:
        clip = parse_clip_name(f"{clip_id}.avi")
    except ValueError:
        return ""
    return str(clip_path(thetis_root, clip))


def write_misclassified_csv(
    predictions: list[ClipPrediction],
    path: Path | str,
    names: list[str],
    thetis_root: Path | str | None = None,
) -> Path:
    """Write every misclassified clip to CSV, worst first.

    The ``video_path`` column is the point of this file: it makes "watch
    the failures" a matter of opening the top rows in a video player.

    Args:
        predictions: Per-clip predictions for one fold.
        path: Destination CSV path (parent directories created).
        names: Class names in label order.
        thetis_root: THETIS checkout, for resolving source clips.

    Returns:
        The path written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(MISCLASSIFIED_COLUMNS)
        for p in worst_errors(predictions, k=len(predictions)):
            writer.writerow(
                [
                    p.clip_id,
                    p.actor,
                    "expert" if p.is_expert else "beginner",
                    names[p.true_index],
                    names[p.predicted_index],
                    f"{p.confidence:.4f}",
                    f"{p.true_probability:.4f}",
                    f"{p.margin:.4f}",
                    source_video_path(p.clip_id, thetis_root),
                ]
            )
    return path


def format_confusion_matrix(matrix: np.ndarray, names: list[str]) -> str:
    """Render a confusion matrix as a Markdown table.

    Args:
        matrix: Output of :func:`confusion_matrix`.
        names: Class names in label order.

    Returns:
        A table with truth down the rows and predictions across the columns.
    """
    header = "| true \\ pred | " + " | ".join(names) + " | recall |"
    rows = [header, "|" + "---|" * (len(names) + 2)]
    for i, name in enumerate(names):
        support = int(matrix[i, :].sum())
        recall = matrix[i, i] / support if support else 0.0
        counts = " | ".join(str(int(c)) for c in matrix[i])
        rows.append(f"| **{name}** | {counts} | {recall:.1%} |")
    return "\n".join(rows)


def format_class_metrics(metrics: list[ClassMetrics]) -> str:
    """Render per-class precision/recall/F1 as a Markdown table.

    Args:
        metrics: Output of :func:`per_class_metrics`.

    Returns:
        A table ready for the console or the Day 14 report.
    """
    rows = ["| class | support | precision | recall | F1 |", "|---|---|---|---|---|"]
    for m in metrics:
        rows.append(f"| {m.name} | {m.support} | {m.precision:.1%} | {m.recall:.1%} | {m.f1:.3f} |")
    total = sum(m.support for m in metrics)
    rows.append(f"| **macro avg** | {total} | | | {macro_f1(metrics):.3f} |")
    return "\n".join(rows)


def format_report(analysis: dict[str, Any]) -> str:
    """Render the whole analysis as a Markdown report.

    Args:
        analysis: Output of :func:`run_error_analysis`.

    Returns:
        A Markdown document covering every analyzed fold.
    """
    names = analysis["classes"]
    sections = [
        "# Error analysis - StrokeClassifier",
        "",
        f"Checkpoint: `{analysis['checkpoint']}` (best epoch {analysis['best_epoch']}), "
        f"cache `{analysis['cache_dir']}`, player-level split seed {analysis['seed']}.",
    ]
    for fold, result in analysis["folds"].items():
        matrix = np.asarray(result["confusion_matrix"])
        metrics = [ClassMetrics(**m) for m in result["class_metrics"]]
        sections += [
            "",
            f"## {fold} fold - {result['n_clips']} clips, "
            f"accuracy {result['accuracy']:.1%}, macro F1 {result['macro_f1']:.3f}",
            "",
            format_confusion_matrix(matrix, names),
            "",
            format_class_metrics(metrics),
            "",
            "Top confusions: "
            + (
                ", ".join(f"{t} -> {p} ({c})" for t, p, c in result["top_confusions"])
                or "none - no errors"
            ),
            "",
            "Accuracy by skill group: "
            + ", ".join(f"{g} {a:.1%}" for g, a in result["accuracy_by_skill"].items()),
            "",
            "Per-actor accuracy: "
            + ", ".join(f"p{a} {acc:.0%}" for a, acc in result["accuracy_by_actor"].items()),
        ]
        if result["worst_errors"]:
            sections += ["", "Most confident mistakes (watch these first):", ""]
            sections.append("| clip | true | predicted | confidence | margin |")
            sections.append("|---|---|---|---|---|")
            for e in result["worst_errors"]:
                sections.append(
                    f"| `{e['clip_id']}` | {e['true_class']} | {e['predicted_class']} "
                    f"| {e['confidence']:.1%} | {e['margin']:.2f} |"
                )
    return "\n".join(sections) + "\n"


def collect_predictions(
    model: "StrokeClassifier",
    dataset: "StrokeWindowDataset",
    batch_size: int = 64,
) -> list[ClipPrediction]:
    """Run a fold through a model, keeping each clip's identity and softmax.

    Args:
        model: Trained classifier (set to eval mode here).
        dataset: A fold of cached windows; its ``rows`` supply clip identity.
        batch_size: Evaluation batch size.

    Returns:
        One :class:`ClipPrediction` per clip, in dataset order.
    """
    import torch  # noqa: PLC0415 - lazy so the metric math imports torch-free
    from torch.utils.data import DataLoader  # noqa: PLC0415

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model.eval()
    probabilities: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            logits = model(batch["keypoints"])
            probabilities.append(torch.softmax(logits, dim=1).numpy())
    probability_rows = np.concatenate(probabilities) if probabilities else np.empty((0, 0))

    predictions = []
    for row, probs in zip(dataset.rows, probability_rows, strict=True):
        predictions.append(
            ClipPrediction(
                clip_id=row["clip_id"],
                actor=int(row["actor"]),
                is_expert=row["is_expert"] == "True",
                true_index=dataset.labels[StrokeClass(row["stroke"])],
                predicted_index=int(np.argmax(probs)),
                probabilities=tuple(float(p) for p in probs),
            )
        )
    return predictions


def analyze_fold(
    predictions: list[ClipPrediction], names: list[str], n_worst: int = 10
) -> dict[str, Any]:
    """Summarize one fold's predictions into a JSON-serializable mapping.

    Args:
        predictions: Per-clip predictions for the fold.
        names: Class names in label order.
        n_worst: How many confident mistakes to keep in the summary.

    Returns:
        Confusion matrix, per-class metrics and the breakdowns, all as
        plain Python types.
    """
    matrix = confusion_matrix(predictions, len(names))
    metrics = per_class_metrics(matrix, names)
    return {
        "n_clips": len(predictions),
        "accuracy": accuracy(predictions),
        "macro_f1": macro_f1(metrics),
        "confusion_matrix": matrix.tolist(),
        "class_metrics": [vars(m) for m in metrics],
        "top_confusions": [list(pair) for pair in top_confusions(matrix, names)],
        "accuracy_by_skill": accuracy_by_skill(predictions),
        "accuracy_by_actor": {str(a): acc for a, acc in accuracy_by_actor(predictions).items()},
        "worst_errors": [
            {
                "clip_id": e.clip_id,
                "actor": e.actor,
                "skill": "expert" if e.is_expert else "beginner",
                "true_class": names[e.true_index],
                "predicted_class": names[e.predicted_index],
                "confidence": e.confidence,
                "true_probability": e.true_probability,
                "margin": e.margin,
            }
            for e in worst_errors(predictions, n_worst)
        ],
    }


def run_error_analysis(
    cache_dir: Path | str,
    checkpoint_path: Path | str = "models/stroke_classifier.pt",
    config_path: Path | str = DEFAULT_CONFIG,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    folds: tuple[str, ...] = ("val", "test"),
    thetis_root: Path | str | None = None,
) -> dict[str, Any]:
    """Analyze a trained checkpoint on held-out folds and write the artifacts.

    Writes ``analysis.json``, ``report.md`` and one
    ``misclassified_<fold>.csv`` per fold into ``out_dir``.

    Args:
        cache_dir: Preprocessed keypoint cache (with ``index.csv``).
        checkpoint_path: Checkpoint written by the training loop.
        config_path: YAML config (its ``training.seed`` reproduces the folds).
        out_dir: Where the artifacts are written.
        folds: Which folds to analyze; ``train`` is allowed but only
            interesting as a memorization check.
        thetis_root: THETIS checkout, so the CSVs point at watchable videos.

    Returns:
        The analysis mapping that was written to ``analysis.json``.
    """
    # Lazy: importing the dataset/loop modules pulls in torch.
    from tennis_analyzer.data.dataset import make_datasets  # noqa: PLC0415
    from tennis_analyzer.training.loop import (  # noqa: PLC0415
        load_checkpoint,
        load_training_config,
    )

    training_config = load_training_config(config_path)
    model, meta = load_checkpoint(checkpoint_path)
    # Same seed as training -> the same actors land in the same folds, so
    # "test" here really is the test set the checkpoint never saw.
    datasets = make_datasets(cache_dir, seed=training_config.seed)
    names = class_names()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    for fold in folds:
        predictions = collect_predictions(model, datasets[fold])
        results[fold] = analyze_fold(predictions, names)
        results[fold]["misclassified_csv"] = str(
            write_misclassified_csv(
                predictions, out_dir / f"misclassified_{fold}.csv", names, thetis_root
            )
        )

    analysis: dict[str, Any] = {
        "cache_dir": str(cache_dir),
        "checkpoint": str(checkpoint_path),
        "config": str(config_path),
        "seed": training_config.seed,
        "best_epoch": int(meta.get("epoch", -1)),
        "classes": names,
        "folds": results,
    }
    (out_dir / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n")
    (out_dir / "report.md").write_text(format_report(analysis))
    return analysis


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: analyze a checkpoint's errors on held-out folds.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description="Error analysis for a trained StrokeClassifier.")
    parser.add_argument("--cache-dir", default="data/cache", help="preprocessed cache")
    parser.add_argument("--checkpoint", default="models/stroke_classifier.pt")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="YAML config path")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="artifact output directory")
    parser.add_argument(
        "--folds",
        nargs="+",
        default=["val", "test"],
        choices=["train", "val", "test"],
        help="folds to analyze",
    )
    parser.add_argument(
        "--thetis-root",
        default="data/thetis",
        help="THETIS checkout, for source-video paths in the CSVs",
    )
    args = parser.parse_args(argv)

    analysis = run_error_analysis(
        args.cache_dir,
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        out_dir=args.out_dir,
        folds=tuple(args.folds),
        thetis_root=args.thetis_root,
    )
    print(format_report(analysis))
    print(f"artifacts written to {Path(args.out_dir)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
