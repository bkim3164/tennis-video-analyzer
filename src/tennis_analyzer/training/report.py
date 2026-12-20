"""Day 14 evaluation report: every experiment's results in one document.

Days 11-13 each wrote their own machine-readable output under ``runs/``
(gitignored). This module reads whatever of those exists and renders a
single, committed Markdown report — ``docs/evaluation.md`` — with:

- a **results table** covering every model trained so far (logistic
  baseline, BiGRU, BiGRU + augmentation, tuned BiGRU), each with a 95%
  **Wilson confidence interval** on held-out test accuracy;
- the **final-model choice**, made by *validation* accuracy only. Picking
  the row with the best test number would quietly turn the test set into a
  second validation set, so the selection rule is fixed in code here and
  the test column is only ever read, never optimized;
- the **milestone verdict** against the plan's >85% target, reported for
  both the point estimate and the CI lower bound (a few hundred test clips
  give an interval several points wide — "86%" alone overstates certainty);
- **learning curves**, a **test-accuracy comparison** and a row-normalized
  **confusion matrix**, plotted from the persisted per-epoch histories and
  Day 13's ``analysis.json`` (no TensorBoard event-file parsing needed);
- per-class and skill-group breakdowns, the sweep table, limitations, and
  the exact commands that regenerate each input.

Missing inputs are not errors: their sections render as "pending" with the
command that produces them, so the report is always buildable and shows at
a glance which experiments still need running.

Everything is torch-free; matplotlib is imported lazily, only when figures
are requested.

Usage (after the Day 11-13 experiments have written their outputs)::

    python -m tennis_analyzer.training.report --runs-dir runs --out docs/evaluation.md
"""

import argparse
import json
import math
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from tennis_analyzer.training.error_analysis import (
    ClassMetrics,
    format_class_metrics,
    format_confusion_matrix,
)

#: The plan's Week-2 milestone: held-out stroke-classification accuracy.
TARGET_ACCURACY: float = 0.85

#: z-score for a two-sided 95% interval.
Z_95: float = 1.959964

#: Where each upstream experiment writes its output, relative to ``runs/``.
ARTIFACT_PATHS: dict[str, str] = {
    "baseline_vs_bigru": "day11_baseline_vs_bigru/metrics.json",
    "augmentation": "day12_augmentation/metrics.json",
    "error_analysis": "day13_error_analysis/analysis.json",
    "sweep": "day13_sweep/sweep.json",
}

#: Artifacts written by training runs, whose ``folds`` hold clip counts.
TRAINING_ARTIFACTS: tuple[str, ...] = ("baseline_vs_bigru", "augmentation", "sweep")

#: The command that regenerates each artifact (quoted when one is missing).
REPRODUCE_COMMANDS: dict[str, str] = {
    "baseline_vs_bigru": "python -m tennis_analyzer.training.experiment",
    "augmentation": "python -m tennis_analyzer.training.augmentation_experiment",
    "error_analysis": "python -m tennis_analyzer.training.error_analysis",
    "sweep": "python -m tennis_analyzer.training.sweep",
}

#: Fixed model -> colour mapping (categorical slots in fixed order), so a
#: model keeps its colour across every figure regardless of which runs exist.
MODEL_COLORS: dict[str, str] = {
    "Logistic baseline": "#257de0",
    "BiGRU": "#f47230",
    "BiGRU + augmentation": "#00b894",
    "BiGRU (tuned)": "#f2a600",
}

#: Text/axis inks for figures (text never wears a series colour).
_TEXT_PRIMARY = "#191919"
_TEXT_SECONDARY = "#666666"
_GRID = "#e6e6e6"


@dataclass(frozen=True)
class ModelResult:
    """One trained model's headline numbers, normalized across experiments.

    Attributes:
        name: Display name (a key of :data:`MODEL_COLORS`).
        source: Artifact key the numbers came from.
        val_accuracy: Accuracy on the validation actors.
        test_accuracy: Accuracy on the held-out test actors.
        test_loss: Cross-entropy on the test actors.
        n_test: Number of test clips (for the confidence interval).
        epochs_trained: Epochs before early stopping.
        is_neural: Whether this is a deployable BiGRU (the baseline is the
            control, never a candidate for the final model).
        history: Per-epoch ``train_loss``/``val_loss``/``val_accuracy``, if
            the experiment persisted it.
        detail: Short note for the table (e.g. the winning sweep trial).
    """

    name: str
    source: str
    val_accuracy: float
    test_accuracy: float
    test_loss: float
    n_test: int
    epochs_trained: int
    is_neural: bool
    history: dict[str, list[float]] | None = None
    detail: str = ""

    @property
    def test_interval(self) -> tuple[float, float]:
        """95% Wilson interval on test accuracy."""
        return wilson_interval(self.test_accuracy, self.n_test)


def wilson_interval(accuracy: float, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Preferred over the textbook normal ("Wald") interval because it stays
    inside [0, 1] and keeps sensible coverage near 0% or 100% accuracy,
    exactly where a good classifier on a small test set lives. With
    ``p`` the observed accuracy over ``n`` trials::

        centre = (p + z²/2n) / (1 + z²/n)
        half   = z * sqrt(p(1-p)/n + z²/4n²) / (1 + z²/n)

    Args:
        accuracy: Observed proportion correct, in [0, 1].
        n: Number of test examples.
        z: Normal quantile (1.96 for 95%).

    Returns:
        ``(low, high)``; ``(0.0, 1.0)`` when ``n == 0`` (no information).

    Raises:
        ValueError: If ``accuracy`` is outside [0, 1] or ``n`` is negative.
    """
    if not 0.0 <= accuracy <= 1.0:
        raise ValueError(f"accuracy must be in [0, 1], got {accuracy}")
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if n == 0:
        return 0.0, 1.0
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (accuracy + z2 / (2 * n)) / denom
    half = z * math.sqrt(accuracy * (1 - accuracy) / n + z2 / (4 * n * n)) / denom
    # Clamp float noise at the edges (e.g. 1.0000000000000002).
    return max(0.0, centre - half), min(1.0, centre + half)


def load_artifacts(runs_dir: Path | str) -> dict[str, dict[str, Any] | None]:
    """Read every upstream experiment output that exists.

    Args:
        runs_dir: The ``runs/`` directory the experiments wrote into.

    Returns:
        Mapping from each :data:`ARTIFACT_PATHS` key to its parsed JSON, or
        ``None`` if that experiment hasn't been run.

    Raises:
        ValueError: If a file exists but isn't valid JSON (a truncated run
            should fail loudly, not silently render as "pending").
    """
    runs_dir = Path(runs_dir)
    artifacts: dict[str, dict[str, Any] | None] = {}
    for key, relative in ARTIFACT_PATHS.items():
        path = runs_dir / relative
        if not path.exists():
            artifacts[key] = None
            continue
        try:
            artifacts[key] = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    return artifacts


def _result_from_arm(
    name: str, source: str, arm: dict[str, Any], n_test: int, *, is_neural: bool
) -> ModelResult:
    """Build a :class:`ModelResult` from one experiment arm's metrics."""
    return ModelResult(
        name=name,
        source=source,
        val_accuracy=float(arm["val_accuracy"]),
        test_accuracy=float(arm["test_accuracy"]),
        test_loss=float(arm["test_loss"]),
        n_test=n_test,
        epochs_trained=int(arm["epochs_trained"]),
        is_neural=is_neural,
        history=arm.get("history"),
    )


def collect_results(artifacts: dict[str, dict[str, Any] | None]) -> list[ModelResult]:
    """Normalize every experiment's numbers into one list of results.

    Order is simplest-first (baseline, BiGRU, augmented, tuned); that order
    also breaks validation-accuracy ties in :func:`select_final_model`, so
    a tie goes to the simpler model.

    Day 12's *plain* arm retrains Day 11's exact configuration on the same
    folds and seed, so it is only used as the "BiGRU" row when Day 11's
    output is missing — listing both would duplicate one model.

    Args:
        artifacts: Output of :func:`load_artifacts`.

    Returns:
        Results for every model whose experiment has been run.
    """
    results: list[ModelResult] = []
    day11 = artifacts.get("baseline_vs_bigru")
    day12 = artifacts.get("augmentation")
    sweep = artifacts.get("sweep")

    if day11 is not None:
        n_test = int(day11["folds"]["test"])
        results.append(
            _result_from_arm(
                "Logistic baseline", "baseline_vs_bigru", day11["baseline"], n_test, is_neural=False
            )
        )
        results.append(
            _result_from_arm("BiGRU", "baseline_vs_bigru", day11["bigru"], n_test, is_neural=True)
        )
    if day12 is not None:
        n_test = int(day12["folds"]["test"])
        if day11 is None:
            results.append(
                _result_from_arm("BiGRU", "augmentation", day12["plain"], n_test, is_neural=True)
            )
        results.append(
            _result_from_arm(
                "BiGRU + augmentation", "augmentation", day12["augmented"], n_test, is_neural=True
            )
        )
    if sweep is not None:
        best = sweep["best"]
        tuned = _result_from_arm(
            "BiGRU (tuned)", "sweep", best, int(sweep["folds"]["test"]), is_neural=True
        )
        # Sweep trials don't persist curves; record which trial won instead.
        results.append(replace(tuned, detail=f"trial `{best['trial']}`", history=None))
    return results


def select_final_model(results: list[ModelResult]) -> ModelResult | None:
    """Pick the model the report stands behind — by validation accuracy only.

    Rule (fixed in advance): among the neural models, highest validation
    accuracy; ties go to the earlier, simpler model. Test accuracy is never
    consulted, so the reported test number stays an unbiased estimate.

    Args:
        results: Output of :func:`collect_results`.

    Returns:
        The selected result, or ``None`` if no neural model has been trained.
    """
    candidates = [r for r in results if r.is_neural]
    if not candidates:
        return None
    # max() keeps the first maximal element, so list order breaks ties.
    return max(candidates, key=lambda r: r.val_accuracy)


def milestone_verdict(result: ModelResult | None, target: float = TARGET_ACCURACY) -> str:
    """Summarize the >85% milestone in one honest sentence.

    Args:
        result: The selected final model, or ``None``.
        target: Accuracy threshold from the plan.

    Returns:
        A Markdown sentence starting with a status word (**PENDING**,
        **MET**, or **NOT MET**).
    """
    if result is None:
        return (
            f"**PENDING** — no trained model yet; the target is >{target:.0%} "
            "test accuracy on held-out players."
        )
    low, high = result.test_interval
    acc = result.test_accuracy
    span = f"{acc:.1%} test accuracy (95% CI {low:.1%}–{high:.1%}, n={result.n_test})"
    if acc > target and low > target:
        return f"**MET** — {result.name}: {span}; even the CI lower bound clears {target:.0%}."
    if acc > target:
        return (
            f"**MET** (point estimate) — {result.name}: {span}. The interval still dips "
            f"below {target:.0%}, so a larger test set could move this either way."
        )
    return f"**NOT MET** — {result.name}: {span}, short of the {target:.0%} target."


def format_results_table(results: list[ModelResult], final: ModelResult | None) -> str:
    """Render every model's numbers as a Markdown table.

    Args:
        results: Output of :func:`collect_results`.
        final: The selected model (marked with ★), or ``None``.

    Returns:
        The table.
    """
    rows = [
        "| model | val acc | test acc | test 95% CI | test loss | epochs | notes |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        low, high = r.test_interval
        marker = " ★" if final is not None and r is final else ""
        rows.append(
            f"| {r.name}{marker} | {r.val_accuracy:.1%} | {r.test_accuracy:.1%} "
            f"| {low:.1%}–{high:.1%} | {r.test_loss:.4f} | {r.epochs_trained} | {r.detail} |"
        )
    return "\n".join(rows)


# --------------------------------------------------------------------------
# Figures (matplotlib imported lazily; Agg backend so this runs headless).
# --------------------------------------------------------------------------


def _pyplot() -> Any:
    """Import pyplot with a non-interactive backend and house styling."""
    import matplotlib  # noqa: PLC0415 - optional dependency, imported on demand

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    plt.rcParams.update(
        {
            "axes.edgecolor": _GRID,
            "axes.labelcolor": _TEXT_SECONDARY,
            "axes.titlecolor": _TEXT_PRIMARY,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": _TEXT_SECONDARY,
            "ytick.color": _TEXT_SECONDARY,
            "axes.grid": True,
            "grid.color": _GRID,
            "grid.linewidth": 0.8,
            "font.size": 10,
            "legend.frameon": False,
        }
    )
    return plt


def plot_learning_curves(results: list[ModelResult], path: Path | str) -> bool:
    """Plot loss and validation-accuracy curves for every model with history.

    Two panels rather than two y-axes: loss (train dashed, val solid) on the
    left, validation accuracy with the target line on the right.

    Args:
        results: Output of :func:`collect_results`.
        path: PNG destination.

    Returns:
        ``True`` if a figure was written, ``False`` if no model has history.
    """
    with_history = [r for r in results if r.history and r.history.get("val_loss")]
    if not with_history:
        return False
    plt = _pyplot()
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(10, 3.8))
    for r in with_history:
        color = MODEL_COLORS.get(r.name, _TEXT_SECONDARY)
        epochs = np.arange(1, len(r.history["val_loss"]) + 1)
        ax_loss.plot(epochs, r.history["val_loss"], color=color, lw=2, label=f"{r.name} (val)")
        if r.history.get("train_loss"):
            ax_loss.plot(
                epochs, r.history["train_loss"], color=color, lw=2, ls="--", alpha=0.7,
                label=f"{r.name} (train)",
            )  # fmt: skip
        ax_acc.plot(epochs, r.history["val_accuracy"], color=color, lw=2, label=r.name)
    from matplotlib.ticker import MaxNLocator  # noqa: PLC0415

    for ax in (ax_loss, ax_acc):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))  # epochs are whole numbers
    ax_loss.set(title="Cross-entropy loss", xlabel="epoch", ylabel="loss")
    ax_acc.axhline(TARGET_ACCURACY, color=_TEXT_SECONDARY, lw=1, ls=":")
    ax_acc.text(1, TARGET_ACCURACY, f" target {TARGET_ACCURACY:.0%}", va="bottom",
                color=_TEXT_SECONDARY, fontsize=8)  # fmt: skip
    ax_acc.set(title="Validation accuracy", xlabel="epoch", ylabel="accuracy", ylim=(0, 1.02))
    ax_loss.legend(fontsize=8)
    ax_acc.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def plot_accuracy_comparison(
    results: list[ModelResult], final: ModelResult | None, path: Path | str
) -> bool:
    """Horizontal bars of test accuracy with Wilson error bars and the target.

    Args:
        results: Output of :func:`collect_results`.
        final: The selected model (its label gets a ★).
        path: PNG destination.

    Returns:
        ``True`` if a figure was written, ``False`` if there are no results.
    """
    if not results:
        return False
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(7, 0.6 * len(results) + 1.2))
    names = [r.name + (" ★" if r is final else "") for r in results]
    accs = np.array([r.test_accuracy for r in results])
    lows = np.array([r.test_interval[0] for r in results])
    highs = np.array([r.test_interval[1] for r in results])
    y = np.arange(len(results))[::-1]  # first model on top
    colors = [MODEL_COLORS.get(r.name, _TEXT_SECONDARY) for r in results]
    ax.barh(y, accs, height=0.55, color=colors)
    ax.errorbar(accs, y, xerr=[accs - lows, highs - accs], fmt="none",
                ecolor=_TEXT_PRIMARY, elinewidth=1, capsize=3)  # fmt: skip
    for yi, acc in zip(y, accs, strict=True):
        # Value label in text ink (never the series colour), inside the bar's start.
        ax.text(0.01, yi, f"{acc:.1%}", va="center", color=_TEXT_PRIMARY, fontsize=9)
    ax.axvline(TARGET_ACCURACY, color=_TEXT_SECONDARY, lw=1, ls=":")
    ax.set_yticks(y, names)
    ax.set(xlim=(0, 1), xlabel="test accuracy (95% Wilson CI)", title="Held-out test accuracy")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def plot_confusion_matrix(matrix: np.ndarray, names: list[str], path: Path | str) -> None:
    """Row-normalized confusion-matrix heatmap with raw counts annotated.

    Row normalization makes each cell "fraction of this true class", so a
    small class's failure is as visible as a large one's.

    Args:
        matrix: Counts, rows = truth, columns = prediction.
        names: Class names in label order.
        path: PNG destination.
    """
    from matplotlib.colors import LinearSegmentedColormap  # noqa: PLC0415

    plt = _pyplot()
    matrix = np.asarray(matrix, dtype=float)
    support = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, support, out=np.zeros_like(matrix), where=support > 0)
    # Single-hue sequential ramp, light -> dark.
    cmap = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fe", "#84b9f3", "#0f4a96"])
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(normalized, cmap=cmap, vmin=0, vmax=1)
    ax.grid(False)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ink = "white" if normalized[i, j] > 0.55 else _TEXT_PRIMARY
            ax.text(j, i, f"{normalized[i, j]:.0%}\n({int(matrix[i, j])})", ha="center",
                    va="center", color=ink, fontsize=8)  # fmt: skip
    ticks = np.arange(len(names))
    ax.set_xticks(ticks, names, rotation=30, ha="right")
    ax.set_yticks(ticks, names)
    ax.set(xlabel="predicted", ylabel="true", title="Test confusion matrix (row-normalized)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# Report assembly.
# --------------------------------------------------------------------------


def _pending(key: str) -> str:
    """Placeholder paragraph for an experiment that hasn't been run."""
    return f"_Pending — run `{REPRODUCE_COMMANDS[key]}` and rebuild this report._"


def _figure(figures: dict[str, str], key: str, alt: str) -> list[str]:
    """Markdown image line for a figure, if it was produced."""
    return [f"![{alt}]({figures[key]})", ""] if key in figures else []


def render_report(
    artifacts: dict[str, dict[str, Any] | None], figures: dict[str, str] | None = None
) -> str:
    """Assemble the full Markdown evaluation report.

    Args:
        artifacts: Output of :func:`load_artifacts`.
        figures: Mapping of figure key (``curves``, ``comparison``,
            ``confusion``) to a path relative to the report; absent keys
            are simply not embedded.

    Returns:
        The report text.
    """
    figures = figures or {}
    results = collect_results(artifacts)
    final = select_final_model(results)
    analysis = artifacts.get("error_analysis")
    sweep = artifacts.get("sweep")
    # Fold sizes come from a *training* experiment: Day 13's analysis.json
    # also has a "folds" key, but it maps fold -> metrics, not fold -> count.
    source = next((artifacts[k] for k in TRAINING_ARTIFACTS if artifacts.get(k) is not None), None)

    lines = [
        "# StrokeClassifier — evaluation report",
        "",
        "_Generated by `python -m tennis_analyzer.training.report` from the experiment "
        "outputs under `runs/`. Do not edit by hand — rerun the experiments and regenerate._",
        "",
        "## Milestone: >85% stroke-classification accuracy",
        "",
        milestone_verdict(final),
        "",
        "## Setup",
        "",
        "- **Data:** THETIS, 4 classes (flat forehand, one-handed backhand, two-handed "
        "backhand, flat serve); each clip → MediaPipe pose → hip-centred, torso-scaled, "
        "handedness-canonicalized 60-frame window around the detected swing.",
        "- **Split:** player-level — every actor appears in exactly one of train/val/test, "
        "stratified by skill group, so test accuracy measures generalization to *unseen "
        "people*, not memorized ones.",
    ]
    if source is not None:
        folds = source["folds"]
        lines.append(
            f"- **Fold sizes (clips):** train {folds['train']}, val {folds['val']}, "
            f"test {folds['test']}; seed {source['seed']}."
        )
    lines += [
        "- **Model selection:** by validation accuracy only (ties → simpler model). Test "
        "numbers are reported, never used to choose — see "
        "`select_final_model` in `training/report.py`.",
        "- **Uncertainty:** 95% Wilson intervals on test accuracy (binomial over test clips).",
        "",
        "## Results",
        "",
    ]
    if results:
        lines += [format_results_table(results, final), "", "★ = selected final model.", ""]
        lines += _figure(figures, "comparison", "Test accuracy by model")
        by_name = {r.name: r for r in results}
        if "Logistic baseline" in by_name and "BiGRU" in by_name:
            gap = by_name["BiGRU"].test_accuracy - by_name["Logistic baseline"].test_accuracy
            lines += [
                f"Temporal modeling vs. a linear read of flattened keypoints: "
                f"**{gap:+.1%}** test accuracy (BiGRU over logistic baseline).",
                "",
            ]
        if "BiGRU" in by_name and "BiGRU + augmentation" in by_name:
            gap = by_name["BiGRU + augmentation"].test_accuracy - by_name["BiGRU"].test_accuracy
            lines += [f"Augmentation effect on test accuracy: **{gap:+.1%}**.", ""]
    else:
        lines += [_pending("baseline_vs_bigru"), ""]

    lines += ["## Learning curves", ""]
    if "curves" in figures:
        lines += _figure(figures, "curves", "Loss and validation-accuracy curves")
        lines += [
            "Early stopping restores the best-validation-loss epoch; curves run to the "
            "epoch training stopped.",
            "",
        ]
    else:
        lines += [_pending("baseline_vs_bigru"), ""]

    lines += ["## Where it goes wrong", ""]
    if analysis is not None and "test" in analysis["folds"]:
        test = analysis["folds"]["test"]
        names = analysis["classes"]
        lines += _figure(figures, "confusion", "Test confusion matrix")
        lines += [
            f"Error analysis of `{analysis['checkpoint']}` on the test fold "
            f"({test['n_clips']} clips, accuracy {test['accuracy']:.1%}):",
            "",
            format_confusion_matrix(np.asarray(test["confusion_matrix"]), names),
            "",
            format_class_metrics([ClassMetrics(**m) for m in test["class_metrics"]]),
            "",
        ]
        if test["top_confusions"]:
            lines += [
                "Top confusions: "
                + ", ".join(f"{t} → {p} ({c})" for t, p, c in test["top_confusions"])
                + ".",
                "",
            ]
        if test["accuracy_by_skill"]:
            lines += [
                "By skill group: "
                + ", ".join(f"{g} {a:.1%}" for g, a in test["accuracy_by_skill"].items())
                + ".",
                "",
            ]
    else:
        lines += [_pending("error_analysis"), ""]

    lines += ["## Hyperparameter sweep", ""]
    if sweep is not None:
        lines += [
            "| trial | val acc | val loss | best epoch |",
            "|---|---|---|---|",
        ]
        for t in sorted(sweep["trials"], key=lambda r: (-r["val_accuracy"], r["val_loss"])):
            lines.append(
                f"| {t['trial']} | {t['val_accuracy']:.1%} | {t['val_loss']:.4f} "
                f"| {t['best_epoch']} |"
            )
        lines += [
            "",
            f"Winner chosen on validation; evaluated on test once: "
            f"{sweep['best']['test_accuracy']:.1%}.",
            "",
        ]
    else:
        lines += [_pending("sweep"), ""]

    lines += [
        "## Limitations",
        "",
        "- **Lab-to-court domain gap.** THETIS is indoor, 640×480, single player, fixed "
        "camera; accuracy here is an upper bound for broadcast or phone footage until Week 3 "
        "validates on real pro clips.",
        "- **Small test set.** A few hundred clips from a handful of held-out players — read "
        "the CI column, not just the point estimate.",
        "- **Single seed.** One player-level split; a different seed reshuffles which actors "
        "are held out and will move the numbers by a few points.",
        "- **Four classes.** The v1 label space; the remaining THETIS classes (slices, "
        "volleys, kick serves…) are future work.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "python -m tennis_analyzer.data.download          # THETIS videos -> data/",
        "python -m tennis_analyzer.data.preprocess        # pose cache -> data/cache",
        *REPRODUCE_COMMANDS.values(),
        "python -m tennis_analyzer.training.report        # this file",
        "```",
        "",
    ]
    return "\n".join(lines)


def build_report(
    runs_dir: Path | str,
    out_path: Path | str,
    figures_dir: Path | str | None = None,
) -> str:
    """Load artifacts, draw figures, and write the Markdown report.

    Args:
        runs_dir: Directory the experiments wrote into.
        out_path: Markdown destination (e.g. ``docs/evaluation.md``).
        figures_dir: Where PNGs go; ``None`` skips figures entirely.

    Returns:
        The report text that was written.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    artifacts = load_artifacts(runs_dir)
    figures: dict[str, str] = {}

    if figures_dir is not None:
        figures_dir = Path(figures_dir)
        figures_dir.mkdir(parents=True, exist_ok=True)
        results = collect_results(artifacts)
        final = select_final_model(results)

        def rel(path: Path) -> str:
            # Links must resolve from the report's own directory (GitHub renders them so).
            return Path(os.path.relpath(path, out_path.parent)).as_posix()

        curves = figures_dir / "learning_curves.png"
        if plot_learning_curves(results, curves):
            figures["curves"] = rel(curves)
        comparison = figures_dir / "test_accuracy.png"
        if plot_accuracy_comparison(results, final, comparison):
            figures["comparison"] = rel(comparison)
        analysis = artifacts.get("error_analysis")
        if analysis is not None and "test" in analysis["folds"]:
            confusion = figures_dir / "confusion_matrix.png"
            plot_confusion_matrix(
                np.asarray(analysis["folds"]["test"]["confusion_matrix"]),
                analysis["classes"],
                confusion,
            )
            figures["confusion"] = rel(confusion)

    text = render_report(artifacts, figures)
    out_path.write_text(text)
    return text


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: regenerate ``docs/evaluation.md``.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description="Build the StrokeClassifier evaluation report.")
    parser.add_argument("--runs-dir", default="runs", help="experiment output directory")
    parser.add_argument("--out", default="docs/evaluation.md", help="Markdown destination")
    parser.add_argument("--figures-dir", default="docs/figures", help="PNG destination")
    parser.add_argument("--no-figures", action="store_true", help="skip matplotlib figures")
    args = parser.parse_args(argv)

    text = build_report(
        args.runs_dir, args.out, figures_dir=None if args.no_figures else args.figures_dir
    )
    verdict = next(line for line in text.splitlines() if line.startswith("**"))
    print(verdict)
    print(f"report written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
