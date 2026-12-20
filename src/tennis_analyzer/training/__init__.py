"""Training: config-driven loop, evaluation, checkpoints, baselines.

Torch-dependent symbols (the neural loop) are re-exported lazily via PEP
562 so that torch-free modules — notably the NumPy logistic baseline — can
be imported in environments without torch installed. ``from
tennis_analyzer.training import train`` still works exactly as before; the
torch import simply happens at attribute access instead of package import.
"""

from typing import Any

from tennis_analyzer.training.baseline import (
    BaselineConfig,
    LogisticBaseline,
    load_baseline_config,
)
from tennis_analyzer.training.error_analysis import (
    ClassMetrics,
    ClipPrediction,
    analyze_fold,
    collect_predictions,
    confusion_matrix,
    macro_f1,
    per_class_metrics,
    run_error_analysis,
    top_confusions,
    worst_errors,
)
from tennis_analyzer.training.report import (
    ModelResult,
    build_report,
    milestone_verdict,
    select_final_model,
    wilson_interval,
)
from tennis_analyzer.training.sweep import iter_grid, load_sweep_grid, run_sweep

#: Symbols that live in :mod:`tennis_analyzer.training.loop` (needs torch).
_LOOP_EXPORTS: frozenset[str] = frozenset(
    {
        "TrainingConfig",
        "evaluate",
        "load_checkpoint",
        "load_training_config",
        "save_checkpoint",
        "seed_everything",
        "train",
    }
)

__all__ = [
    "BaselineConfig",
    "ClassMetrics",
    "ClipPrediction",
    "LogisticBaseline",
    "ModelResult",
    "TrainingConfig",
    "analyze_fold",
    "build_report",
    "collect_predictions",
    "confusion_matrix",
    "evaluate",
    "iter_grid",
    "load_baseline_config",
    "load_checkpoint",
    "load_sweep_grid",
    "load_training_config",
    "macro_f1",
    "milestone_verdict",
    "per_class_metrics",
    "run_error_analysis",
    "run_sweep",
    "save_checkpoint",
    "seed_everything",
    "select_final_model",
    "top_confusions",
    "train",
    "wilson_interval",
    "worst_errors",
]


def __getattr__(name: str) -> Any:
    """Resolve loop exports on first access (PEP 562 lazy import).

    Args:
        name: Attribute being looked up on the package.

    Returns:
        The requested symbol from :mod:`tennis_analyzer.training.loop`.

    Raises:
        AttributeError: If the name is not a known export.
    """
    if name in _LOOP_EXPORTS:
        from tennis_analyzer.training import loop  # noqa: PLC0415 - lazy torch import

        return getattr(loop, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
