"""Training: config-driven loop, evaluation, checkpoints, baselines.

Every public symbol is re-exported lazily via PEP 562. Two reasons:

1. **Optional torch.** The neural loop needs torch, but the NumPy logistic
   baseline, error-analysis metrics and the evaluation report do not. Lazy
   resolution lets those import cleanly in torch-free environments.
2. **Clean ``python -m`` entry points.** Eagerly importing submodules here
   meant ``python -m tennis_analyzer.training.report`` (or ``.sweep``,
   ``.error_analysis``) found its own module already in ``sys.modules``
   and runpy warned about "unpredictable behaviour". With nothing imported
   at package import time, each entry point runs as a fresh ``__main__``.

``from tennis_analyzer.training import train`` and friends work exactly as
before; the submodule import simply happens on first attribute access.
"""

import importlib
from typing import Any

#: Public symbol -> submodule (relative to this package) that defines it.
_EXPORTS: dict[str, str] = {
    # baseline.py (NumPy only)
    "BaselineConfig": "baseline",
    "LogisticBaseline": "baseline",
    "load_baseline_config": "baseline",
    # error_analysis.py (NumPy; torch only inside collect_predictions)
    "ClassMetrics": "error_analysis",
    "ClipPrediction": "error_analysis",
    "analyze_fold": "error_analysis",
    "collect_predictions": "error_analysis",
    "confusion_matrix": "error_analysis",
    "macro_f1": "error_analysis",
    "per_class_metrics": "error_analysis",
    "run_error_analysis": "error_analysis",
    "top_confusions": "error_analysis",
    "worst_errors": "error_analysis",
    # expert_metrics.py (NumPy only)
    "ExpertPrediction": "expert_metrics",
    "aggregate_by_actor": "expert_metrics",
    "roc_auc": "expert_metrics",
    "summarize": "expert_metrics",
    # expert_experiment.py (needs torch)
    "run_expert_experiment": "expert_experiment",
    # report.py (NumPy; matplotlib imported lazily for figures)
    "ModelResult": "report",
    "build_report": "report",
    "milestone_verdict": "report",
    "select_final_model": "report",
    "wilson_interval": "report",
    # sweep.py
    "iter_grid": "sweep",
    "load_sweep_grid": "sweep",
    "run_sweep": "sweep",
    # loop.py (needs torch)
    "EXPERT_OBJECTIVE": "loop",
    "Objective": "loop",
    "STROKE_OBJECTIVE": "loop",
    "TrainingConfig": "loop",
    "evaluate": "loop",
    "load_checkpoint": "loop",
    "load_training_config": "loop",
    "save_checkpoint": "loop",
    "seed_everything": "loop",
    "train": "loop",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Resolve a public export on first access (PEP 562 lazy import).

    Args:
        name: Attribute being looked up on the package.

    Returns:
        The requested symbol from the submodule that defines it.

    Raises:
        AttributeError: If the name is not a known export.
    """
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(f"{__name__}.{module_name}")
    value = getattr(module, name)
    globals()[name] = value  # cache so later lookups skip __getattr__
    return value


def __dir__() -> list[str]:
    """List public exports alongside regular module attributes.

    Returns:
        Sorted attribute names, so ``dir()`` and tab completion show the
        lazily resolved symbols too.
    """
    return sorted(set(globals()) | set(_EXPORTS))
