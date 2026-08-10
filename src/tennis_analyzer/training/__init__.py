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
    "LogisticBaseline",
    "TrainingConfig",
    "evaluate",
    "load_baseline_config",
    "load_checkpoint",
    "load_training_config",
    "save_checkpoint",
    "seed_everything",
    "train",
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
