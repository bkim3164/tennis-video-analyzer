"""Player-level train/val/test splits.

The one ML-hygiene decision that matters most on THETIS: splits are by
**subject**, never by clip. Each actor contributes 2-4 near-identical
repetitions of every stroke; scattering those across train and test would
let the model recognize *people* instead of *technique* and inflate every
metric. All of an actor's clips therefore land in exactly one fold.

Splits are also **stratified by skill group** (beginners p1-31, experts
p32-55): both the classifier's val/test sets and the ExpertScorer's binary
labels need both groups present in every fold, which a naive shuffle of 55
actors won't reliably give at a 15% test fraction.
"""

from collections.abc import Iterable, Sequence

import numpy as np

from tennis_analyzer.data.thetis import MAX_BEGINNER_ACTOR

#: Fold names, in the order fractions are applied.
FOLDS: tuple[str, str, str] = ("train", "val", "test")

#: Default train/val/test fractions.
DEFAULT_FRACTIONS: tuple[float, float, float] = (0.7, 0.15, 0.15)


def _allocate(count: int, fractions: Sequence[float]) -> list[int]:
    """Split ``count`` items into integer group sizes matching ``fractions``.

    Uses cumulative rounding so the sizes always sum to ``count`` exactly
    and no fold silently loses the remainder.

    Args:
        count: Total number of items.
        fractions: Per-fold fractions summing to 1.

    Returns:
        One integer per fold, summing to ``count``.
    """
    boundaries = np.round(np.cumsum(fractions) * count).astype(int)
    boundaries[-1] = count  # guard against float round-off at the end
    sizes = np.diff(np.concatenate([[0], boundaries]))
    return [int(s) for s in sizes]


def player_level_split(
    actors: Iterable[int],
    fractions: Sequence[float] = DEFAULT_FRACTIONS,
    seed: int = 42,
) -> dict[str, frozenset[int]]:
    """Assign each actor to exactly one of train/val/test.

    Beginners and experts are shuffled and partitioned *separately* with the
    same fractions, so every fold keeps roughly the dataset's skill mix.
    Deterministic for a given ``(actors, fractions, seed)``.

    Args:
        actors: Actor indices present in the data (duplicates ignored).
        fractions: Train/val/test fractions; must sum to 1 and be positive.
        seed: RNG seed for the shuffle.

    Returns:
        Mapping of fold name to a frozen set of actor indices. Every input
        actor appears in exactly one fold.

    Raises:
        ValueError: If fractions are invalid or no actors were given.
    """
    if len(fractions) != len(FOLDS):
        raise ValueError(f"expected {len(FOLDS)} fractions, got {len(fractions)}")
    if any(f <= 0 for f in fractions) or abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError(f"fractions must be positive and sum to 1, got {fractions}")
    unique = sorted(set(actors))
    if not unique:
        raise ValueError("no actors to split")

    rng = np.random.default_rng(seed)
    folds: dict[str, set[int]] = {fold: set() for fold in FOLDS}
    for group in (
        [a for a in unique if a <= MAX_BEGINNER_ACTOR],
        [a for a in unique if a > MAX_BEGINNER_ACTOR],
    ):
        shuffled = list(rng.permutation(group))
        start = 0
        for fold, size in zip(FOLDS, _allocate(len(group), fractions), strict=True):
            folds[fold].update(int(a) for a in shuffled[start : start + size])
            start += size
    return {fold: frozenset(members) for fold, members in folds.items()}


def fold_of(actor: int, splits: dict[str, frozenset[int]]) -> str:
    """Return the fold an actor belongs to.

    Args:
        actor: Actor index.
        splits: Output of :func:`player_level_split`.

    Returns:
        The fold name.

    Raises:
        KeyError: If the actor is in no fold.
    """
    for fold, members in splits.items():
        if actor in members:
            return fold
    raise KeyError(f"actor p{actor} is not in any fold")
