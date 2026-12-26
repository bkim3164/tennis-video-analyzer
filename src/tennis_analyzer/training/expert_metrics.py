"""Metrics for the ExpertScorer, at clip and player level.

Clip-level accuracy flatters this model. Every clip of a player carries the
same label, so a dozen test clips from one person are closer to one
observation than to twelve. Two consequences shape this module:

- results are reported **per player** as well as per clip, using each
  player's mean logit;
- confidence intervals come from a **player-level bootstrap** that resamples
  people rather than clips. Resampling clips would treat repeats as
  independent and give intervals that are far too narrow.

ROC AUC is the headline number: it asks whether experts rank above
beginners, which doesn't depend on a threshold or on calibration.

Plain NumPy, so it imports and tests without torch.
"""

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from tennis_analyzer.data.thetis import V1_CLASSES


@dataclass(frozen=True)
class ExpertPrediction:
    """One clip's expert logit with the identity needed to group it.

    Attributes:
        clip_id: Cache/video identifier.
        actor: Subject index.
        stroke: Stroke class name.
        is_expert: Ground-truth label.
        logit: Raw model output; positive means "expert".
    """

    clip_id: str
    actor: int
    stroke: str
    is_expert: bool
    logit: float


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Probability that a random expert outscores a random beginner.

    Computed from its definition as a fraction of (expert, beginner) pairs
    ranked correctly, with ties counting half. Quadratic in the number of
    predictions, which is irrelevant at a few hundred clips.

    Args:
        labels: ``(N,)`` booleans, True for experts.
        scores: ``(N,)`` scores, higher meaning more expert-like.

    Returns:
        AUC in ``[0, 1]``; NaN when only one group is present.
    """
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    experts, beginners = scores[labels], scores[~labels]
    if len(experts) == 0 or len(beginners) == 0:
        return float("nan")
    difference = experts[:, None] - beginners[None, :]
    return float((difference > 0).mean() + 0.5 * (difference == 0).mean())


def balanced_accuracy(labels: np.ndarray, scores: np.ndarray) -> float:
    """Mean of expert recall and beginner recall at a logit threshold of 0.

    Always predicting the larger group scores 0.5 here, however lopsided the
    fold is.

    Args:
        labels: ``(N,)`` booleans, True for experts.
        scores: ``(N,)`` logits.

    Returns:
        Balanced accuracy; NaN when only one group is present.
    """
    labels = np.asarray(labels, dtype=bool)
    predicted = np.asarray(scores) > 0
    if labels.all() or not labels.any():
        return float("nan")
    return float((predicted[labels].mean() + (~predicted[~labels]).mean()) / 2)


def aggregate_by_actor(predictions: list[ExpertPrediction]) -> list[tuple[int, bool, float]]:
    """Reduce clips to one mean logit per player.

    Args:
        predictions: Per-clip predictions.

    Returns:
        ``(actor, is_expert, mean_logit)`` tuples sorted by actor.
    """
    logits: dict[int, list[float]] = defaultdict(list)
    labels: dict[int, bool] = {}
    for prediction in predictions:
        logits[prediction.actor].append(prediction.logit)
        labels[prediction.actor] = prediction.is_expert
    return [(a, labels[a], float(np.mean(logits[a]))) for a in sorted(logits)]


def bootstrap_auc_interval(
    predictions: list[ExpertPrediction], n_resamples: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """95% interval for clip-level AUC, resampling players with replacement.

    Experts and beginners are resampled separately so every replicate
    contains both groups.

    Args:
        predictions: Per-clip predictions.
        n_resamples: Bootstrap replicates.
        seed: RNG seed.

    Returns:
        ``(low, high)`` percentile bounds; NaNs when a group is missing.
    """
    by_group: dict[bool, dict[int, list[float]]] = {True: {}, False: {}}
    for p in predictions:
        by_group[p.is_expert].setdefault(p.actor, []).append(p.logit)
    if not by_group[True] or not by_group[False]:
        return float("nan"), float("nan")

    rng = np.random.default_rng(seed)
    groups = {label: [np.array(v) for v in g.values()] for label, g in by_group.items()}
    aucs = np.empty(n_resamples)
    for i in range(n_resamples):
        drawn = {
            label: np.concatenate([clips[j] for j in rng.integers(len(clips), size=len(clips))])
            for label, clips in groups.items()
        }
        scores = np.concatenate([drawn[True], drawn[False]])
        labels = np.arange(len(scores)) < len(drawn[True])
        aucs[i] = roc_auc(labels, scores)
    low, high = np.percentile(aucs, [2.5, 97.5])
    return float(low), float(high)


def summarize(predictions: list[ExpertPrediction]) -> dict[str, Any]:
    """Compute every reported metric for one set of predictions.

    Metrics that need both groups are ``None`` rather than NaN when one is
    missing, so the result is always valid JSON.

    Args:
        predictions: Per-clip predictions for one fold.

    Returns:
        JSON-serializable metrics: clip-level, player-level and per stroke.

    Raises:
        ValueError: If there are no predictions.
    """
    if not predictions:
        raise ValueError("no predictions to summarize")

    def clean(value: float) -> float | None:
        return None if np.isnan(value) else value

    labels = np.array([p.is_expert for p in predictions])
    logits = np.array([p.logit for p in predictions])
    actors = aggregate_by_actor(predictions)
    actor_labels = np.array([is_expert for _, is_expert, _ in actors])
    actor_logits = np.array([logit for _, _, logit in actors])

    per_stroke = {}
    for stroke in (str(c) for c in V1_CLASSES):
        mask = np.array([p.stroke == stroke for p in predictions])
        if mask.any():
            per_stroke[stroke] = {
                "clips": int(mask.sum()),
                "auc": clean(roc_auc(labels[mask], logits[mask])),
            }
    return {
        "clips": len(predictions),
        "players": len(actors),
        "accuracy": float(((logits > 0) == labels).mean()),
        "balanced_accuracy": clean(balanced_accuracy(labels, logits)),
        "auc": clean(roc_auc(labels, logits)),
        "auc_ci95": [clean(bound) for bound in bootstrap_auc_interval(predictions)],
        "player_accuracy": float(((actor_logits > 0) == actor_labels).mean()),
        "player_auc": clean(roc_auc(actor_labels, actor_logits)),
        "per_stroke": per_stroke,
    }
