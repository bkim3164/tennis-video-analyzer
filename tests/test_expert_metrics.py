"""Tests for the ExpertScorer metrics (no torch needed)."""

import json

import numpy as np
import pytest

from tennis_analyzer.training.expert_metrics import (
    ExpertPrediction,
    aggregate_by_actor,
    balanced_accuracy,
    bootstrap_auc_interval,
    roc_auc,
    summarize,
)


def pred(actor, logit, is_expert=None, stroke="forehand_flat"):
    expert = actor > 31 if is_expert is None else is_expert
    return ExpertPrediction(f"p{actor}", actor, stroke, expert, logit)


class TestRocAuc:
    def test_perfect_reversed_and_hand_computed(self):
        labels = np.array([True, True, False, False])
        assert roc_auc(labels, np.array([3.0, 2.0, 1.0, 0.0])) == 1.0
        assert roc_auc(labels, np.array([0.0, 1.0, 2.0, 3.0])) == 0.0
        # Pairs: (3>2), (3>0), (1<2), (1>0) -> 3 of 4.
        assert roc_auc(labels, np.array([3.0, 1.0, 2.0, 0.0])) == 0.75

    def test_ties_count_half(self):
        assert roc_auc(np.array([True, False]), np.array([1.0, 1.0])) == 0.5

    def test_ignores_monotonic_rescaling(self):
        rng = np.random.default_rng(0)
        labels, scores = rng.random(50) > 0.5, rng.normal(size=50)
        assert roc_auc(labels, scores) == roc_auc(labels, 10 * scores - 3)

    def test_single_group_is_nan(self):
        assert np.isnan(roc_auc(np.array([True, True]), np.array([1.0, 2.0])))


class TestBalancedAccuracy:
    def test_constant_prediction_scores_half_on_lopsided_data(self):
        labels = np.array([True] * 9 + [False])
        assert balanced_accuracy(labels, np.ones(10)) == 0.5

    def test_single_group_is_nan(self):
        assert np.isnan(balanced_accuracy(np.array([False]), np.array([1.0])))


class TestActorLevel:
    def test_aggregates_mean_logit_per_player(self):
        rows = aggregate_by_actor([pred(40, 1.0), pred(2, -1.0), pred(40, 3.0)])
        assert rows == [(2, False, -1.0), (40, True, 2.0)]

    def test_players_count_once_however_many_clips(self):
        # One expert has nine good clips; the other expert's single clip is wrong.
        predictions = [pred(40, 2.0)] * 9 + [pred(41, -2.0), pred(1, -1.0)]
        summary = summarize(predictions)
        assert summary["accuracy"] == pytest.approx(10 / 11)
        assert summary["player_accuracy"] == pytest.approx(2 / 3)


class TestBootstrap:
    def test_interval_brackets_estimate_and_is_reproducible(self):
        rng = np.random.default_rng(1)
        predictions = [
            pred(actor, rng.normal(0.8 if actor > 31 else 0.0))
            for actor in [*range(1, 11), *range(40, 50)]
            for _ in range(4)
        ]
        low, high = bootstrap_auc_interval(predictions)
        assert low < summarize(predictions)["auc"] < high
        assert (low, high) == bootstrap_auc_interval(predictions)

    def test_repeating_clips_does_not_narrow_interval(self):
        """Ten copies of each clip add no players, so no certainty."""
        predictions = [pred(a, x) for a, x in [(1, 0.0), (2, 2.0), (3, 0.5), (40, 1.0), (41, 3.0)]]
        assert bootstrap_auc_interval(predictions * 10) == pytest.approx(
            bootstrap_auc_interval(predictions)
        )


class TestSummarize:
    def test_per_stroke_breakdown(self):
        predictions = [
            pred(40, 1.0, stroke="forehand_flat"),
            pred(1, -1.0, stroke="forehand_flat"),
            pred(40, -1.0, stroke="serve_flat"),
            pred(1, 1.0, stroke="serve_flat"),
        ]
        per_stroke = summarize(predictions)["per_stroke"]
        assert per_stroke["forehand_flat"] == {"clips": 2, "auc": 1.0}
        assert per_stroke["serve_flat"] == {"clips": 2, "auc": 0.0}

    def test_single_group_gives_none_and_stays_valid_json(self):
        summary = summarize([pred(1, -1.0), pred(2, -2.0)])
        assert summary["auc"] is None and summary["auc_ci95"] == [None, None]
        json.dumps(summary, allow_nan=False)

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="no predictions"):
            summarize([])
