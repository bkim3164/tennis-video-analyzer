"""Tests for the Day 13 error-analysis module.

The metric math is plain NumPy and runs everywhere; the two tests that need
a model are marked and skip when torch is missing (CI runs them). Semantics
under test: confusion-matrix orientation (the easiest thing to get backwards),
zero-denominator handling, error ranking by margin, and the artifacts the
CLI promises to write.
"""

import csv
import importlib.util
import json

import numpy as np
import pytest

from tennis_analyzer.training.error_analysis import (
    ClassMetrics,
    ClipPrediction,
    accuracy,
    accuracy_by_actor,
    accuracy_by_skill,
    analyze_fold,
    class_names,
    confusion_matrix,
    format_class_metrics,
    format_confusion_matrix,
    format_report,
    macro_f1,
    per_class_metrics,
    source_video_path,
    top_confusions,
    worst_errors,
    write_misclassified_csv,
)

needs_torch = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="torch is not installed"
)

NAMES = class_names()


def prediction(clip_id="p1_foreflat_s1", actor=1, expert=False, true=0, probs=(1.0, 0, 0, 0)):
    """Build a ClipPrediction whose argmax is derived from the probabilities."""
    return ClipPrediction(
        clip_id=clip_id,
        actor=actor,
        is_expert=expert,
        true_index=true,
        predicted_index=int(np.argmax(probs)),
        probabilities=tuple(float(p) for p in probs),
    )


class TestClipPrediction:
    def test_correct_prediction_has_zero_margin(self):
        p = prediction(true=0, probs=(0.7, 0.3, 0.0, 0.0))
        assert p.correct
        assert p.confidence == pytest.approx(0.7)
        assert p.true_probability == pytest.approx(0.7)
        assert p.margin == 0.0

    def test_wrong_prediction_margin_is_confidence_gap(self):
        p = prediction(true=1, probs=(0.8, 0.15, 0.05, 0.0))
        assert not p.correct
        assert p.predicted_index == 0
        assert p.margin == pytest.approx(0.8 - 0.15)

    def test_near_miss_has_smaller_margin_than_confident_error(self):
        near = prediction(true=1, probs=(0.26, 0.25, 0.25, 0.24))
        confident = prediction(true=1, probs=(0.9, 0.05, 0.03, 0.02))
        assert near.margin < confident.margin


class TestConfusionMatrix:
    def test_rows_are_truth_and_columns_are_predictions(self):
        # One backhand (index 1) predicted as backhand2h (index 2).
        matrix = confusion_matrix([prediction(true=1, probs=(0, 0, 1, 0))], 4)
        assert matrix[1, 2] == 1
        assert matrix[2, 1] == 0
        assert matrix.sum() == 1

    def test_row_sums_are_class_support(self):
        preds = [
            prediction(true=0, probs=(1, 0, 0, 0)),
            prediction(true=0, probs=(0, 1, 0, 0)),
            prediction(true=3, probs=(0, 0, 0, 1)),
        ]
        matrix = confusion_matrix(preds, 4)
        assert list(matrix.sum(axis=1)) == [2, 0, 0, 1]

    def test_perfect_predictions_are_diagonal(self):
        preds = [prediction(true=k, probs=np.eye(4)[k]) for k in range(4)]
        matrix = confusion_matrix(preds, 4)
        assert np.array_equal(matrix, np.eye(4, dtype=np.int64))
        assert accuracy(preds) == 1.0

    def test_empty_inputs_are_safe(self):
        assert confusion_matrix([], 4).sum() == 0
        assert accuracy([]) == 0.0


class TestPerClassMetrics:
    def test_precision_recall_f1_on_a_known_matrix(self):
        # class 0: 2 correct, 1 missed; class 1: 1 correct, 1 false positive.
        matrix = np.array([[2, 1, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        metrics = per_class_metrics(matrix, NAMES)
        assert metrics[0].support == 3
        assert metrics[0].precision == pytest.approx(1.0)
        assert metrics[0].recall == pytest.approx(2 / 3)
        assert metrics[0].f1 == pytest.approx(0.8)
        assert metrics[1].precision == pytest.approx(0.5)
        assert metrics[1].recall == pytest.approx(1.0)

    def test_never_predicted_class_scores_zero_not_nan(self):
        matrix = np.zeros((4, 4), dtype=np.int64)
        matrix[0, 0] = 5
        metrics = per_class_metrics(matrix, NAMES)
        assert metrics[2].precision == 0.0
        assert metrics[2].recall == 0.0
        assert metrics[2].f1 == 0.0
        assert not np.isnan([m.f1 for m in metrics]).any()

    def test_macro_f1_ignores_support(self):
        # 99 correct clips of class 0, 1 missed clip of class 1: accuracy is
        # 99% but macro F1 must show that class 1 is being ignored entirely.
        matrix = np.zeros((4, 4), dtype=np.int64)
        matrix[0, 0] = 99
        matrix[1, 0] = 1
        metrics = per_class_metrics(matrix, NAMES)
        assert macro_f1(metrics) < 0.3

    def test_mismatched_names_rejected(self):
        with pytest.raises(ValueError, match="does not match"):
            per_class_metrics(np.zeros((3, 3), dtype=np.int64), NAMES)

    def test_macro_f1_of_nothing_is_zero(self):
        assert macro_f1([]) == 0.0


class TestConfusionRanking:
    def test_top_confusions_sorted_and_diagonal_free(self):
        matrix = np.array([[5, 3, 1, 0], [0, 4, 0, 0], [0, 0, 6, 2], [0, 0, 0, 7]])
        pairs = top_confusions(matrix, NAMES, k=2)
        assert pairs == [
            (NAMES[0], NAMES[1], 3),
            (NAMES[2], NAMES[3], 2),
        ]

    def test_no_errors_gives_no_confusions(self):
        assert top_confusions(np.eye(4, dtype=np.int64), NAMES) == []

    def test_worst_errors_are_the_confident_ones_first(self):
        near = prediction("p1_foreflat_s1", true=1, probs=(0.26, 0.25, 0.25, 0.24))
        confident = prediction("p2_backhand_s1", true=1, probs=(0.9, 0.05, 0.03, 0.02))
        right = prediction("p3_serflat_s1", true=0, probs=(0.99, 0.01, 0.0, 0.0))
        ranked = worst_errors([near, right, confident])
        assert [p.clip_id for p in ranked] == ["p2_backhand_s1", "p1_foreflat_s1"]

    def test_worst_errors_respects_k(self):
        errors = [
            prediction(f"p{i}_backhand_s1", true=1, probs=(0.9, 0.05, 0.03, 0.02)) for i in range(5)
        ]
        assert len(worst_errors(errors, k=3)) == 3


class TestBreakdowns:
    def test_accuracy_by_actor_is_sorted_and_per_subject(self):
        preds = [
            prediction("p1_foreflat_s1", actor=1, true=0, probs=(1, 0, 0, 0)),
            prediction("p1_foreflat_s2", actor=1, true=0, probs=(0, 1, 0, 0)),
            prediction("p9_backhand_s1", actor=9, true=1, probs=(0, 1, 0, 0)),
        ]
        assert accuracy_by_actor(preds) == {1: 0.5, 9: 1.0}
        assert list(accuracy_by_actor(preds)) == [1, 9]

    def test_accuracy_by_skill_splits_beginners_from_experts(self):
        preds = [
            prediction("p1_foreflat_s1", actor=1, expert=False, true=0, probs=(0, 1, 0, 0)),
            prediction("p40_foreflat_s1", actor=40, expert=True, true=0, probs=(1, 0, 0, 0)),
        ]
        assert accuracy_by_skill(preds) == {"beginner": 0.0, "expert": 1.0}


class TestSourceVideoPaths:
    def test_clip_id_resolves_into_the_thetis_tree(self):
        path = source_video_path("p10_foreflat_s2", "data/thetis")
        assert path.endswith("VIDEO_RGB/forehand_flat/p10_foreflat_s2.avi")

    def test_no_root_or_unparseable_id_yields_empty_string(self):
        assert source_video_path("p10_foreflat_s2", None) == ""
        assert source_video_path("not-a-thetis-clip", "data/thetis") == ""


class TestArtifacts:
    def test_misclassified_csv_lists_errors_worst_first(self, tmp_path):
        preds = [
            prediction("p1_foreflat_s1", actor=1, true=0, probs=(1, 0, 0, 0)),
            prediction("p2_backhand_s1", actor=2, true=1, probs=(0.9, 0.05, 0.03, 0.02)),
            prediction("p3_backhand_s1", actor=3, true=1, probs=(0.4, 0.35, 0.15, 0.1)),
        ]
        path = write_misclassified_csv(preds, tmp_path / "m.csv", NAMES, "data/thetis")
        rows = list(csv.DictReader(path.open()))
        assert [r["clip_id"] for r in rows] == ["p2_backhand_s1", "p3_backhand_s1"]
        assert rows[0]["true_class"] == "backhand"
        assert rows[0]["predicted_class"] == "forehand_flat"
        assert rows[0]["video_path"].endswith("p2_backhand_s1.avi")
        assert float(rows[0]["margin"]) > float(rows[1]["margin"])

    def test_analyze_fold_is_json_serializable(self):
        preds = [
            prediction("p1_foreflat_s1", actor=1, true=0, probs=(1, 0, 0, 0)),
            prediction("p2_backhand_s1", actor=2, true=1, probs=(0.9, 0.05, 0.03, 0.02)),
        ]
        summary = analyze_fold(preds, NAMES)
        json.dumps(summary)  # must not raise on NumPy scalars
        assert summary["n_clips"] == 2
        assert summary["accuracy"] == pytest.approx(0.5)
        assert summary["confusion_matrix"][1][0] == 1
        assert summary["worst_errors"][0]["clip_id"] == "p2_backhand_s1"

    def test_report_mentions_every_class_and_the_top_confusion(self):
        preds = [prediction("p2_backhand_s1", actor=2, true=1, probs=(0.9, 0.05, 0.03, 0.02))]
        analysis = {
            "cache_dir": "data/cache",
            "checkpoint": "models/stroke_classifier.pt",
            "best_epoch": 7,
            "seed": 42,
            "classes": NAMES,
            "folds": {"test": analyze_fold(preds, NAMES)},
        }
        report = format_report(analysis)
        assert all(name in report for name in NAMES)
        assert "backhand -> forehand_flat (1)" in report
        assert "p2_backhand_s1" in report

    def test_tables_render_without_errors_present(self):
        matrix = np.eye(4, dtype=np.int64) * 3
        assert "100.0%" in format_confusion_matrix(matrix, NAMES)
        metrics = per_class_metrics(matrix, NAMES)
        assert "macro avg" in format_class_metrics(metrics)
        assert isinstance(metrics[0], ClassMetrics)


@needs_torch
class TestWithModel:
    def test_collect_predictions_keeps_clip_identity_and_order(self, tmp_path):
        from helpers_cache import make_cache
        from tennis_analyzer.data.dataset import StrokeWindowDataset
        from tennis_analyzer.models.stroke_classifier import (
            StrokeClassifier,
            StrokeClassifierConfig,
        )
        from tennis_analyzer.training.error_analysis import collect_predictions

        cache = make_cache(tmp_path / "cache", n_reps=1)
        dataset = StrokeWindowDataset(cache)
        model = StrokeClassifier(StrokeClassifierConfig(hidden_size=8, num_layers=1, dropout=0.0))
        predictions = collect_predictions(model, dataset, batch_size=8)

        assert len(predictions) == len(dataset)
        assert [p.clip_id for p in predictions] == [r["clip_id"] for r in dataset.rows]
        for p in predictions:
            assert p.probabilities == pytest.approx(p.probabilities)
            assert sum(p.probabilities) == pytest.approx(1.0, abs=1e-5)
            assert p.predicted_index == int(np.argmax(p.probabilities))

    def test_run_error_analysis_writes_every_artifact(self, tmp_path):
        from helpers_cache import make_cache, write_tiny_config
        from tennis_analyzer.models.stroke_classifier import (
            StrokeClassifier,
            StrokeClassifierConfig,
        )
        from tennis_analyzer.training.error_analysis import run_error_analysis
        from tennis_analyzer.training.loop import save_checkpoint

        cache = make_cache(tmp_path / "cache", n_reps=2)
        config = write_tiny_config(tmp_path / "config.yaml")
        checkpoint = tmp_path / "model.pt"
        model = StrokeClassifier(StrokeClassifierConfig(hidden_size=16, num_layers=1, dropout=0.0))
        save_checkpoint(checkpoint, model, extra={"epoch": 3})

        out_dir = tmp_path / "out"
        analysis = run_error_analysis(
            cache,
            checkpoint_path=checkpoint,
            config_path=config,
            out_dir=out_dir,
            thetis_root=tmp_path / "thetis",
        )

        assert set(analysis["folds"]) == {"val", "test"}
        assert analysis["best_epoch"] == 3
        assert (out_dir / "analysis.json").exists()
        assert (out_dir / "report.md").exists()
        for fold, result in analysis["folds"].items():
            assert (out_dir / f"misclassified_{fold}.csv").exists()
            matrix = np.asarray(result["confusion_matrix"])
            assert matrix.sum() == result["n_clips"]
            # Every misclassified clip appears in the fold's CSV.
            rows = list(csv.DictReader((out_dir / f"misclassified_{fold}.csv").open()))
            assert len(rows) == round(result["n_clips"] * (1 - result["accuracy"]))
        assert json.loads((out_dir / "analysis.json").read_text()) == analysis
