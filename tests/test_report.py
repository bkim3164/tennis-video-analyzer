"""Tests for the Day 14 evaluation report.

Everything here is torch-free: the report only reads JSON the experiments
wrote, so synthetic artifacts with the experiments' exact schemas stand in
for real runs. Semantics under test: the Wilson interval, selection by
validation (never test), the milestone verdict's three states, graceful
"pending" sections, and that figures + Markdown land where promised.
"""

import importlib.util
import json
import math

import pytest

from tennis_analyzer.training.report import (
    ARTIFACT_PATHS,
    TARGET_ACCURACY,
    ModelResult,
    build_report,
    collect_results,
    format_results_table,
    load_artifacts,
    main,
    milestone_verdict,
    render_report,
    select_final_model,
    wilson_interval,
)

needs_matplotlib = pytest.mark.skipif(
    importlib.util.find_spec("matplotlib") is None, reason="matplotlib is not installed"
)

FOLDS = {"train": 400, "val": 120, "test": 150}
NAMES = ["forehand_flat", "backhand", "backhand_2h", "serve_flat"]


def history(n=5, final_acc=0.9):
    """Monotone-ish synthetic per-epoch history of length ``n``."""
    return {
        "train_loss": [1.4 - 0.2 * i for i in range(n)],
        "val_loss": [1.4 - 0.15 * i for i in range(n)],
        "val_accuracy": [final_acc * (i + 1) / n for i in range(n)],
    }


def arm(val_acc, test_acc, epochs=5):
    """One experiment arm in the shape experiment.py / augmentation_experiment.py write."""
    return {
        "epochs_trained": epochs,
        "best_epoch": epochs - 1,
        "val_loss": 0.4,
        "val_accuracy": val_acc,
        "test_loss": 0.45,
        "test_accuracy": test_acc,
        "history": history(epochs, val_acc),
    }


def day11(bigru=(0.88, 0.87), baseline=(0.70, 0.68)):
    return {
        "cache_dir": "data/cache",
        "config": "configs/stroke_classifier.yaml",
        "seed": 42,
        "folds": FOLDS,
        "bigru": arm(*bigru),
        "baseline": {k: v for k, v in arm(*baseline).items() if k != "best_epoch"},
    }


def day12(plain=(0.88, 0.87), augmented=(0.91, 0.89)):
    return {
        "seed": 42,
        "augmentation": {"max_shift": 4, "mirror_prob": 0.5, "noise_std": 0.02},
        "folds": FOLDS,
        "plain": arm(*plain),
        "augmented": arm(*augmented),
    }


def sweep(best_val=0.90, best_test=0.93):
    trials = [
        {
            "trial": "hidden_size=128_lr=0.001",
            "overrides": {},
            "checkpoint": "x.pt",
            "epochs_trained": 12,
            "best_epoch": 8,
            "val_loss": 0.35,
            "val_accuracy": best_val,
        },
        {
            "trial": "hidden_size=64_lr=0.0003",
            "overrides": {},
            "checkpoint": "y.pt",
            "epochs_trained": 20,
            "best_epoch": 15,
            "val_loss": 0.5,
            "val_accuracy": best_val - 0.05,
        },
    ]
    return {
        "seed": 42,
        "folds": FOLDS,
        "grid": {},
        "augmentation": None,
        "trials": trials,
        "best": {**trials[0], "test_loss": 0.3, "test_accuracy": best_test},
    }


def analysis():
    matrix = [[30, 2, 1, 0], [3, 35, 4, 0], [0, 5, 30, 0], [0, 0, 1, 39]]
    class_metrics = [
        {"name": n, "support": sum(row), "precision": 0.9, "recall": 0.9, "f1": 0.9}
        for n, row in zip(NAMES, matrix, strict=True)
    ]
    return {
        "checkpoint": "models/stroke_classifier_aug.pt",
        "seed": 42,
        "classes": NAMES,
        "folds": {
            "test": {
                "n_clips": 150,
                "accuracy": 134 / 150,
                "confusion_matrix": matrix,
                "class_metrics": class_metrics,
                "top_confusions": [["backhand_2h", "backhand", 5], ["backhand", "backhand_2h", 4]],
                "accuracy_by_skill": {"beginner": 0.85, "expert": 0.94},
                "accuracy_by_actor": {"3": 0.9},
                "worst_errors": [],
            }
        },
    }


def write_runs(runs_dir, **artifacts):
    """Write artifacts under their canonical runs/ paths."""
    for key, payload in artifacts.items():
        path = runs_dir / ARTIFACT_PATHS[key]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload))
    return runs_dir


def all_artifacts():
    return {
        "baseline_vs_bigru": day11(),
        "augmentation": day12(),
        "error_analysis": analysis(),
        "sweep": sweep(),
    }


def result(name="BiGRU", val=0.9, test=0.9, n=150, neural=True):
    return ModelResult(
        name=name,
        source="x",
        val_accuracy=val,
        test_accuracy=test,
        test_loss=0.4,
        n_test=n,
        epochs_trained=5,
        is_neural=neural,
    )


class TestWilsonInterval:
    def test_matches_hand_computed_value(self):
        # p = 0.9, n = 100: classic textbook example -> (0.8256, 0.9448).
        low, high = wilson_interval(0.9, 100)
        assert low == pytest.approx(0.8256, abs=1e-4)
        assert high == pytest.approx(0.9448, abs=1e-4)

    def test_stays_inside_unit_interval_at_extremes(self):
        low, high = wilson_interval(1.0, 20)
        assert 0.0 < low < 1.0
        assert high == 1.0
        low, high = wilson_interval(0.0, 20)
        assert low == 0.0
        assert 0.0 < high < 1.0

    def test_narrows_with_more_data(self):
        small = wilson_interval(0.85, 50)
        large = wilson_interval(0.85, 5000)
        assert (large[1] - large[0]) < (small[1] - small[0])
        assert large[0] < 0.85 < large[1]

    def test_zero_samples_is_uninformative(self):
        assert wilson_interval(0.5, 0) == (0.0, 1.0)

    @pytest.mark.parametrize(("acc", "n"), [(-0.1, 10), (1.1, 10), (0.5, -1)])
    def test_rejects_invalid_inputs(self, acc, n):
        with pytest.raises(ValueError):
            wilson_interval(acc, n)


class TestLoadArtifacts:
    def test_missing_runs_are_none(self, tmp_path):
        artifacts = load_artifacts(tmp_path)
        assert set(artifacts) == set(ARTIFACT_PATHS)
        assert all(v is None for v in artifacts.values())

    def test_reads_present_runs(self, tmp_path):
        write_runs(tmp_path, baseline_vs_bigru=day11())
        artifacts = load_artifacts(tmp_path)
        assert artifacts["baseline_vs_bigru"]["seed"] == 42
        assert artifacts["sweep"] is None

    def test_corrupt_json_fails_loudly(self, tmp_path):
        path = tmp_path / ARTIFACT_PATHS["sweep"]
        path.parent.mkdir(parents=True)
        path.write_text("{truncated")
        with pytest.raises(ValueError, match="not valid JSON"):
            load_artifacts(tmp_path)


class TestCollectResults:
    def test_all_models_in_simplest_first_order(self):
        results = collect_results(all_artifacts())
        assert [r.name for r in results] == [
            "Logistic baseline",
            "BiGRU",
            "BiGRU + augmentation",
            "BiGRU (tuned)",
        ]
        assert [r.is_neural for r in results] == [False, True, True, True]
        assert all(r.n_test == FOLDS["test"] for r in results)

    def test_day12_plain_arm_not_duplicated_when_day11_exists(self):
        results = collect_results({"baseline_vs_bigru": day11(), "augmentation": day12()})
        assert [r.name for r in results].count("BiGRU") == 1
        assert next(r for r in results if r.name == "BiGRU").source == "baseline_vs_bigru"

    def test_day12_plain_arm_stands_in_without_day11(self):
        results = collect_results({"augmentation": day12()})
        assert [r.name for r in results] == ["BiGRU", "BiGRU + augmentation"]
        assert results[0].source == "augmentation"

    def test_histories_carried_except_for_sweep(self):
        results = {r.name: r for r in collect_results(all_artifacts())}
        assert len(results["BiGRU"].history["val_loss"]) == 5
        assert results["BiGRU (tuned)"].history is None
        assert "hidden_size=128" in results["BiGRU (tuned)"].detail

    def test_nothing_run_yields_nothing(self):
        assert collect_results({k: None for k in ARTIFACT_PATHS}) == []


class TestSelectFinalModel:
    def test_selects_by_validation_not_test(self):
        # The tuned model has the best *test* number but a worse val score:
        # it must not be picked, or the test set becomes a validation set.
        results = [
            result("BiGRU", val=0.92, test=0.86),
            result("BiGRU (tuned)", val=0.90, test=0.95),
        ]
        assert select_final_model(results).name == "BiGRU"

    def test_baseline_is_never_selected(self):
        results = [result("Logistic baseline", val=0.99, neural=False), result(val=0.5)]
        assert select_final_model(results).name == "BiGRU"

    def test_ties_go_to_the_simpler_earlier_model(self):
        results = [result("BiGRU", val=0.9), result("BiGRU + augmentation", val=0.9)]
        assert select_final_model(results).name == "BiGRU"

    def test_none_without_neural_models(self):
        assert select_final_model([result(neural=False)]) is None
        assert select_final_model([]) is None


class TestMilestoneVerdict:
    def test_pending_without_model(self):
        assert milestone_verdict(None).startswith("**PENDING**")

    def test_met_with_lower_bound_clear(self):
        verdict = milestone_verdict(result(test=0.95, n=1000))
        assert verdict.startswith("**MET** —")
        assert "lower bound clears" in verdict

    def test_met_on_point_estimate_only(self):
        # 87% over 150 clips: interval reaches well below 85%.
        verdict = milestone_verdict(result(test=0.87, n=150))
        assert verdict.startswith("**MET** (point estimate)")

    def test_not_met(self):
        verdict = milestone_verdict(result(test=0.80))
        assert verdict.startswith("**NOT MET**")

    def test_exactly_target_is_not_met(self):
        # The plan says ">85%", strictly greater.
        assert milestone_verdict(result(test=TARGET_ACCURACY)).startswith("**NOT MET**")


class TestRenderReport:
    def test_full_report_contains_every_section(self):
        text = render_report(all_artifacts())
        for heading in (
            "## Milestone",
            "## Setup",
            "## Results",
            "## Learning curves",
            "## Where it goes wrong",
            "## Hyperparameter sweep",
            "## Limitations",
            "## Reproduce",
        ):
            assert heading in text
        assert "_Pending" not in text.split("## Learning curves")[0]
        assert "train 400, val 120, test 150" in text
        # Selected by val: augmented (0.91) beats tuned (0.90) and plain (0.88).
        assert "| BiGRU + augmentation ★ |" in text
        assert "Augmentation effect on test accuracy: **+2.0%**" in text
        assert "**+19.0%** test accuracy (BiGRU over logistic baseline)" in text
        assert "backhand_2h → backhand (5)" in text
        assert "beginner 85.0%, expert 94.0%" in text

    def test_empty_runs_render_pending_sections(self):
        text = render_report({k: None for k in ARTIFACT_PATHS})
        assert "**PENDING**" in text
        assert text.count("_Pending") == 4
        assert "python -m tennis_analyzer.training.sweep" in text

    def test_error_analysis_alone_renders_without_fold_sizes(self):
        # analysis.json's "folds" holds per-fold metrics, not clip counts; it
        # must not be mistaken for a training run's fold-size summary.
        artifacts = {k: None for k in ARTIFACT_PATHS} | {"error_analysis": analysis()}
        text = render_report(artifacts)
        assert "Fold sizes" not in text
        assert "backhand_2h → backhand (5)" in text
        assert "**PENDING**" in text

    def test_fold_sizes_fall_back_to_the_sweep(self):
        artifacts = {k: None for k in ARTIFACT_PATHS} | {"sweep": sweep()}
        assert "train 400, val 120, test 150" in render_report(artifacts)

    def test_figures_embedded_only_when_provided(self):
        text = render_report(all_artifacts(), {"curves": "figures/learning_curves.png"})
        assert "![Loss and validation-accuracy curves](figures/learning_curves.png)" in text
        assert "test_accuracy.png" not in text

    def test_results_table_has_interval_column(self):
        rows = format_results_table([result(test=0.9, n=100)], None).splitlines()
        assert rows[0].startswith("| model | val acc | test acc | test 95% CI")
        assert "82.6%–94.5%" in rows[2]
        assert "★" not in rows[2]


class TestBuildReport:
    def test_without_figures(self, tmp_path):
        runs = write_runs(tmp_path / "runs", baseline_vs_bigru=day11())
        out = tmp_path / "docs" / "evaluation.md"
        text = build_report(runs, out, figures_dir=None)
        assert out.read_text() == text
        assert "![" not in text

    @needs_matplotlib
    def test_figures_written_and_linked_relative_to_report(self, tmp_path):
        runs = write_runs(tmp_path / "runs", **all_artifacts())
        out = tmp_path / "docs" / "evaluation.md"
        text = build_report(runs, out, figures_dir=tmp_path / "docs" / "figures")
        for name in ("learning_curves.png", "test_accuracy.png", "confusion_matrix.png"):
            png = tmp_path / "docs" / "figures" / name
            assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
            assert f"(figures/{name})" in text

    @needs_matplotlib
    def test_no_figures_for_missing_inputs(self, tmp_path):
        out = tmp_path / "evaluation.md"
        text = build_report(tmp_path / "runs", out, figures_dir=tmp_path / "figures")
        assert not any((tmp_path / "figures").iterdir())
        assert "![" not in text

    def test_cli_prints_verdict(self, tmp_path, capsys):
        runs = write_runs(tmp_path / "runs", augmentation=day12(augmented=(0.91, 0.97)))
        out = tmp_path / "evaluation.md"
        code = main(["--runs-dir", str(runs), "--out", str(out), "--no-figures"])
        assert code == 0
        printed = capsys.readouterr().out
        assert printed.startswith("**MET**")
        assert math.isclose(0.97, float(printed.split("%")[0].split()[-1]) / 100)
        assert out.exists()
