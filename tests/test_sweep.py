"""Tests for the Day 13 tuning sweep.

Grid expansion and config validation are torch-free; the end-to-end trial
loop is marked and skips without torch (CI runs it). The property that
matters most is the selection rule: winners are picked on validation, and
the test fold is touched exactly once.
"""

import importlib.util
import json

import pytest

from tennis_analyzer.training.sweep import (
    DEFAULT_CONFIG,
    format_sweep,
    iter_grid,
    load_optional_augment_config,
    load_sweep_grid,
    split_overrides,
    trial_name,
)

needs_torch = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="torch is not installed"
)

TINY_SWEEP = "sweep:\n  hidden_size: [8, 16]\n"


class TestLoadSweepGrid:
    def test_repo_config_grid_is_small_and_valid(self):
        grid = load_sweep_grid(DEFAULT_CONFIG)
        assert set(grid) == {"hidden_size", "dropout", "lr"}
        # The guard in run_sweep refuses anything larger by default.
        assert len(iter_grid(grid)) <= 12

    def test_missing_section_rejected(self, tmp_path):
        path = tmp_path / "c.yaml"
        path.write_text("model:\n  hidden_size: 8\n")
        with pytest.raises(ValueError, match="no 'sweep' section"):
            load_sweep_grid(path)

    def test_unsweepable_parameter_rejected(self, tmp_path):
        path = tmp_path / "c.yaml"
        path.write_text("sweep:\n  hiden_size: [8]\n")  # typo, not a real field
        with pytest.raises(ValueError, match="unsweepable parameters"):
            load_sweep_grid(path)

    def test_scalar_or_empty_values_rejected(self, tmp_path):
        path = tmp_path / "c.yaml"
        path.write_text("sweep:\n  hidden_size: 64\n")
        with pytest.raises(ValueError, match="non-empty list"):
            load_sweep_grid(path)
        path.write_text("sweep:\n  hidden_size: []\n")
        with pytest.raises(ValueError, match="non-empty list"):
            load_sweep_grid(path)


class TestOptionalAugmentConfig:
    def test_repo_config_has_the_day12_recipe(self):
        config = load_optional_augment_config(DEFAULT_CONFIG)
        assert config is not None
        assert config.mirror_prob == 0.5

    def test_missing_section_means_no_augmentation(self, tmp_path):
        path = tmp_path / "c.yaml"
        path.write_text("sweep:\n  hidden_size: [8]\n")
        assert load_optional_augment_config(path) is None

    def test_malformed_section_still_fails_loudly(self, tmp_path):
        path = tmp_path / "c.yaml"
        path.write_text("augmentation:\n  max_shfit: 4\n")  # typo
        with pytest.raises(ValueError, match="unknown augmentation config keys"):
            load_optional_augment_config(path)


class TestIterGrid:
    def test_full_cartesian_product_in_deterministic_order(self):
        grid = {"lr": [0.1, 0.01], "dropout": [0.3, 0.5]}
        combos = iter_grid(grid)
        assert combos == [
            {"dropout": 0.3, "lr": 0.1},
            {"dropout": 0.3, "lr": 0.01},
            {"dropout": 0.5, "lr": 0.1},
            {"dropout": 0.5, "lr": 0.01},
        ]
        assert iter_grid(grid) == combos  # stable across calls

    def test_empty_grid_means_train_the_config_as_written(self):
        assert iter_grid({}) == [{}]

    def test_overrides_route_to_the_right_config(self):
        model, training = split_overrides({"hidden_size": 64, "lr": 0.01})
        assert model == {"hidden_size": 64}
        assert training == {"lr": 0.01}

    def test_trial_names_are_stable_and_filesystem_safe(self):
        assert trial_name({}) == "baseline"
        name = trial_name({"lr": 0.001, "hidden_size": 64})
        assert name == "hidden_size64_lr0.001"
        assert "/" not in name and " " not in name


@needs_torch
class TestRunSweep:
    def test_selects_on_val_and_reports_test_once(self, tmp_path):
        from helpers_cache import make_cache, write_tiny_config
        from tennis_analyzer.training.sweep import run_sweep

        cache = make_cache(tmp_path / "cache", n_reps=1)
        config = write_tiny_config(tmp_path / "config.yaml", extra_sections=TINY_SWEEP)
        out_dir = tmp_path / "out"
        best_checkpoint = tmp_path / "models" / "tuned.pt"

        summary = run_sweep(
            cache,
            config_path=config,
            out_dir=out_dir,
            best_checkpoint=best_checkpoint,
        )

        assert [t["trial"] for t in summary["trials"]] == ["hidden_size8", "hidden_size16"]
        for trial in summary["trials"]:
            # Trials are scored on validation only - no test numbers leak in.
            assert "test_accuracy" not in trial
            assert 0.0 <= trial["val_accuracy"] <= 1.0
        best = summary["best"]
        assert best["val_accuracy"] == max(t["val_accuracy"] for t in summary["trials"])
        assert "test_accuracy" in best
        assert best_checkpoint.exists()
        assert (out_dir / "sweep.json").exists()
        assert json.loads((out_dir / "sweep.json").read_text()) == summary

    def test_augmented_sweep_records_recipe_and_is_reproducible(self, tmp_path):
        from helpers_cache import make_cache, write_tiny_config
        from tennis_analyzer.training.sweep import run_sweep

        cache = make_cache(tmp_path / "cache", n_reps=1)
        config = write_tiny_config(
            tmp_path / "config.yaml",
            extra_sections=TINY_SWEEP
            + "augmentation:\n  max_shift: 2\n  mirror_prob: 0.5\n  noise_std: 0.02\n",
        )
        runs = [
            run_sweep(
                cache,
                config_path=config,
                out_dir=tmp_path / f"out{i}",
                best_checkpoint=tmp_path / f"tuned{i}.pt",
            )
            for i in range(2)
        ]
        assert runs[0]["augmentation"] == {"max_shift": 2, "mirror_prob": 0.5, "noise_std": 0.02}
        # Fresh, identically seeded Augmenter per trial -> bit-exact reruns.
        for a, b in zip(runs[0]["trials"], runs[1]["trials"], strict=True):
            assert a["val_loss"] == b["val_loss"]

        plain = run_sweep(
            cache,
            config_path=config,
            out_dir=tmp_path / "plain",
            best_checkpoint=tmp_path / "plain.pt",
            augment=False,
        )
        assert plain["augmentation"] is None

    def test_oversized_grid_refuses_to_run(self, tmp_path):
        from helpers_cache import make_cache, write_tiny_config
        from tennis_analyzer.training.sweep import run_sweep

        cache = make_cache(tmp_path / "cache", n_reps=1)
        config = write_tiny_config(
            tmp_path / "config.yaml",
            extra_sections="sweep:\n  hidden_size: [8, 16]\n  dropout: [0.0, 0.1]\n",
        )
        with pytest.raises(ValueError, match="above max_trials"):
            run_sweep(cache, config_path=config, out_dir=tmp_path / "out", max_trials=3)

    def test_formatted_table_ranks_best_first(self, tmp_path):
        summary = {
            "trials": [
                {
                    "trial": "a",
                    "val_accuracy": 0.5,
                    "val_loss": 1.0,
                    "best_epoch": 1,
                    "epochs_trained": 3,
                },
                {
                    "trial": "b",
                    "val_accuracy": 0.9,
                    "val_loss": 0.2,
                    "best_epoch": 2,
                    "epochs_trained": 3,
                },
            ],
            "best": {"trial": "b", "test_accuracy": 0.8, "test_loss": 0.3},
        }
        table = format_sweep(summary)
        assert table.index("| b |") < table.index("| a |")
        assert "Selected `b`" in table
