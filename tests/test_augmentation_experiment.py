"""Tests for the Day 12 augmentation experiment runner.

Skipped where torch isn't installed; CI runs them. Reuses the synthetic
separable cache from the Day 11 experiment tests so both arms train to
well above chance in seconds on CPU.
"""

import json

import pytest

torch = pytest.importorskip("torch")

from tennis_analyzer.data.augment import AugmentConfig, Augmenter  # noqa: E402
from tennis_analyzer.data.dataset import N_FEATURES, make_datasets  # noqa: E402
from tennis_analyzer.data.thetis import V1_CLASSES  # noqa: E402
from tennis_analyzer.training.augmentation_experiment import (  # noqa: E402
    format_comparison,
    run_augmentation_experiment,
)
from test_experiment import ACTORS, make_cache  # noqa: E402

T = 60


def write_tiny_config(path):
    """A config small enough that both training arms run in seconds on CPU."""
    path.write_text(
        "model:\n"
        "  input_size: 99\n"
        "  hidden_size: 16\n"
        "  num_layers: 1\n"
        "  dropout: 0.0\n"
        "  n_classes: 4\n"
        "  bidirectional: true\n"
        "training:\n"
        "  lr: 0.003\n"
        "  weight_decay: 0.0001\n"
        "  batch_size: 16\n"
        "  max_epochs: 6\n"
        "  patience: 6\n"
        "  seed: 42\n"
        "augmentation:\n"
        "  max_shift: 3\n"
        "  mirror_prob: 0.5\n"
        "  noise_std: 0.02\n"
    )
    return path


class TestAugmentedDataset:
    def test_train_fold_is_augmented_val_test_are_not(self, tmp_path):
        cache = make_cache(tmp_path / "cache", n_reps=1)
        augment = Augmenter(AugmentConfig(max_shift=0, mirror_prob=0.0, noise_std=0.1), seed=1)
        plain = make_datasets(cache, seed=42)
        augmented = make_datasets(cache, seed=42, augment=augment)

        # Same folds (same seed), same shapes either way.
        assert [len(augmented[f]) for f in ("train", "val", "test")] == [
            len(plain[f]) for f in ("train", "val", "test")
        ]
        item = augmented["train"][0]
        assert item["keypoints"].shape == (T, N_FEATURES)

        # Train differs from cache; val/test are byte-identical to it.
        assert not torch.equal(augmented["train"][0]["keypoints"], plain["train"][0]["keypoints"])
        for fold in ("val", "test"):
            assert torch.equal(augmented[fold][0]["keypoints"], plain[fold][0]["keypoints"])

    def test_augmentation_leaves_labels_alone(self, tmp_path):
        cache = make_cache(tmp_path / "cache", n_reps=1)
        augment = Augmenter(seed=1)
        plain = make_datasets(cache, seed=42)
        augmented = make_datasets(cache, seed=42, augment=augment)
        for i in range(len(plain["train"])):
            assert augmented["train"][i]["stroke"] == plain["train"][i]["stroke"]
            assert augmented["train"][i]["expert"] == plain["train"][i]["expert"]

    def test_epochs_see_fresh_variations(self, tmp_path):
        cache = make_cache(tmp_path / "cache", n_reps=1)
        augmented = make_datasets(cache, seed=42, augment=Augmenter(seed=1))
        first = augmented["train"][0]["keypoints"]
        second = augmented["train"][0]["keypoints"]  # same clip, new draw
        assert not torch.equal(first, second)


class TestRunAugmentationExperiment:
    def test_end_to_end_comparison(self, tmp_path):
        cache = make_cache(tmp_path / "cache")
        config = write_tiny_config(tmp_path / "config.yaml")
        out_dir = tmp_path / "out"

        metrics = run_augmentation_experiment(
            cache,
            config_path=config,
            out_dir=out_dir,
            checkpoint_dir=tmp_path / "models",
            log_dir=None,
        )

        # Metrics were persisted and round-trip identically.
        on_disk = json.loads((out_dir / "metrics.json").read_text())
        assert on_disk == metrics

        # Every clip landed in exactly one fold.
        assert sum(metrics["folds"].values()) == len(ACTORS) * len(V1_CLASSES) * 2

        for arm in ("plain", "augmented"):
            for metric in ("val_accuracy", "test_accuracy"):
                assert 0.0 <= metrics[arm][metric] <= 1.0
            assert metrics[arm]["test_loss"] > 0
            assert metrics[arm]["epochs_trained"] >= 1
            assert metrics[arm]["best_epoch"] < metrics[arm]["epochs_trained"]
            assert len(metrics[arm]["history"]["val_loss"]) == metrics[arm]["epochs_trained"]

        # Both checkpoints exist and are distinct files.
        assert (tmp_path / "models" / "stroke_classifier.pt").exists()
        assert (tmp_path / "models" / "stroke_classifier_aug.pt").exists()
        assert metrics["plain"]["checkpoint"] != metrics["augmented"]["checkpoint"]

        # The recorded augmentation settings echo the config.
        assert metrics["augmentation"] == {
            "max_shift": 3,
            "mirror_prob": 0.5,
            "noise_std": 0.02,
        }

    def test_plain_arm_reproduces_day11_training(self, tmp_path):
        """Same seed + no augmentation must equal the Day 11 configuration."""
        cache = make_cache(tmp_path / "cache", n_reps=1)
        config = write_tiny_config(tmp_path / "config.yaml")

        a = run_augmentation_experiment(
            cache, config_path=config, out_dir=tmp_path / "a", checkpoint_dir=tmp_path / "ma"
        )
        b = run_augmentation_experiment(
            cache, config_path=config, out_dir=tmp_path / "b", checkpoint_dir=tmp_path / "mb"
        )
        # Fully seeded: the plain arm is bit-for-bit repeatable across runs.
        assert a["plain"]["val_loss"] == b["plain"]["val_loss"]
        assert a["plain"]["test_accuracy"] == b["plain"]["test_accuracy"]

    def test_format_comparison_renders_both_arms(self):
        metrics = {
            "seed": 42,
            "augmentation": {"max_shift": 4, "mirror_prob": 0.5, "noise_std": 0.02},
            "folds": {"train": 10, "val": 2, "test": 2},
            "plain": {
                "epochs_trained": 5,
                "best_epoch": 3,
                "val_loss": 0.5,
                "val_accuracy": 0.9,
                "test_loss": 0.6,
                "test_accuracy": 0.80,
            },
            "augmented": {
                "epochs_trained": 7,
                "best_epoch": 6,
                "val_loss": 0.4,
                "val_accuracy": 0.92,
                "test_loss": 0.5,
                "test_accuracy": 0.85,
            },
        }
        table = format_comparison(metrics)
        assert "plain" in table and "augmented" in table
        assert "80.0%" in table and "85.0%" in table
        assert "+5.0%" in table  # the headline delta
        assert "seed 42" in table
