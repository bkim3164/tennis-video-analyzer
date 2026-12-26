"""Tests for the Day 11 experiment runner.

Skipped where torch isn't installed; CI runs them. Uses a synthetic cache
written through the real ``write_index`` path, with class-dependent signals
separable enough that both models beat chance in a few epochs.
"""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tennis_analyzer.data.dataset import N_FEATURES, make_datasets  # noqa: E402
from tennis_analyzer.data.preprocess import write_index  # noqa: E402
from tennis_analyzer.data.thetis import CLASS_TO_TOKEN, V1_CLASSES  # noqa: E402
from tennis_analyzer.training.experiment import (  # noqa: E402
    dataset_to_arrays,
    format_comparison,
    run_experiment,
)

T = 60
# 8 beginners + 8 experts so the stratified split gives every fold both groups.
ACTORS = tuple(range(1, 9)) + tuple(range(40, 48))


def make_cache(cache_dir, n_reps=2, seed=0):
    """Write a synthetic-but-realistic npz cache: class k pulses at frequency k+1."""
    rng = np.random.default_rng(seed)
    cache_dir.mkdir(parents=True)
    t = np.linspace(0, 2 * np.pi, T)
    for actor in ACTORS:
        for k, stroke in enumerate(V1_CLASSES):
            for rep in range(1, n_reps + 1):
                keypoints = np.ones((T, 33, 3), dtype=np.float32)
                # Plant the class signal in the x-coordinates of every landmark.
                keypoints[:, :, 0] = np.sin((k + 1) * t)[:, None] + rng.normal(0, 0.05, (T, 33))
                keypoints[:, :, 1] = rng.normal(0, 0.05, (T, 33))
                np.savez_compressed(
                    cache_dir / f"p{actor}_{CLASS_TO_TOKEN[stroke]}_s{rep}.npz",
                    keypoints=keypoints,
                    clip_id=f"p{actor}_{CLASS_TO_TOKEN[stroke]}_s{rep}",
                    stroke=str(stroke),
                    actor=actor,
                    is_expert=actor > 31,
                    dominant_hand="right",
                    mirrored=False,
                    scale=1.0,
                    n_source_frames=T,
                    peak_frame=T // 2,
                )
    write_index(cache_dir)
    return cache_dir


def write_tiny_config(path):
    """A config small enough that the whole experiment runs in seconds on CPU."""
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
        "  max_epochs: 8\n"
        "  patience: 8\n"
        "  seed: 42\n"
        "baseline:\n"
        "  lr: 0.1\n"
        "  l2: 0.0001\n"
        "  max_epochs: 100\n"
        "  patience: 10\n"
    )
    return path


class TestDatasetToArrays:
    def test_shapes_dtypes_and_labels(self, tmp_path):
        cache = make_cache(tmp_path / "cache", n_reps=1)
        datasets = make_datasets(cache, seed=42)
        x, y = dataset_to_arrays(datasets["train"])
        assert x.shape == (len(datasets["train"]), T * N_FEATURES)
        assert x.dtype == np.float32
        assert y.dtype == np.int64
        assert set(y) <= {0, 1, 2, 3}


class TestRunExperiment:
    def test_end_to_end_comparison(self, tmp_path):
        cache = make_cache(tmp_path / "cache")
        config = write_tiny_config(tmp_path / "config.yaml")
        out_dir = tmp_path / "out"

        metrics = run_experiment(
            cache,
            config_path=config,
            out_dir=out_dir,
            checkpoint_path=tmp_path / "model.pt",
            log_dir=None,
        )

        # Metrics were persisted and round-trip identically.
        on_disk = json.loads((out_dir / "metrics.json").read_text())
        assert on_disk == metrics

        # Every clip landed in exactly one fold.
        assert sum(metrics["folds"].values()) == len(ACTORS) * len(V1_CLASSES) * 2

        for key in ("bigru", "baseline"):
            for metric in ("val_accuracy", "test_accuracy"):
                assert 0.0 <= metrics[key][metric] <= 1.0
            # The baseline can fit this toy data perfectly, giving a loss of 0.
            assert metrics[key]["test_loss"] >= 0
            assert metrics[key]["epochs_trained"] >= 1
            # Curves are persisted for the Day 14 report, one point per epoch.
            history = metrics[key]["history"]
            assert set(history) == {"train_loss", "val_loss", "val_accuracy"}
            assert all(len(v) == metrics[key]["epochs_trained"] for v in history.values())

        # The planted signal is linearly separable after flattening - the
        # baseline must clear chance (0.25) by a wide margin.
        assert metrics["baseline"]["test_accuracy"] > 0.5
        # The BiGRU checkpoint evaluated is the best-val one.
        assert metrics["bigru"]["best_epoch"] < metrics["bigru"]["epochs_trained"]

    def test_format_comparison_renders_both_models(self):
        metrics = {
            "seed": 42,
            "folds": {"train": 10, "val": 2, "test": 2},
            "bigru": {
                "epochs_trained": 5,
                "best_epoch": 3,
                "val_loss": 0.5,
                "val_accuracy": 0.9,
                "test_loss": 0.6,
                "test_accuracy": 0.85,
            },
            "baseline": {
                "epochs_trained": 40,
                "val_loss": 0.9,
                "val_accuracy": 0.7,
                "test_loss": 1.0,
                "test_accuracy": 0.65,
            },
        }
        table = format_comparison(metrics)
        assert "BiGRU" in table and "logistic baseline" in table
        assert "85.0%" in table and "65.0%" in table
        assert "seed 42" in table
