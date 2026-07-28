"""Tests for the StrokeClassifier and training loop.

Skipped automatically where torch isn't installed; CI runs them. The
training tests use a tiny, linearly separable synthetic dataset so a few
CPU epochs suffice to verify learning, early stopping, and checkpointing.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from torch.utils.data import DataLoader, Dataset  # noqa: E402

from tennis_analyzer.data.dataset import N_FEATURES  # noqa: E402
from tennis_analyzer.models import (  # noqa: E402
    StrokeClassifier,
    StrokeClassifierConfig,
    load_model_config,
)
from tennis_analyzer.training import (  # noqa: E402
    TrainingConfig,
    evaluate,
    load_checkpoint,
    load_training_config,
    train,
)

T = 60  # window length


class ToyStrokes(Dataset):
    """Separable synthetic strokes: class k oscillates at frequency k+1."""

    def __init__(self, n_per_class: int = 16, n_classes: int = 4, seed: int = 0):
        rng = np.random.default_rng(seed)
        xs, ys = [], []
        t = np.linspace(0, 2 * np.pi, T)
        for k in range(n_classes):
            for _ in range(n_per_class):
                base = np.sin((k + 1) * t)[:, None] * np.ones((1, N_FEATURES))
                xs.append(base + rng.normal(0, 0.05, (T, N_FEATURES)))
                ys.append(k)
        self.x = torch.tensor(np.stack(xs), dtype=torch.float32)
        self.y = torch.tensor(ys, dtype=torch.int64)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return {"keypoints": self.x[i], "stroke": self.y[i], "expert": torch.tensor(0.0)}


class TestStrokeClassifier:
    def test_output_shapes(self):
        model = StrokeClassifier()
        x = torch.zeros(5, T, N_FEATURES)
        assert model(x).shape == (5, 4)
        assert model.embed(x).shape == (5, model.config.embedding_size)

    def test_unidirectional_embedding_size(self):
        cfg = StrokeClassifierConfig(bidirectional=False)
        model = StrokeClassifier(cfg)
        assert model.embed(torch.zeros(2, T, N_FEATURES)).shape == (2, 128)

    def test_rejects_wrong_input_shape(self):
        with pytest.raises(ValueError, match="expected"):
            StrokeClassifier()(torch.zeros(5, T, 7))

    def test_eval_mode_is_deterministic(self):
        model = StrokeClassifier().eval()
        x = torch.randn(3, T, N_FEATURES)
        assert torch.equal(model(x), model(x))

    def test_gradients_reach_all_parameters(self):
        model = StrokeClassifier()
        loss = model(torch.randn(4, T, N_FEATURES)).sum()
        loss.backward()
        assert all(p.grad is not None for p in model.parameters())

    def test_parameter_count_is_laptop_sized(self):
        n_params = sum(p.numel() for p in StrokeClassifier().parameters())
        assert n_params < 1_000_000  # CPU-trainable by design

    def test_config_loads_from_repo_yaml(self):
        cfg = load_model_config("configs/stroke_classifier.yaml")
        assert cfg.input_size == N_FEATURES
        assert cfg.n_classes == 4

    def test_config_rejects_unknown_keys(self, tmp_path):
        bad = tmp_path / "bad.yaml"
        bad.write_text("model:\n  hidden_size: 64\n  hiden_size: 64\n")
        with pytest.raises(ValueError, match="unknown model config keys"):
            load_model_config(bad)


class TestTrainingLoop:
    def test_learns_separable_data(self, tmp_path):
        model = StrokeClassifier(StrokeClassifierConfig(hidden_size=32, num_layers=1))
        cfg = TrainingConfig(lr=3e-3, batch_size=16, max_epochs=15, patience=15, seed=0)
        history = train(
            model,
            ToyStrokes(seed=0),
            ToyStrokes(seed=1),
            cfg,
            checkpoint_path=tmp_path / "model.pt",
        )
        assert history["val_accuracy"][-1] > 0.9
        assert history["train_loss"][-1] < history["train_loss"][0]

    def test_checkpoint_restores_identical_model(self, tmp_path):
        model = StrokeClassifier(StrokeClassifierConfig(hidden_size=16, num_layers=1))
        cfg = TrainingConfig(batch_size=16, max_epochs=2, patience=5, seed=0)
        train(model, ToyStrokes(), ToyStrokes(seed=1), cfg, checkpoint_path=tmp_path / "m.pt")
        restored, meta = load_checkpoint(tmp_path / "m.pt")
        assert restored.config.hidden_size == 16
        assert "val_loss" in meta and "epoch" in meta
        x = torch.randn(2, T, N_FEATURES)
        model.eval()
        assert torch.allclose(model(x), restored(x), atol=1e-6)

    def test_early_stopping_halts_before_max_epochs(self, tmp_path):
        # lr=0 -> no learning -> val loss never improves after epoch 0.
        model = StrokeClassifier(StrokeClassifierConfig(hidden_size=8, num_layers=1))
        cfg = TrainingConfig(lr=0.0, batch_size=32, max_epochs=50, patience=2, seed=0)
        history = train(
            model,
            ToyStrokes(n_per_class=4),
            ToyStrokes(n_per_class=4, seed=1),
            cfg,
            checkpoint_path=tmp_path / "m.pt",
        )
        assert len(history["val_loss"]) <= 4  # 1 best + patience, well under 50

    def test_evaluate_matches_manual_accuracy(self):
        model = StrokeClassifier(StrokeClassifierConfig(hidden_size=8, num_layers=1)).eval()
        ds = ToyStrokes(n_per_class=4)
        loader = DataLoader(ds, batch_size=8)
        loss, accuracy = evaluate(model, loader)
        preds = model(ds.x).argmax(dim=1)
        assert accuracy == pytest.approx((preds == ds.y).float().mean().item())
        assert loss > 0

    def test_training_config_loads_from_repo_yaml(self):
        cfg = load_training_config("configs/stroke_classifier.yaml")
        assert cfg.patience == 10
        assert cfg.seed == 42
