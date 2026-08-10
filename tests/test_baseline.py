"""Tests for the NumPy logistic-regression baseline.

Deliberately torch-free: the baseline is the one model in the project that
must run (and be testable) in any environment, since it's the control the
BiGRU is compared against.
"""

import numpy as np
import pytest

from tennis_analyzer.training import BaselineConfig, LogisticBaseline, load_baseline_config
from tennis_analyzer.training.baseline import cross_entropy, softmax


def make_blobs(n_per_class=30, n_classes=3, n_features=20, spread=0.3, seed=0):
    """Well-separated Gaussian blobs: class k centered at unit vector e_k * 3."""
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for k in range(n_classes):
        center = np.zeros(n_features)
        center[k] = 3.0
        xs.append(center + rng.normal(0, spread, (n_per_class, n_features)))
        ys.append(np.full(n_per_class, k))
    return np.concatenate(xs), np.concatenate(ys).astype(np.int64)


class TestSoftmaxAndLoss:
    def test_softmax_rows_sum_to_one(self):
        probs = softmax(np.random.default_rng(0).normal(size=(5, 4)))
        assert probs.shape == (5, 4)
        np.testing.assert_allclose(probs.sum(axis=1), 1.0)

    def test_softmax_is_stable_for_huge_logits(self):
        probs = softmax(np.array([[1e4, 0.0], [-1e4, 0.0]]))
        assert np.isfinite(probs).all()
        assert probs[0, 0] == pytest.approx(1.0)

    def test_cross_entropy_of_confident_correct_prediction_is_small(self):
        probs = np.array([[0.999, 0.001], [0.001, 0.999]])
        assert cross_entropy(probs, np.array([0, 1])) < 0.01

    def test_cross_entropy_survives_zero_probability(self):
        probs = np.array([[1.0, 0.0]])
        assert np.isfinite(cross_entropy(probs, np.array([1])))


class TestLogisticBaseline:
    def test_learns_separable_blobs(self):
        x_train, y_train = make_blobs(seed=0)
        x_val, y_val = make_blobs(seed=1)
        history = LogisticBaseline().fit(x_train, y_train, x_val, y_val)
        assert history["val_accuracy"][-1] > 0.95
        assert history["train_loss"][-1] < history["train_loss"][0]

    def test_fit_is_deterministic(self):
        x_train, y_train = make_blobs(seed=0)
        x_val, y_val = make_blobs(seed=1)
        a, b = LogisticBaseline(), LogisticBaseline()
        a.fit(x_train, y_train, x_val, y_val)
        b.fit(x_train, y_train, x_val, y_val)
        np.testing.assert_array_equal(a.weights, b.weights)
        np.testing.assert_array_equal(a.bias, b.bias)

    def test_constant_feature_does_not_produce_nan(self):
        x_train, y_train = make_blobs(seed=0)
        x_val, y_val = make_blobs(seed=1)
        x_train[:, -1] = 7.0  # zero variance, like a never-detected landmark
        x_val[:, -1] = 7.0
        model = LogisticBaseline(BaselineConfig(max_epochs=50))
        model.fit(x_train, y_train, x_val, y_val)
        assert np.isfinite(model.weights).all()
        assert np.isfinite(model.predict_proba(x_val)).all()

    def test_early_stopping_halts_before_max_epochs(self):
        # lr=0 -> nothing improves after the first epoch -> patience kicks in.
        x_train, y_train = make_blobs(n_per_class=10)
        x_val, y_val = make_blobs(n_per_class=10, seed=1)
        cfg = BaselineConfig(lr=0.0, max_epochs=200, patience=3)
        history = LogisticBaseline(cfg).fit(x_train, y_train, x_val, y_val)
        assert len(history["val_loss"]) <= 5  # 1 best + patience, well under 200

    def test_best_validation_weights_are_restored(self):
        x_train, y_train = make_blobs(seed=0)
        x_val, y_val = make_blobs(seed=1)
        model = LogisticBaseline(BaselineConfig(max_epochs=100))
        history = model.fit(x_train, y_train, x_val, y_val)
        # The kept model must reproduce the best epoch's validation loss.
        val_loss, _ = model.evaluate(x_val, y_val)
        assert val_loss == pytest.approx(min(history["val_loss"]), abs=1e-9)

    def test_predict_shapes_and_agreement(self):
        x_train, y_train = make_blobs(seed=0)
        x_val, y_val = make_blobs(seed=1)
        model = LogisticBaseline(BaselineConfig(max_epochs=50))
        model.fit(x_train, y_train, x_val, y_val)
        probs = model.predict_proba(x_val)
        assert probs.shape == (len(x_val), 3)
        np.testing.assert_array_equal(model.predict(x_val), probs.argmax(axis=1))

    def test_n_classes_can_exceed_labels_present(self):
        x_train, y_train = make_blobs(n_classes=2, seed=0)
        x_val, y_val = make_blobs(n_classes=2, seed=1)
        model = LogisticBaseline(BaselineConfig(max_epochs=20))
        model.fit(x_train, y_train, x_val, y_val, n_classes=4)
        assert model.predict_proba(x_val).shape == (len(x_val), 4)

    def test_unfitted_predict_raises(self):
        with pytest.raises(RuntimeError, match="not fitted"):
            LogisticBaseline().predict(np.zeros((2, 3)))

    def test_mismatched_shapes_raise(self):
        y4, y2 = np.zeros(4, dtype=int), np.zeros(2, dtype=int)
        with pytest.raises(ValueError, match="bad training shapes"):
            LogisticBaseline().fit(np.zeros((4, 3)), np.zeros(5, dtype=int), np.zeros((2, 3)), y2)
        with pytest.raises(ValueError, match="feature dims differ"):
            LogisticBaseline().fit(np.zeros((4, 3)), y4, np.zeros((2, 7)), y2)


class TestBaselineConfig:
    def test_loads_from_repo_yaml(self):
        cfg = load_baseline_config("configs/stroke_classifier.yaml")
        assert cfg.lr == 0.1
        assert cfg.patience == 20

    def test_rejects_unknown_keys(self, tmp_path):
        bad = tmp_path / "bad.yaml"
        bad.write_text("baseline:\n  lr: 0.1\n  learning_rate: 0.1\n")
        with pytest.raises(ValueError, match="unknown baseline config keys"):
            load_baseline_config(bad)

    def test_missing_section_raises(self, tmp_path):
        bad = tmp_path / "bad.yaml"
        bad.write_text("model:\n  hidden_size: 8\n")
        with pytest.raises(ValueError, match="no 'baseline' section"):
            load_baseline_config(bad)
