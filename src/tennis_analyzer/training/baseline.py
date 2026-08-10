"""Logistic-regression baseline over flattened keypoint windows.

The Day 11 control experiment: before trusting the BiGRU's numbers, show
what a linear model achieves on the *exact same* folds. A stroke window is
``(60, 99)`` of normalized pose — flattened to 5,940 features, that's well
within multinomial logistic regression territory. If the BiGRU can't beat
this clearly, the temporal architecture isn't earning its parameters.

Implemented in plain NumPy rather than scikit-learn: it's ~50 lines of
softmax regression, adds no dependency, and (unlike the torch stack) runs
anywhere the test suite runs. Full-batch gradient descent is entirely
adequate at this scale (~500 windows x 5,940 features), and zero-init
weights make every fit bit-for-bit reproducible with no RNG at all.

Mirrors the neural training loop where it matters for a fair comparison:
same cross-entropy objective, L2 regularization, and early stopping on
validation loss with best-weights restore.
"""

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import yaml

#: Floor for per-feature standard deviations. Constant features (e.g. the
#: visibility channel of a landmark that is never detected) get std 0;
#: dividing by 1 instead leaves them harmlessly at zero after centering.
_STD_FLOOR: float = 1e-8


@dataclass(frozen=True)
class BaselineConfig:
    """Hyperparameters of the logistic-regression baseline.

    Attributes:
        lr: Gradient-descent step size.
        l2: L2 penalty on the weight matrix (bias excluded, like torch's
            ``weight_decay`` convention for a fair comparison).
        max_epochs: Upper bound on full-batch gradient steps.
        patience: Epochs without val-loss improvement before stopping.
    """

    lr: float = 0.1
    l2: float = 1e-4
    max_epochs: int = 500
    patience: int = 20


def load_baseline_config(path: Path | str) -> BaselineConfig:
    """Load the ``baseline:`` section of a YAML config file.

    Follows the repo convention: unknown keys are rejected so a typo'd
    hyperparameter fails loudly instead of silently defaulting.

    Args:
        path: YAML file with a top-level ``baseline`` mapping.

    Returns:
        The parsed config.

    Raises:
        ValueError: If the section is missing or has unknown keys.
    """
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text())
    if "baseline" not in raw:
        raise ValueError(f"{path} has no 'baseline' section")
    known = {f.name for f in fields(BaselineConfig)}
    unknown = set(raw["baseline"]) - known
    if unknown:
        raise ValueError(f"unknown baseline config keys: {sorted(unknown)}")
    return BaselineConfig(**raw["baseline"])


def softmax(logits: np.ndarray) -> np.ndarray:
    """Row-wise softmax with the max-shift trick for numerical stability.

    Args:
        logits: ``(N, K)`` unnormalized scores.

    Returns:
        ``(N, K)`` probabilities, each row summing to 1.
    """
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def cross_entropy(probs: np.ndarray, y: np.ndarray) -> float:
    """Mean negative log-likelihood of the true classes.

    Args:
        probs: ``(N, K)`` predicted probabilities.
        y: ``(N,)`` integer class labels.

    Returns:
        Mean cross-entropy over the batch.
    """
    picked = probs[np.arange(len(y)), y]
    return float(-np.log(np.clip(picked, 1e-12, None)).mean())


class LogisticBaseline:
    """Multinomial logistic regression on standardized, flattened windows.

    Feature standardization (mean/std from the *training* fold only) is
    fitted alongside the weights, so ``predict`` on val/test data applies
    the training statistics — no leakage.

    Attributes:
        config: The hyperparameters this instance was built with.
        weights: ``(D, K)`` weight matrix after :meth:`fit`.
        bias: ``(K,)`` bias vector after :meth:`fit`.
    """

    def __init__(self, config: BaselineConfig | None = None) -> None:
        """Build an unfitted baseline.

        Args:
            config: Hyperparameters; defaults to :class:`BaselineConfig`.
        """
        self.config = config or BaselineConfig()
        self.weights: np.ndarray | None = None
        self.bias: np.ndarray | None = None
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None

    def _standardize(self, x: np.ndarray) -> np.ndarray:
        """Apply the training fold's feature statistics.

        Args:
            x: ``(N, D)`` raw features.

        Returns:
            ``(N, D)`` standardized features.
        """
        assert self._mean is not None and self._std is not None
        return (x - self._mean) / self._std

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
        n_classes: int | None = None,
    ) -> dict[str, list[float]]:
        """Fit by full-batch gradient descent with early stopping.

        Deterministic: weights start at zero (the softmax-regression loss is
        convex, so initialization only affects the path, not the optimum)
        and no randomness enters the procedure.

        Args:
            x_train: ``(N, D)`` training features.
            y_train: ``(N,)`` integer labels.
            x_val: ``(M, D)`` validation features (drives early stopping).
            y_val: ``(M,)`` integer labels.
            n_classes: Size of the label space; inferred from the labels
                when ``None`` (pass explicitly if a fold may miss a class).

        Returns:
            Per-epoch history: ``train_loss``, ``val_loss``, ``val_accuracy``.

        Raises:
            ValueError: If shapes are inconsistent.
        """
        if x_train.ndim != 2 or len(x_train) != len(y_train):
            raise ValueError(f"bad training shapes: {x_train.shape} vs {y_train.shape}")
        if x_val.shape[1] != x_train.shape[1]:
            raise ValueError(f"feature dims differ: {x_train.shape[1]} vs {x_val.shape[1]}")
        cfg = self.config
        k = n_classes or int(max(y_train.max(), y_val.max())) + 1

        self._mean = x_train.mean(axis=0)
        self._std = np.maximum(x_train.std(axis=0), _STD_FLOOR)
        xt, xv = self._standardize(x_train), self._standardize(x_val)
        # One-hot targets once, outside the loop.
        onehot = np.eye(k)[y_train]

        self.weights = np.zeros((x_train.shape[1], k))
        self.bias = np.zeros(k)
        best = (np.inf, self.weights.copy(), self.bias.copy())
        epochs_since_best = 0
        history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_accuracy": []}

        for _ in range(cfg.max_epochs):
            probs = softmax(xt @ self.weights + self.bias)
            train_loss = cross_entropy(probs, y_train)
            # d(mean CE)/d(logits) = (p - onehot) / N, chained through x.
            grad_logits = (probs - onehot) / len(y_train)
            self.weights -= cfg.lr * (xt.T @ grad_logits + cfg.l2 * self.weights)
            self.bias -= cfg.lr * grad_logits.sum(axis=0)

            val_probs = softmax(xv @ self.weights + self.bias)
            val_loss = cross_entropy(val_probs, y_val)
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_accuracy"].append(float((val_probs.argmax(axis=1) == y_val).mean()))

            if val_loss < best[0]:
                best = (val_loss, self.weights.copy(), self.bias.copy())
                epochs_since_best = 0
            else:
                epochs_since_best += 1
                if epochs_since_best >= cfg.patience:
                    break  # early stop, mirroring the neural loop's rule

        _, self.weights, self.bias = best  # always keep the best-validation model
        return history

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Predict class probabilities.

        Args:
            x: ``(N, D)`` raw (unstandardized) features.

        Returns:
            ``(N, K)`` probabilities.

        Raises:
            RuntimeError: If called before :meth:`fit`.
        """
        if self.weights is None or self.bias is None:
            raise RuntimeError("baseline is not fitted - call fit() first")
        return softmax(self._standardize(x) @ self.weights + self.bias)

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict class labels.

        Args:
            x: ``(N, D)`` raw features.

        Returns:
            ``(N,)`` integer labels.
        """
        return self.predict_proba(x).argmax(axis=1)

    def evaluate(self, x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        """Compute loss and accuracy on a labeled set.

        Args:
            x: ``(N, D)`` raw features.
            y: ``(N,)`` integer labels.

        Returns:
            Tuple of ``(cross_entropy, accuracy)``.
        """
        probs = self.predict_proba(x)
        return cross_entropy(probs, y), float((probs.argmax(axis=1) == y).mean())
