"""Training-time augmentation for cached keypoint windows (Day 12).

With ~500 training windows and a 0.5M-parameter BiGRU, the model's main
enemy is memorization. These transforms enlarge the *effective* dataset by
generating label-preserving variations of each window, each one modeling a
real nuisance factor of the pipeline:

- **Temporal jitter** — shifts the window a few frames earlier or later,
  replicating edge frames. Models the segmenter's imperfect swing-peak
  centering (a wrist-speed peak can land a handful of frames off contact),
  so the classifier can't rely on the swing sitting at exactly frame 30.
- **Horizontal mirroring** — flips ``x`` and swaps left/right landmarks via
  the same permutation normalization uses. Normalization canonicalizes
  every clip to right-handed, but handedness *detection* can be wrong on
  low-visibility clips; mirrored training samples make the model robust to
  a missed canonicalization instead of falling apart on it.
- **Keypoint noise** — Gaussian noise on ``x``/``y`` in torso units,
  modeling pose-estimator jitter (MediaPipe coordinates wobble a few
  percent of body size frame to frame, more on 640x480 THETIS footage).

Everything here is plain NumPy operating on ``(T, 33, 3)`` windows *after*
NaN cleaning: padding frames carry visibility 0, which the noise transform
uses to leave padding untouched. Augmentation applies to the training fold
only — val/test must measure the real data distribution.
"""

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from tennis_analyzer.pose.normalize import mirror_sequence


@dataclass(frozen=True)
class AugmentConfig:
    """Hyperparameters of training-time augmentation.

    Attributes:
        max_shift: Maximum temporal jitter in frames (shift drawn uniformly
            from ``[-max_shift, max_shift]``). 0 disables jitter.
        mirror_prob: Probability of horizontally mirroring a window.
        noise_std: Standard deviation of Gaussian keypoint noise, in torso
            units (coordinates are torso-normalized, so 0.02 is ~2% of
            torso length). 0 disables noise.
    """

    max_shift: int = 4
    mirror_prob: float = 0.5
    noise_std: float = 0.02

    def __post_init__(self) -> None:
        """Validate ranges so a config typo fails at load, not mid-training.

        Raises:
            ValueError: If any field is out of range.
        """
        if self.max_shift < 0:
            raise ValueError(f"max_shift must be >= 0, got {self.max_shift}")
        if not 0.0 <= self.mirror_prob <= 1.0:
            raise ValueError(f"mirror_prob must be in [0, 1], got {self.mirror_prob}")
        if self.noise_std < 0:
            raise ValueError(f"noise_std must be >= 0, got {self.noise_std}")


def load_augment_config(path: Path | str) -> AugmentConfig:
    """Load the ``augmentation:`` section of a YAML config file.

    Args:
        path: YAML file with a top-level ``augmentation`` mapping.

    Returns:
        The parsed config.

    Raises:
        ValueError: If the section is missing or has unknown keys.
    """
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text())
    if "augmentation" not in raw:
        raise ValueError(f"{path} has no 'augmentation' section")
    known = {f.name for f in fields(AugmentConfig)}
    unknown = set(raw["augmentation"]) - known
    if unknown:
        raise ValueError(f"unknown augmentation config keys: {sorted(unknown)}")
    return AugmentConfig(**raw["augmentation"])


def temporal_jitter(keypoints: np.ndarray, shift: int) -> np.ndarray:
    """Shift a window in time, replicating edge frames to keep its length.

    A positive shift moves the swing *later* in the window (as if the
    segmenter had triggered early); negative moves it earlier. Vacated
    frames are filled by replicating the nearest original edge frame, which
    is what a slightly-offset segmentation window would actually contain
    for a player holding their ready/finish position.

    Args:
        keypoints: ``(T, 33, 3)`` window.
        shift: Frames to shift by; ``|shift|`` must be < T.

    Returns:
        New shifted ``(T, 33, 3)`` array; the input is not modified.

    Raises:
        ValueError: If ``|shift|`` is not smaller than the window length.
    """
    if abs(shift) >= len(keypoints):
        raise ValueError(f"|shift| must be < window length {len(keypoints)}, got {shift}")
    if shift == 0:
        return keypoints.copy()
    out = np.empty_like(keypoints)
    if shift > 0:
        out[shift:] = keypoints[:-shift]
        out[:shift] = keypoints[0]
    else:
        out[:shift] = keypoints[-shift:]
        out[shift:] = keypoints[-1]
    return out


def keypoint_noise(keypoints: np.ndarray, std: float, rng: np.random.Generator) -> np.ndarray:
    """Add Gaussian noise to ``x``/``y`` of detected landmarks only.

    Noise is gated by ``visibility > 0``: padding frames and undetected
    landmarks carry visibility 0 (and coordinates 0.0 after NaN cleaning),
    and jittering those would turn "no data" into "noisy fake data". The
    visibility channel itself is never perturbed — it's a confidence, not
    a coordinate.

    Args:
        keypoints: ``(T, 33, 3)`` window (NaN-cleaned).
        std: Noise standard deviation in torso units.
        rng: Source of randomness.

    Returns:
        New noisy ``(T, 33, 3)`` array; the input is not modified.
    """
    out = keypoints.copy()
    detected = keypoints[:, :, 2] > 0  # (T, 33) mask of real observations
    noise = rng.normal(0.0, std, size=keypoints[:, :, :2].shape)
    out[:, :, :2] += (noise * detected[:, :, None]).astype(keypoints.dtype)
    return out


class Augmenter:
    """Random per-window augmentation pipeline for the training fold.

    Applies, in order: temporal jitter (uniform shift), horizontal mirror
    (Bernoulli), and keypoint noise — order matters only for readability
    here, since jitter and mirror commute and noise is i.i.d. per entry.

    Owns its RNG so augmentation randomness is reproducible per seed and
    independent of torch's global RNG (which the training loop seeds and
    consumes for shuffling/dropout).

    Attributes:
        config: The augmentation hyperparameters.
    """

    def __init__(self, config: AugmentConfig | None = None, seed: int = 42) -> None:
        """Set up the pipeline.

        Args:
            config: Augmentation hyperparameters; defaults to
                :class:`AugmentConfig` defaults.
            seed: Seed for this augmenter's private RNG.
        """
        self.config = config or AugmentConfig()
        self._rng = np.random.default_rng(seed)

    def __call__(self, keypoints: np.ndarray) -> np.ndarray:
        """Return a randomly augmented copy of one window.

        Args:
            keypoints: ``(T, 33, 3)`` NaN-cleaned window.

        Returns:
            New augmented ``(T, 33, 3)`` array; the input is not modified.
        """
        cfg = self.config
        if cfg.max_shift > 0:
            shift = int(self._rng.integers(-cfg.max_shift, cfg.max_shift + 1))
            keypoints = temporal_jitter(keypoints, shift)
        else:
            keypoints = keypoints.copy()
        if cfg.mirror_prob > 0 and self._rng.random() < cfg.mirror_prob:
            keypoints = mirror_sequence(keypoints)
        if cfg.noise_std > 0:
            keypoints = keypoint_noise(keypoints, cfg.noise_std, self._rng)
        return keypoints
