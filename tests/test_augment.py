"""Tests for the Day 12 augmentation transforms.

Torch-free (plain NumPy), so these run everywhere. Semantics under test:
jitter shifts content and replicates edges, mirroring round-trips, noise
respects the visibility gate, and the Augmenter is reproducible per seed
and never mutates its input.
"""

import numpy as np
import pytest

from tennis_analyzer.data.augment import (
    AugmentConfig,
    Augmenter,
    keypoint_noise,
    load_augment_config,
    temporal_jitter,
)
from tennis_analyzer.pose.landmarks import Landmark

#: Repo config, relative to the repo root (pytest runs from there).
REPO_CONFIG = "configs/stroke_classifier.yaml"

T = 60


def make_window(seed=0):
    """A random (T, 33, 3) window with visibility in (0, 1]."""
    rng = np.random.default_rng(seed)
    window = rng.normal(0, 1, (T, 33, 3)).astype(np.float32)
    window[:, :, 2] = rng.uniform(0.1, 1.0, (T, 33))
    return window


class TestTemporalJitter:
    def test_zero_shift_is_identity_copy(self):
        window = make_window()
        out = temporal_jitter(window, 0)
        np.testing.assert_array_equal(out, window)
        assert out is not window  # always a copy, never an alias

    @pytest.mark.parametrize("shift", [1, 5, -1, -5])
    def test_content_moves_by_shift(self, shift):
        window = make_window()
        out = temporal_jitter(window, shift)
        if shift > 0:
            np.testing.assert_array_equal(out[shift:], window[:-shift])
        else:
            np.testing.assert_array_equal(out[:shift], window[-shift:])

    def test_vacated_frames_replicate_the_edge(self):
        window = make_window()
        forward = temporal_jitter(window, 3)
        for i in range(3):
            np.testing.assert_array_equal(forward[i], window[0])
        backward = temporal_jitter(window, -3)
        for i in range(1, 4):
            np.testing.assert_array_equal(backward[-i], window[-1])

    def test_preserves_shape_dtype_and_input(self):
        window = make_window()
        before = window.copy()
        out = temporal_jitter(window, 7)
        assert out.shape == window.shape and out.dtype == window.dtype
        np.testing.assert_array_equal(window, before)

    @pytest.mark.parametrize("shift", [T, -T, T + 1])
    def test_rejects_shift_as_long_as_window(self, shift):
        with pytest.raises(ValueError, match="shift"):
            temporal_jitter(make_window(), shift)


class TestKeypointNoise:
    def test_perturbs_coordinates_not_visibility(self):
        window = make_window()
        out = keypoint_noise(window, 0.05, np.random.default_rng(1))
        assert not np.array_equal(out[:, :, :2], window[:, :, :2])
        np.testing.assert_array_equal(out[:, :, 2], window[:, :, 2])

    def test_padding_frames_stay_exactly_zero(self):
        window = make_window()
        window[40:] = 0.0  # short-clip padding: coords 0, visibility 0
        out = keypoint_noise(window, 0.05, np.random.default_rng(1))
        np.testing.assert_array_equal(out[40:], 0.0)
        assert not np.array_equal(out[:40, :, :2], window[:40, :, :2])

    def test_noise_magnitude_matches_std(self):
        window = make_window()
        std = 0.05
        out = keypoint_noise(window, std, np.random.default_rng(2))
        residual = (out - window)[:, :, :2].ravel()
        # 3960 samples: the empirical sd should sit within 10% of the target.
        assert abs(residual.std() - std) < 0.1 * std
        assert abs(residual.mean()) < 0.01

    def test_deterministic_given_rng_and_input_untouched(self):
        window = make_window()
        before = window.copy()
        a = keypoint_noise(window, 0.05, np.random.default_rng(3))
        b = keypoint_noise(window, 0.05, np.random.default_rng(3))
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(window, before)


class TestAugmenter:
    def test_same_seed_same_output(self):
        window = make_window()
        a = Augmenter(seed=7)(window)
        b = Augmenter(seed=7)(window)
        np.testing.assert_array_equal(a, b)

    def test_different_calls_differ(self):
        # With noise enabled, two draws from one augmenter almost surely differ.
        augmenter = Augmenter(seed=7)
        window = make_window()
        assert not np.array_equal(augmenter(window), augmenter(window))

    def test_disabled_transforms_are_identity(self):
        config = AugmentConfig(max_shift=0, mirror_prob=0.0, noise_std=0.0)
        window = make_window()
        out = Augmenter(config, seed=7)(window)
        np.testing.assert_array_equal(out, window)
        assert out is not window

    def test_mirror_only_swaps_wrists_and_negates_x(self):
        config = AugmentConfig(max_shift=0, mirror_prob=1.0, noise_std=0.0)
        window = make_window()
        out = Augmenter(config, seed=7)(window)
        np.testing.assert_allclose(
            out[:, Landmark.LEFT_WRIST, 0], -window[:, Landmark.RIGHT_WRIST, 0]
        )
        np.testing.assert_allclose(
            out[:, Landmark.LEFT_WRIST, 1], window[:, Landmark.RIGHT_WRIST, 1]
        )

    def test_never_mutates_input(self):
        window = make_window()
        before = window.copy()
        Augmenter(seed=7)(window)
        np.testing.assert_array_equal(window, before)

    def test_output_dtype_and_shape_stable(self):
        out = Augmenter(seed=7)(make_window())
        assert out.shape == (T, 33, 3)
        assert out.dtype == np.float32


class TestAugmentConfig:
    def test_repo_config_round_trips(self):
        config = load_augment_config(REPO_CONFIG)
        assert config.max_shift >= 0
        assert 0.0 <= config.mirror_prob <= 1.0
        assert config.noise_std >= 0

    def test_missing_section_raises(self, tmp_path):
        path = tmp_path / "c.yaml"
        path.write_text("model: {}\n")
        with pytest.raises(ValueError, match="augmentation"):
            load_augment_config(path)

    def test_unknown_key_raises(self, tmp_path):
        path = tmp_path / "c.yaml"
        path.write_text("augmentation:\n  max_shfit: 3\n")
        with pytest.raises(ValueError, match="max_shfit"):
            load_augment_config(path)

    @pytest.mark.parametrize(
        "kwargs",
        [{"max_shift": -1}, {"mirror_prob": 1.5}, {"mirror_prob": -0.1}, {"noise_std": -0.01}],
    )
    def test_out_of_range_values_raise(self, kwargs):
        with pytest.raises(ValueError):
            AugmentConfig(**kwargs)
