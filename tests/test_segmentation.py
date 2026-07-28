"""Tests for stroke segmentation.

Synthetic sequences with wrist-speed bursts at known frames give exact ground
truth for peak locations, separation merging, and window placement.
"""

import numpy as np
import pytest

from tennis_analyzer.pose import N_LANDMARKS, Landmark
from tennis_analyzer.segmentation import (
    WINDOW_LENGTH,
    extract_stroke_windows,
    extract_window,
    find_stroke_peaks,
    segment_strokes,
    smooth_speed,
    wrist_speed,
)

FPS = 30.0


def make_sequence(n_frames: int) -> np.ndarray:
    """A static figure: all landmarks fixed, full visibility."""
    kps = np.zeros((n_frames, N_LANDMARKS, 3), dtype=np.float32)
    kps[:, :, 2] = 1.0
    return kps


def add_stroke(kps: np.ndarray, peak_frame: int, amplitude: float = 0.6, half_width: int = 8):
    """Sweep the right wrist forward with speed peaking at peak_frame.

    Displacement follows a smoothstep (half-cosine) whose derivative — the
    speed — is a bell centered on peak_frame; frames after the stroke keep
    the final offset so there is no discontinuity at the window edge.
    """
    n = len(kps)
    lo, hi = max(peak_frame - half_width, 0), min(peak_frame + half_width + 1, n)
    t = np.arange(lo, hi)
    ramp = amplitude * (1 - np.cos(np.pi * (t - lo) / max(hi - lo - 1, 1)))
    kps[lo:hi, Landmark.RIGHT_WRIST, 0] += ramp
    kps[hi:, Landmark.RIGHT_WRIST, 0] += ramp[-1]  # hold the follow-through position


class TestWristSpeed:
    def test_constant_position_zero_speed(self):
        speed = wrist_speed(make_sequence(10), FPS)
        np.testing.assert_allclose(speed, 0.0, atol=1e-6)

    def test_constant_velocity_recovered_exactly(self):
        kps = make_sequence(10)
        # Wrist moves 0.02 units/frame in x -> 0.6 units/s at 30 fps.
        kps[:, Landmark.RIGHT_WRIST, 0] = np.arange(10) * 0.02
        speed = wrist_speed(kps, FPS)
        np.testing.assert_allclose(speed, 0.6, atol=1e-5)

    def test_nan_frames_poison_stencil_neighbors_only(self):
        kps = make_sequence(10)
        kps[5, :, :2] = np.nan
        speed = wrist_speed(kps, FPS)
        # Central diffs at 4 and 6 read frame 5 -> NaN; frame 5's own
        # stencil reads only frames 4 and 6, so it stays finite.
        assert np.isnan(speed[[4, 6]]).all()
        assert np.isfinite(speed[[0, 1, 2, 3, 5, 7, 8, 9]]).all()

    def test_too_short_sequence_is_all_nan(self):
        assert np.isnan(wrist_speed(make_sequence(1), FPS)).all()

    def test_rejects_bad_fps(self):
        with pytest.raises(ValueError, match="fps"):
            wrist_speed(make_sequence(5), fps=0)


class TestSmoothSpeed:
    def test_preserves_constant_signal(self):
        np.testing.assert_allclose(smooth_speed(np.full(20, 3.0)), 3.0, atol=1e-6)

    def test_bridges_isolated_nan(self):
        signal = np.full(20, 2.0)
        signal[10] = np.nan
        assert np.isfinite(smooth_speed(signal)).all()

    def test_all_nan_stays_nan(self):
        assert np.isnan(smooth_speed(np.full(9, np.nan))).all()

    def test_reduces_jitter_variance(self):
        rng = np.random.default_rng(0)
        noisy = 2.0 + rng.normal(0, 0.5, 200)
        assert smooth_speed(noisy).std() < noisy.std()

    def test_rejects_bad_window(self):
        with pytest.raises(ValueError, match="window"):
            smooth_speed(np.zeros(5), window=0)


class TestFindStrokePeaks:
    def test_finds_single_peak(self):
        speed = np.zeros(100)
        speed[40:51] = np.concatenate([np.linspace(0, 5, 6), np.linspace(5, 0, 6)[1:]])
        assert find_stroke_peaks(speed, FPS) == [45]

    def test_idle_clip_has_no_peaks(self):
        rng = np.random.default_rng(1)
        speed = np.abs(rng.normal(0.3, 0.1, 300))  # well under MIN_PEAK_SPEED
        assert find_stroke_peaks(speed, FPS) == []

    def test_two_separated_strokes_both_found(self):
        speed = np.zeros(200)
        speed[50], speed[150] = 5.0, 6.0
        assert find_stroke_peaks(speed, FPS) == [50, 150]

    def test_close_double_peak_keeps_stronger(self):
        speed = np.zeros(200)
        speed[100], speed[110] = 6.0, 5.0  # 10 frames apart < 0.8 s * 30 fps
        assert find_stroke_peaks(speed, FPS) == [100]

    def test_relative_threshold_suppresses_minor_wobble(self):
        speed = np.zeros(200)
        speed[50] = 10.0
        speed[150] = 3.0  # above absolute floor, under 0.5 * 10
        assert find_stroke_peaks(speed, FPS) == [50]

    def test_empty_and_all_nan_inputs(self):
        assert find_stroke_peaks(np.array([]), FPS) == []
        assert find_stroke_peaks(np.full(50, np.nan), FPS) == []


class TestExtractWindow:
    def test_centered_window(self):
        kps = make_sequence(200)
        window, start, end = extract_window(kps, peak=100)
        assert window.shape == (WINDOW_LENGTH, N_LANDMARKS, 3)
        assert (start, end) == (70, 130)

    def test_window_shifts_at_start_edge(self):
        window, start, end = extract_window(make_sequence(200), peak=5)
        assert (start, end) == (0, WINDOW_LENGTH)
        assert window.shape[0] == WINDOW_LENGTH

    def test_window_shifts_at_end_edge(self):
        window, start, end = extract_window(make_sequence(200), peak=198)
        assert (start, end) == (200 - WINDOW_LENGTH, 200)

    def test_short_sequence_padded_with_nan(self):
        window, start, end = extract_window(make_sequence(40), peak=20)
        assert (start, end) == (0, 40)
        assert np.isfinite(window[:40]).all()
        assert np.isnan(window[40:, :, :2]).all()
        assert (window[40:, :, 2] == 0.0).all()  # estimator's no-detection convention

    def test_window_is_a_copy(self):
        kps = make_sequence(200)
        window, _, _ = extract_window(kps, peak=100)
        window += 1.0
        assert (kps == 0).all() or (kps[:, :, 2] == 1.0).all()


class TestEndToEnd:
    def test_detects_synthetic_strokes_near_truth(self):
        kps = make_sequence(300)
        add_stroke(kps, 80)
        add_stroke(kps, 200)
        segments = segment_strokes(kps, FPS)
        assert len(segments) == 2
        assert abs(segments[0].peak - 80) <= 3
        assert abs(segments[1].peak - 200) <= 3
        for seg in segments:
            assert seg.start <= seg.peak < seg.end
            assert seg.peak_speed > 0

    def test_idle_sequence_yields_nothing(self):
        segments = segment_strokes(make_sequence(300), FPS)
        assert segments == []

    def test_extracted_windows_shape(self):
        kps = make_sequence(300)
        add_stroke(kps, 150)
        segments = segment_strokes(kps, FPS)
        windows = extract_stroke_windows(kps, segments)
        assert windows.shape == (1, WINDOW_LENGTH, N_LANDMARKS, 3)
        assert windows.dtype == np.float32

    def test_no_strokes_empty_array_shape(self):
        kps = make_sequence(100)
        windows = extract_stroke_windows(kps, [])
        assert windows.shape == (0, WINDOW_LENGTH, N_LANDMARKS, 3)
