"""Stroke segmentation from wrist kinematics.

A tennis stroke is, kinematically, a burst of racket-hand speed: the wrist
accelerates through the swing, peaks near ball contact, and decelerates into
the follow-through. This module finds those bursts in a normalized keypoint
sequence and cuts fixed-length windows around them for the models:

1. Compute per-frame **wrist speed** (central differences on the dominant
   wrist's trajectory, in torso-lengths/second — the unit normalization
   bought us, so one threshold works for every video).
2. **Smooth** with a short moving average: pose estimation adds frame-level
   jitter that would otherwise create spurious local maxima.
3. Find **peaks**: local maxima above an adaptive threshold, at least
   ``min_separation_s`` apart (two real strokes can't happen 0.3 s apart, so
   nearby peaks are one stroke — keep the stronger).
4. **Extract windows** of ``WINDOW_LENGTH`` frames centered on each peak,
   the ``(T=60, 33, 3)`` clips consumed by the classifier and scorer.

Sequences are expected in canonical normalized form (see
:mod:`tennis_analyzer.pose.normalize`), so the dominant wrist is always
``RIGHT_WRIST``. Peak detection is plain NumPy — no SciPy dependency for one
argrelmax.
"""

from dataclasses import dataclass

import numpy as np

from tennis_analyzer.pose.landmarks import Landmark
from tennis_analyzer.video.io import TARGET_FPS

#: Frames per extracted stroke window (2 s at the canonical 30 fps).
WINDOW_LENGTH: int = 60

#: Moving-average width for speed smoothing, in frames (~167 ms).
SMOOTHING_WINDOW: int = 5

#: Minimum time between two distinct strokes, in seconds.
MIN_SEPARATION_S: float = 0.8

#: Absolute speed floor for a stroke peak, in torso-lengths/second. Idle
#: motion (walking, bouncing the ball) stays well under this.
MIN_PEAK_SPEED: float = 2.0

#: A peak must also reach this fraction of the clip's fastest smoothed speed,
#: which suppresses secondary wobbles in clips that do contain real strokes.
REL_PEAK_THRESHOLD: float = 0.5


@dataclass(frozen=True)
class StrokeSegment:
    """One detected stroke, as frame indices into the source sequence.

    Attributes:
        peak: Frame of maximum smoothed wrist speed (~ball contact).
        start: First frame of the extracted window (inclusive).
        end: Last frame of the extracted window (exclusive).
        peak_speed: Smoothed wrist speed at ``peak``, torso-lengths/second.
    """

    peak: int
    start: int
    end: int
    peak_speed: float


def wrist_speed(
    keypoints: np.ndarray,
    fps: float = TARGET_FPS,
    wrist: Landmark = Landmark.RIGHT_WRIST,
) -> np.ndarray:
    """Compute per-frame wrist speed via central differences.

    Central differences (``(p[t+1] - p[t-1]) / 2dt``) halve the noise of
    one-sided differences at no cost. Endpoints use one-sided differences.
    Any speed whose stencil touches an undetected (NaN) frame becomes NaN
    rather than a silently wrong value; the missed frame itself still gets a
    central estimate, since its stencil only reads the two neighbors.

    Args:
        keypoints: ``(T, 33, 3)`` normalized keypoint sequence.
        fps: Frame rate of the sequence.
        wrist: Which wrist to track; canonical sequences use the default.

    Returns:
        ``(T,)`` float32 speeds in coordinate-units/second (torso-lengths/s
        for normalized input). All-NaN for sequences shorter than 2 frames.

    Raises:
        ValueError: If ``fps <= 0``.
    """
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    xy = np.asarray(keypoints, dtype=np.float64)[:, wrist, :2]
    n = len(xy)
    speed = np.full(n, np.nan, dtype=np.float64)
    if n < 2:
        return speed.astype(np.float32)
    velocity = np.full((n, 2), np.nan, dtype=np.float64)
    velocity[1:-1] = (xy[2:] - xy[:-2]) * (fps / 2.0)
    velocity[0] = (xy[1] - xy[0]) * fps
    velocity[-1] = (xy[-1] - xy[-2]) * fps
    return np.linalg.norm(velocity, axis=1).astype(np.float32)


def smooth_speed(speed: np.ndarray, window: int = SMOOTHING_WINDOW) -> np.ndarray:
    """Smooth a speed signal with a NaN-aware centered moving average.

    Each output frame averages the finite values in its window, so isolated
    NaN frames (missed detections) don't punch NaN holes into the signal;
    a frame with no finite neighbors at all stays NaN.

    Args:
        speed: ``(T,)`` speed signal, possibly containing NaN.
        window: Averaging width in frames; forced odd so the window centers.

    Returns:
        ``(T,)`` float32 smoothed signal.

    Raises:
        ValueError: If ``window < 1``.
    """
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    if window % 2 == 0:
        window += 1
    half = window // 2
    padded = np.pad(np.asarray(speed, dtype=np.float64), half, constant_values=np.nan)
    # Sliding windows over the padded signal: row t covers frames [t-half, t+half].
    windows = np.lib.stride_tricks.sliding_window_view(padded, window)
    # Manual nan-mean (sum of finite / count of finite) so all-NaN windows
    # yield NaN without numpy's "mean of empty slice" warning.
    finite = np.isfinite(windows)
    counts = finite.sum(axis=1)
    sums = np.where(finite, windows, 0.0).sum(axis=1)
    return np.divide(
        sums,
        counts,
        out=np.full(len(counts), np.nan),
        where=counts > 0,
    ).astype(np.float32)


def find_stroke_peaks(
    speed: np.ndarray,
    fps: float = TARGET_FPS,
    min_peak_speed: float = MIN_PEAK_SPEED,
    rel_threshold: float = REL_PEAK_THRESHOLD,
    min_separation_s: float = MIN_SEPARATION_S,
) -> list[int]:
    """Find stroke peaks: prominent, well-separated local speed maxima.

    A frame qualifies when it is a local maximum (>= both neighbors) and
    clears ``max(min_peak_speed, rel_threshold * global_max)`` — the absolute
    floor rejects idle clips outright, while the relative bar suppresses
    minor wobbles in clips whose real strokes are much faster. Qualifying
    peaks closer together than ``min_separation_s`` are merged greedily,
    strongest first.

    Args:
        speed: ``(T,)`` smoothed speed signal.
        fps: Frame rate, to convert the separation from seconds to frames.
        min_peak_speed: Absolute speed floor (torso-lengths/s).
        rel_threshold: Fraction of the global max a peak must reach.
        min_separation_s: Minimum spacing between distinct strokes.

    Returns:
        Sorted frame indices of detected stroke peaks; empty if none qualify.
    """
    speed = np.asarray(speed, dtype=np.float64)
    if len(speed) < 3 or not np.isfinite(speed).any():
        return []
    threshold = max(min_peak_speed, rel_threshold * np.nanmax(speed))
    interior = speed[1:-1]
    with np.errstate(invalid="ignore"):  # NaN comparisons are correctly False
        is_peak = (interior >= speed[:-2]) & (interior >= speed[2:]) & (interior >= threshold)
    candidates = np.flatnonzero(is_peak) + 1

    # Greedy non-maximum suppression: strongest peak wins its neighborhood.
    min_gap = int(round(min_separation_s * fps))
    kept: list[int] = []
    for idx in sorted(candidates, key=lambda i: speed[i], reverse=True):
        if all(abs(idx - k) >= min_gap for k in kept):
            kept.append(int(idx))
    return sorted(kept)


def extract_window(
    keypoints: np.ndarray, peak: int, length: int = WINDOW_LENGTH
) -> tuple[np.ndarray, int, int]:
    """Cut a fixed-length window centered on a stroke peak.

    Near sequence edges the window *shifts* to stay in bounds rather than
    padding: real frames beat synthetic ones, and the peak stays inside the
    window even if off-center. Sequences shorter than ``length`` are padded
    at the end with NaN coordinates / zero visibility, matching the
    estimator's "no detection" convention so downstream masking already
    handles it.

    Args:
        keypoints: ``(T, 33, 3)`` keypoint sequence.
        peak: Peak frame index to center on.
        length: Window length in frames.

    Returns:
        Tuple of the ``(length, 33, 3)`` window (always a copy) and the
        ``(start, end)`` frame range it covers in the source sequence
        (``end`` exclusive, capped at ``T`` when padded).
    """
    n = len(keypoints)
    if n >= length:
        start = min(max(peak - length // 2, 0), n - length)
        return keypoints[start : start + length].copy(), start, start + length

    window = np.full((length, *keypoints.shape[1:]), np.nan, dtype=np.float32)
    window[:, :, 2] = 0.0
    window[:n] = keypoints
    return window, 0, n


def segment_strokes(
    keypoints: np.ndarray,
    fps: float = TARGET_FPS,
    window_length: int = WINDOW_LENGTH,
) -> list[StrokeSegment]:
    """Detect strokes in a normalized sequence and describe their windows.

    The full pipeline: wrist speed → smoothing → peak detection → window
    placement. Use :func:`extract_stroke_windows` to materialize the
    keypoint windows for the models.

    Args:
        keypoints: ``(T, 33, 3)`` canonical normalized sequence.
        fps: Frame rate of the sequence.
        window_length: Frames per stroke window.

    Returns:
        Detected strokes in chronological order; empty list if none.
    """
    smoothed = smooth_speed(wrist_speed(keypoints, fps))
    segments = []
    for peak in find_stroke_peaks(smoothed, fps):
        _, start, end = extract_window(keypoints, peak, window_length)
        segments.append(
            StrokeSegment(peak=peak, start=start, end=end, peak_speed=float(smoothed[peak]))
        )
    return segments


def extract_stroke_windows(
    keypoints: np.ndarray,
    segments: list[StrokeSegment],
    length: int = WINDOW_LENGTH,
) -> np.ndarray:
    """Materialize the keypoint window for each detected stroke.

    Args:
        keypoints: ``(T, 33, 3)`` sequence the segments were detected in.
        segments: Output of :func:`segment_strokes`.
        length: Window length in frames.

    Returns:
        ``(N, length, 33, 3)`` float32 array, one window per stroke; shape
        ``(0, length, 33, 3)`` when no strokes were detected.
    """
    windows = [extract_window(keypoints, seg.peak, length)[0] for seg in segments]
    if not windows:
        return np.empty((0, length, *keypoints.shape[1:]), dtype=np.float32)
    return np.stack(windows).astype(np.float32)
