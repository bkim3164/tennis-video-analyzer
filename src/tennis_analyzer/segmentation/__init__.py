"""Stroke segmentation: swing detection from wrist kinematics."""

from tennis_analyzer.segmentation.strokes import (
    MIN_PEAK_SPEED,
    MIN_SEPARATION_S,
    SMOOTHING_WINDOW,
    WINDOW_LENGTH,
    StrokeSegment,
    extract_stroke_windows,
    extract_window,
    find_stroke_peaks,
    segment_strokes,
    smooth_speed,
    wrist_speed,
)

__all__ = [
    "MIN_PEAK_SPEED",
    "MIN_SEPARATION_S",
    "SMOOTHING_WINDOW",
    "WINDOW_LENGTH",
    "StrokeSegment",
    "extract_stroke_windows",
    "extract_window",
    "find_stroke_peaks",
    "segment_strokes",
    "smooth_speed",
    "wrist_speed",
]
