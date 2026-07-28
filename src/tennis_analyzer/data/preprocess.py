"""Preprocess THETIS clips into cached keypoint sequences.

Runs the full pose pipeline over every downloaded clip and caches the result,
so the (slow) MediaPipe pass happens once and training iterates on tiny
arrays:

    video → load @30 fps → pose estimation → normalization → 60-frame window
    → ``data/cache/<clip_id>.npz``

Each ``.npz`` holds the ``(60, 33, 3)`` model input plus its labels
(stroke class, actor, expert flag) and normalization provenance; an
``index.csv`` summarizing every cached clip is rewritten after each run for
cheap pandas loading in EDA and the training Dataset.

THETIS clips contain exactly one stroke, so no peak *detection* is needed —
the window is centered on the frame of maximum smoothed wrist speed (the
swing, wherever it sits in the clip), falling back to the clip center when
the wrist is never tracked well enough to say.

Usage (after ``python -m tennis_analyzer.data.download``)::

    python -m tennis_analyzer.data.preprocess
"""

import argparse
import csv
import sys
from pathlib import Path
from typing import Protocol

import numpy as np

from tennis_analyzer.data.thetis import V1_CLASSES, StrokeClass, ThetisClip, iter_rgb_clips
from tennis_analyzer.pose.normalize import normalize_sequence
from tennis_analyzer.segmentation.strokes import (
    WINDOW_LENGTH,
    extract_window,
    smooth_speed,
    wrist_speed,
)
from tennis_analyzer.video.io import TARGET_FPS, VideoReadError, load_frames

#: Default cache directory, relative to the caller's working directory.
DEFAULT_CACHE_DIR: str = "data/cache"

#: Columns of the cache index CSV, in order.
INDEX_COLUMNS: tuple[str, ...] = (
    "clip_id",
    "stroke",
    "actor",
    "is_expert",
    "dominant_hand",
    "mirrored",
    "scale",
    "n_source_frames",
    "peak_frame",
)


class SupportsEstimate(Protocol):
    """Anything with a ``PoseEstimator``-compatible ``estimate`` method.

    Lets tests inject a synthetic estimator, and keeps this module importable
    without MediaPipe installed.
    """

    def estimate(self, frames: np.ndarray, fps: float = TARGET_FPS) -> np.ndarray:
        """Return ``(T, 33, 3)`` keypoints for ``(T, H, W, 3)`` frames."""
        ...


def swing_center_frame(keypoints: np.ndarray, fps: float = TARGET_FPS) -> int:
    """Locate the swing in a single-stroke clip.

    The frame of maximum smoothed wrist speed — no thresholding, because a
    THETIS clip is guaranteed to contain one stroke. Falls back to the clip
    midpoint if the speed signal is entirely NaN (wrist never tracked).

    Args:
        keypoints: ``(T, 33, 3)`` normalized sequence.
        fps: Frame rate of the sequence.

    Returns:
        Frame index to center the model window on.
    """
    smoothed = smooth_speed(wrist_speed(keypoints, fps))
    if np.isfinite(smoothed).any():
        return int(np.nanargmax(smoothed))
    return len(keypoints) // 2


def preprocess_clip(
    clip: ThetisClip, estimator: SupportsEstimate, fps: float = TARGET_FPS
) -> dict[str, object]:
    """Run one clip through pose → normalization → windowing.

    Args:
        clip: Parsed clip with ``path`` set.
        estimator: Pose estimator (real or injected).
        fps: Canonical frame rate for resampling and kinematics.

    Returns:
        Mapping of npz keys to values: ``keypoints`` ``(60, 33, 3)`` float32,
        labels, and provenance fields matching :data:`INDEX_COLUMNS`.

    Raises:
        VideoReadError: If the clip cannot be decoded.
        ValueError: If normalization fails (no confidently tracked torso).
    """
    if clip.path is None:
        raise ValueError(f"clip {clip.clip_id} has no path")
    frames, _ = load_frames(clip.path, target_fps=fps)
    raw = estimator.estimate(frames, fps)
    height, width = frames.shape[1:3]
    normalized = normalize_sequence(raw, frame_size=(width, height))

    peak = swing_center_frame(normalized.keypoints, fps)
    window, _, _ = extract_window(normalized.keypoints, peak, WINDOW_LENGTH)
    return {
        "keypoints": window.astype(np.float32),
        "clip_id": clip.clip_id,
        "stroke": str(clip.stroke),
        "actor": clip.actor,
        "is_expert": clip.is_expert,
        "dominant_hand": normalized.dominant_hand,
        "mirrored": normalized.mirrored,
        "scale": normalized.scale,
        "n_source_frames": len(raw),
        "peak_frame": peak,
    }


def write_index(cache_dir: Path) -> Path:
    """Rebuild ``index.csv`` from the ``.npz`` files present in the cache.

    Rebuilding from disk (rather than appending in-process) keeps the index
    correct across interrupted or repeated runs.

    Args:
        cache_dir: Directory holding the cached ``.npz`` files.

    Returns:
        Path of the written index file.
    """
    index_path = cache_dir / "index.csv"
    rows = []
    for npz_path in sorted(cache_dir.glob("*.npz")):
        with np.load(npz_path, allow_pickle=False) as data:
            rows.append([str(np.atleast_1d(data[col])[0]) for col in INDEX_COLUMNS])
    with index_path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(INDEX_COLUMNS)
        writer.writerows(rows)
    return index_path


def build_cache(
    root: Path | str,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    estimator: SupportsEstimate | None = None,
    classes: tuple[StrokeClass, ...] = V1_CLASSES,
) -> dict[str, int]:
    """Preprocess every downloaded clip that isn't cached yet.

    Incremental: clips whose ``.npz`` already exists are skipped, so an
    interrupted run resumes where it stopped. Failures (undecodable video,
    person never detected) are counted and reported, not fatal — THETIS has a
    handful of rough clips and losing them is fine.

    Args:
        root: THETIS checkout (directory containing ``VIDEO_RGB/``).
        cache_dir: Output directory for ``.npz`` files and ``index.csv``.
        estimator: Pose estimator; ``None`` constructs the real MediaPipe one
            (imported lazily so tests never need it).
        classes: Stroke classes to process.

    Returns:
        Counts: ``{"cached": new, "skipped": existing, "failed": errors}``.
    """
    root, cache_dir = Path(root), Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    if estimator is None:
        from tennis_analyzer.pose.estimator import PoseEstimator  # noqa: PLC0415 - heavy import

        estimator = PoseEstimator()

    counts = {"cached": 0, "skipped": 0, "failed": 0}
    clips = iter_rgb_clips(root, classes)
    for i, clip in enumerate(clips, 1):
        out_path = cache_dir / f"{clip.clip_id}.npz"
        if out_path.exists():
            counts["skipped"] += 1
            continue
        try:
            record = preprocess_clip(clip, estimator)
        except (VideoReadError, ValueError) as exc:
            counts["failed"] += 1
            print(f"[{i}/{len(clips)}] FAILED {clip.clip_id}: {exc}", file=sys.stderr)
            continue
        tmp_path = out_path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp_path, **record)
        tmp_path.replace(out_path)  # atomic: a killed run never leaves half-written cache
        counts["cached"] += 1
        if counts["cached"] % 25 == 0:
            print(f"[{i}/{len(clips)}] cached {counts['cached']} clips ...")

    write_index(cache_dir)
    return counts


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: build the keypoint cache from downloaded clips.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description="Cache pose sequences for THETIS clips.")
    parser.add_argument("--root", default="data/thetis", help="THETIS checkout directory")
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR, help="output cache directory")
    parser.add_argument(
        "--all-classes",
        action="store_true",
        help="process all 12 stroke classes instead of the v1 subset",
    )
    args = parser.parse_args(argv)

    classes = tuple(StrokeClass) if args.all_classes else V1_CLASSES
    counts = build_cache(args.root, args.cache_dir, classes=classes)
    print(
        f"Cache complete: {counts['cached']} new, "
        f"{counts['skipped']} already cached, {counts['failed']} failed."
    )
    return 0 if counts["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
