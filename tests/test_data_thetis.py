"""Tests for THETIS layout parsing, the git downloader, and preprocessing.

The downloader is tested against a tiny local git repository mimicking the
THETIS layout — real sparse-checkout behavior, no network. Preprocessing is
tested with synthetic videos and an injected fake estimator, so neither
MediaPipe inference nor the dataset is required.
"""

import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from tennis_analyzer.data import (
    CLASS_TO_SUBDIR,
    CLASS_TO_TOKEN,
    RGB_DIR,
    V1_CLASSES,
    StrokeClass,
    iter_rgb_clips,
    parse_clip_name,
)
from tennis_analyzer.data.download import DownloadError, download_thetis
from tennis_analyzer.data.preprocess import build_cache, swing_center_frame, write_index
from tennis_analyzer.pose import N_LANDMARKS, Landmark
from tennis_analyzer.segmentation import WINDOW_LENGTH


class TestClassMaps:
    def test_all_twelve_classes_mapped(self):
        assert set(CLASS_TO_SUBDIR) == set(StrokeClass)
        assert set(CLASS_TO_TOKEN) == set(StrokeClass)

    def test_tokens_and_subdirs_unique(self):
        assert len(set(CLASS_TO_SUBDIR.values())) == 12
        assert len(set(CLASS_TO_TOKEN.values())) == 12

    def test_v1_subset(self):
        assert set(V1_CLASSES) <= set(StrokeClass)
        assert len(V1_CLASSES) == 4


class TestParseClipName:
    @pytest.mark.parametrize(
        ("name", "actor", "stroke", "seq"),
        [
            ("p10_backhand_s1.avi", 10, StrokeClass.BACKHAND, 1),
            ("p1_backhand2h_s3.avi", 1, StrokeClass.BACKHAND_2H, 3),
            ("p55_serflat_s2.avi", 55, StrokeClass.SERVE_FLAT, 2),
            ("p31_foreflat_s1.avi", 31, StrokeClass.FOREHAND_FLAT, 1),
        ],
    )
    def test_parses_real_names(self, name, actor, stroke, seq):
        clip = parse_clip_name(name)
        assert (clip.actor, clip.stroke, clip.sequence) == (actor, stroke, seq)

    def test_skill_boundary(self):
        assert not parse_clip_name("p31_smash_s1.avi").is_expert  # last beginner
        assert parse_clip_name("p32_smash_s1.avi").is_expert  # first expert

    def test_clip_id_round_trips(self):
        clip = parse_clip_name("p7_fvolley_s2.avi")
        assert clip.clip_id == "p7_fvolley_s2"

    @pytest.mark.parametrize(
        "bad",
        [
            "backhand_p10_s1.avi",  # wrong order
            "p10_notastroke_s1.avi",  # unknown token
            "p99_backhand_s1.avi",  # actor out of range
            "p10_backhand_s1.mp4",  # wrong extension
            "README.md",
        ],
    )
    def test_rejects_bad_names(self, bad):
        with pytest.raises(ValueError):
            parse_clip_name(bad)


def make_fixture_repo(path: Path, n_bytes: int = 16) -> Path:
    """Create a local git repo with the THETIS directory layout."""
    layout = {
        "forehand_flat": ["p1_foreflat_s1.avi", "p32_foreflat_s1.avi"],
        "backhand": ["p2_backhand_s1.avi"],
        "smash": ["p3_smash_s1.avi"],  # not in v1 -> must not be checked out
    }
    for subdir, files in layout.items():
        for name in files:
            file_path = path / RGB_DIR / subdir / name
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_bytes(b"\x00" * n_bytes)
    run = lambda *args: subprocess.run(  # noqa: E731
        ["git", *args], cwd=path, check=True, capture_output=True
    )
    run("init", "-q", "-b", "main")
    run("config", "user.email", "test@test")
    run("config", "user.name", "test")
    run("add", ".")
    run("commit", "-q", "-m", "fixture")
    return path


class TestDownload:
    def test_sparse_download_fetches_only_requested_classes(self, tmp_path):
        repo = make_fixture_repo(tmp_path / "remote")
        dest = tmp_path / "checkout"
        download_thetis(dest, classes=V1_CLASSES, repo_url=str(repo))
        assert (dest / RGB_DIR / "forehand_flat" / "p1_foreflat_s1.avi").exists()
        assert (dest / RGB_DIR / "backhand" / "p2_backhand_s1.avi").exists()
        assert not (dest / RGB_DIR / "smash").exists()  # excluded by sparse set

    def test_rerun_is_idempotent_and_can_widen(self, tmp_path):
        repo = make_fixture_repo(tmp_path / "remote")
        dest = tmp_path / "checkout"
        download_thetis(dest, classes=V1_CLASSES, repo_url=str(repo))
        download_thetis(dest, classes=V1_CLASSES, repo_url=str(repo))  # no-op
        download_thetis(dest, classes=tuple(StrokeClass), repo_url=str(repo))
        assert (dest / RGB_DIR / "smash" / "p3_smash_s1.avi").exists()

    def test_bad_remote_raises(self, tmp_path):
        with pytest.raises(DownloadError, match="git clone failed"):
            download_thetis(tmp_path / "x", repo_url=str(tmp_path / "nonexistent"))

    def test_iter_rgb_clips_filters_and_sorts(self, tmp_path):
        repo = make_fixture_repo(tmp_path / "remote")
        clips = iter_rgb_clips(repo, classes=(StrokeClass.FOREHAND_FLAT,))
        assert [c.clip_id for c in clips] == ["p1_foreflat_s1", "p32_foreflat_s1"]
        assert all(c.path is not None for c in clips)


class FakeEstimator:
    """Deterministic estimator: a valid figure with one wrist burst."""

    def estimate(self, frames: np.ndarray, fps: float = 30.0) -> np.ndarray:
        n = len(frames)
        kps = np.zeros((n, N_LANDMARKS, 3), dtype=np.float32)
        kps[:, :, 2] = 1.0
        kps[:, :, 0] = 0.5
        kps[:, :, 1] = 0.35
        kps[:, Landmark.LEFT_HIP, 0] = 0.55
        kps[:, Landmark.RIGHT_HIP, 0] = 0.45
        kps[:, (Landmark.LEFT_HIP, Landmark.RIGHT_HIP), 1] = 0.55
        kps[:, Landmark.LEFT_SHOULDER, 0] = 0.58
        kps[:, Landmark.RIGHT_SHOULDER, 0] = 0.42
        # Right-wrist burst two-thirds through the clip.
        peak = 2 * n // 3
        lo, hi = max(peak - 5, 0), min(peak + 6, n)
        ramp = 0.3 * (1 - np.cos(np.pi * (np.arange(lo, hi) - lo) / max(hi - lo - 1, 1)))
        kps[lo:hi, Landmark.RIGHT_WRIST, 0] += ramp
        kps[hi:, Landmark.RIGHT_WRIST, 0] += ramp[-1] if hi > lo else 0
        return kps


def write_clip(path: Path, n_frames: int = 90, fps: float = 30.0) -> None:
    """Write a small synthetic AVI OpenCV can decode."""
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (64, 48), isColor=True
    )
    rng = np.random.default_rng(0)
    for _ in range(n_frames):
        writer.write(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8))
    writer.release()


class TestPreprocess:
    def test_swing_center_falls_back_to_midpoint(self):
        kps = np.full((50, N_LANDMARKS, 3), np.nan, dtype=np.float32)
        kps[:, :, 2] = 0.0
        assert swing_center_frame(kps) == 25

    def test_build_cache_end_to_end(self, tmp_path):
        root = tmp_path / "thetis"
        write_clip(root / RGB_DIR / "forehand_flat" / "p1_foreflat_s1.avi")
        write_clip(root / RGB_DIR / "backhand" / "p40_backhand_s2.avi")
        cache = tmp_path / "cache"

        counts = build_cache(root, cache, estimator=FakeEstimator())
        assert counts == {"cached": 2, "skipped": 0, "failed": 0}

        with np.load(cache / "p1_foreflat_s1.npz") as data:
            assert data["keypoints"].shape == (WINDOW_LENGTH, N_LANDMARKS, 3)
            assert data["keypoints"].dtype == np.float32
            assert str(data["stroke"]) == "forehand_flat"
            assert not bool(data["is_expert"])
        with np.load(cache / "p40_backhand_s2.npz") as data:
            assert bool(data["is_expert"])

        index = (cache / "index.csv").read_text().splitlines()
        assert index[0].startswith("clip_id,stroke,actor")
        assert len(index) == 3  # header + 2 clips

    def test_build_cache_skips_existing(self, tmp_path):
        root = tmp_path / "thetis"
        write_clip(root / RGB_DIR / "backhand" / "p5_backhand_s1.avi")
        cache = tmp_path / "cache"
        build_cache(root, cache, estimator=FakeEstimator())
        counts = build_cache(root, cache, estimator=FakeEstimator())
        assert counts == {"cached": 0, "skipped": 1, "failed": 0}

    def test_build_cache_counts_undecodable_clip_as_failed(self, tmp_path):
        root = tmp_path / "thetis"
        bad = root / RGB_DIR / "backhand" / "p6_backhand_s1.avi"
        bad.parent.mkdir(parents=True)
        bad.write_bytes(b"not a video")
        counts = build_cache(root, tmp_path / "cache", estimator=FakeEstimator())
        assert counts["failed"] == 1
        assert counts["cached"] == 0

    def test_write_index_rebuilds_from_disk(self, tmp_path):
        root = tmp_path / "thetis"
        write_clip(root / RGB_DIR / "backhand" / "p5_backhand_s1.avi")
        cache = tmp_path / "cache"
        build_cache(root, cache, estimator=FakeEstimator())
        (cache / "index.csv").unlink()
        write_index(cache)
        assert (cache / "index.csv").exists()
