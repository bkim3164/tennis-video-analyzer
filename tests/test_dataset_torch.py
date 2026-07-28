"""Tests for the PyTorch dataset over the keypoint cache.

Skipped automatically where torch isn't installed (e.g. the CPU-only
sandbox); CI installs the full requirements and runs them.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from torch.utils.data import DataLoader  # noqa: E402

from tennis_analyzer.data.dataset import (  # noqa: E402
    N_FEATURES,
    StrokeWindowDataset,
    class_to_index,
    make_datasets,
)
from tennis_analyzer.data.preprocess import write_index  # noqa: E402
from tennis_analyzer.data.thetis import StrokeClass  # noqa: E402
from tennis_analyzer.pose.landmarks import N_LANDMARKS  # noqa: E402
from tennis_analyzer.segmentation import WINDOW_LENGTH  # noqa: E402


def write_fake_cache(cache_dir, specs):
    """Write npz records like preprocess would; specs = (clip_id, stroke, actor)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    for clip_id, stroke, actor in specs:
        keypoints = (
            np.random.default_rng(actor)
            .normal(0, 1, (WINDOW_LENGTH, N_LANDMARKS, 3))
            .astype(np.float32)
        )
        keypoints[-5:, :, :2] = np.nan  # padded tail, like a short clip
        keypoints[-5:, :, 2] = 0.0
        np.savez_compressed(
            cache_dir / f"{clip_id}.npz",
            keypoints=keypoints,
            clip_id=clip_id,
            stroke=str(stroke),
            actor=actor,
            is_expert=actor > 31,
            dominant_hand="right",
            mirrored=False,
            scale=0.2,
            n_source_frames=90,
            peak_frame=45,
        )
    write_index(cache_dir)


SPECS = [
    ("p1_foreflat_s1", StrokeClass.FOREHAND_FLAT, 1),
    ("p1_backhand_s1", StrokeClass.BACKHAND, 1),
    ("p2_serflat_s1", StrokeClass.SERVE_FLAT, 2),
    ("p40_foreflat_s1", StrokeClass.FOREHAND_FLAT, 40),
    ("p40_smash_s1", StrokeClass.SMASH, 40),  # not in v1 -> filtered out
]


class TestStrokeWindowDataset:
    def test_item_shapes_dtypes_and_labels(self, tmp_path):
        write_fake_cache(tmp_path, SPECS)
        ds = StrokeWindowDataset(tmp_path)
        assert len(ds) == 4  # smash excluded
        item = ds[0]
        assert item["keypoints"].shape == (WINDOW_LENGTH, N_FEATURES)
        assert item["keypoints"].dtype == torch.float32
        assert item["stroke"].dtype == torch.int64
        assert item["expert"].dtype == torch.float32

    def test_nan_replaced_but_visibility_kept(self, tmp_path):
        write_fake_cache(tmp_path, SPECS[:1])
        item = StrokeWindowDataset(tmp_path)[0]
        assert torch.isfinite(item["keypoints"]).all()
        # Padded tail frames: coords zeroed AND visibility zero.
        tail = item["keypoints"][-5:].reshape(5, N_LANDMARKS, 3)
        assert (tail == 0).all()

    def test_expert_label_follows_actor_group(self, tmp_path):
        write_fake_cache(tmp_path, SPECS)
        ds = StrokeWindowDataset(tmp_path)
        by_id = {row["clip_id"]: i for i, row in enumerate(ds.rows)}
        assert ds[by_id["p1_foreflat_s1"]]["expert"] == 0.0
        assert ds[by_id["p40_foreflat_s1"]]["expert"] == 1.0

    def test_actor_filter(self, tmp_path):
        write_fake_cache(tmp_path, SPECS)
        ds = StrokeWindowDataset(tmp_path, actors=frozenset({1}))
        assert {row["actor"] for row in ds.rows} == {"1"}

    def test_label_mapping_is_stable(self):
        labels = class_to_index()
        assert labels == {
            StrokeClass.FOREHAND_FLAT: 0,
            StrokeClass.BACKHAND: 1,
            StrokeClass.BACKHAND_2H: 2,
            StrokeClass.SERVE_FLAT: 3,
        }

    def test_missing_cache_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="preprocess"):
            StrokeWindowDataset(tmp_path / "nope")

    def test_dataloader_collates(self, tmp_path):
        write_fake_cache(tmp_path, SPECS)
        loader = DataLoader(StrokeWindowDataset(tmp_path), batch_size=4, shuffle=False)
        batch = next(iter(loader))
        assert batch["keypoints"].shape == (4, WINDOW_LENGTH, N_FEATURES)
        assert batch["stroke"].shape == (4,)


class TestMakeDatasets:
    def test_folds_partition_actors(self, tmp_path):
        specs = [
            (f"p{a}_foreflat_s1", StrokeClass.FOREHAND_FLAT, a)
            for a in [1, 2, 3, 4, 5, 6, 40, 41, 42, 43, 44, 45]
        ]
        write_fake_cache(tmp_path, specs)
        folds = make_datasets(tmp_path)
        actors_seen = [int(r["actor"]) for ds in folds.values() for r in ds.rows]
        assert sorted(actors_seen) == sorted(a for _, _, a in specs)
        # No actor straddles folds.
        per_fold = [{int(r["actor"]) for r in ds.rows} for ds in folds.values()]
        assert not (
            per_fold[0] & per_fold[1] | per_fold[0] & per_fold[2] | per_fold[1] & per_fold[2]
        )
