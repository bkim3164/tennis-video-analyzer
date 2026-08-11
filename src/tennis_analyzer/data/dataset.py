"""PyTorch datasets over the preprocessed keypoint cache.

Bridges the ``.npz`` cache (Day 6) to the models: each item is one stroke
window flattened to the ``(T=60, 99)`` sequence layout the BiGRU consumes
(33 landmarks x (x, y, visibility) per frame), plus both label heads:

- ``stroke``: class index for the StrokeClassifier,
- ``expert``: 0/1 float for the ExpertScorer.

NaN coordinates (undetected frames, short-clip padding) are replaced with
0.0 **at load time**: GRUs can't consume NaN, and the visibility channel is
already 0 wherever coordinates are missing, so the model retains the "this
is padding" signal without poisoned values. Hip-centering makes 0.0 the
least-surprising fill (it's the player's own origin).

Splitting into train/val/test happens by actor via
:mod:`tennis_analyzer.data.splits` — see that module for why clip-level
splits would be subject leakage.
"""

import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from tennis_analyzer.data.augment import Augmenter
from tennis_analyzer.data.splits import player_level_split
from tennis_analyzer.data.thetis import V1_CLASSES, StrokeClass
from tennis_analyzer.pose.landmarks import LANDMARK_DIMS, N_LANDMARKS

#: Flattened feature dimension per frame: 33 landmarks x (x, y, visibility).
N_FEATURES: int = N_LANDMARKS * LANDMARK_DIMS


def class_to_index(classes: tuple[StrokeClass, ...] = V1_CLASSES) -> dict[StrokeClass, int]:
    """Return the label index for each stroke class, in tuple order.

    Args:
        classes: The classes being trained on.

    Returns:
        Mapping of class to integer label ``0..len(classes)-1``.
    """
    return {stroke: i for i, stroke in enumerate(classes)}


def read_index(cache_dir: Path | str) -> list[dict[str, str]]:
    """Load the cache's ``index.csv`` rows.

    Args:
        cache_dir: Directory produced by ``tennis_analyzer.data.preprocess``.

    Returns:
        One dict per cached clip.

    Raises:
        FileNotFoundError: If the index doesn't exist (cache not built).
    """
    index_path = Path(cache_dir) / "index.csv"
    if not index_path.exists():
        raise FileNotFoundError(
            f"{index_path} not found - run the download and preprocess CLIs first"
        )
    with index_path.open(newline="") as fh:
        return list(csv.DictReader(fh))


class StrokeWindowDataset(Dataset):
    """Cached stroke windows for a set of actors.

    Items are loaded lazily from ``.npz`` (the whole v1 cache would fit in
    memory, but lazy loading keeps the class honest for the full dataset).

    Attributes:
        rows: Index rows (one per clip) after actor/class filtering.
        labels: Class-to-index mapping used for the ``stroke`` target.
        augment: Optional per-item transform on the ``(T, 33, 3)`` window
            (training-time augmentation); ``None`` returns cached data as-is.
    """

    def __init__(
        self,
        cache_dir: Path | str,
        actors: frozenset[int] | None = None,
        classes: tuple[StrokeClass, ...] = V1_CLASSES,
        augment: Augmenter | None = None,
    ) -> None:
        """Filter the cache index down to the requested actors and classes.

        Args:
            cache_dir: Directory holding ``.npz`` files and ``index.csv``.
            actors: Keep only clips by these actors; ``None`` keeps all.
            classes: Stroke classes to include (defines the label space).
            augment: Augmentation pipeline applied per ``__getitem__`` call
                (so every epoch sees fresh variations). Train fold only —
                augmenting val/test would corrupt the measurement.
        """
        self._cache_dir = Path(cache_dir)
        self.labels = class_to_index(classes)
        self.augment = augment
        wanted = {str(c) for c in classes}
        self.rows = [
            row
            for row in read_index(cache_dir)
            if row["stroke"] in wanted and (actors is None or int(row["actor"]) in actors)
        ]

    def __len__(self) -> int:
        """Return the number of clips in this split."""
        return len(self.rows)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        """Load one clip as model-ready tensors.

        Args:
            i: Index into the filtered rows.

        Returns:
            ``keypoints`` float32 ``(60, 99)``, ``stroke`` int64 scalar,
            ``expert`` float32 scalar (1.0 for expert actors).
        """
        row = self.rows[i]
        with np.load(self._cache_dir / f"{row['clip_id']}.npz", allow_pickle=False) as data:
            keypoints = data["keypoints"].astype(np.float32)
        # NaN-clean *before* augmenting: the augmenter relies on padding
        # frames being (0, 0, visibility=0) to know what to leave alone.
        keypoints = np.nan_to_num(keypoints, nan=0.0)
        if self.augment is not None:
            keypoints = self.augment(keypoints)
        keypoints = keypoints.reshape(len(keypoints), N_FEATURES)
        return {
            "keypoints": torch.from_numpy(keypoints),
            "stroke": torch.tensor(self.labels[StrokeClass(row["stroke"])], dtype=torch.int64),
            "expert": torch.tensor(float(row["is_expert"] == "True"), dtype=torch.float32),
        }


def make_datasets(
    cache_dir: Path | str,
    classes: tuple[StrokeClass, ...] = V1_CLASSES,
    seed: int = 42,
    augment: Augmenter | None = None,
) -> dict[str, StrokeWindowDataset]:
    """Build the train/val/test datasets with a player-level split.

    The split is computed over the actors *actually present* in the cache,
    so partial preprocessing runs still produce valid (smaller) folds.

    Args:
        cache_dir: Cache directory with ``index.csv``.
        classes: Stroke classes to include.
        seed: Split seed (keep fixed for comparable experiments).
        augment: Augmentation pipeline for the **train fold only**; val and
            test always serve the cached data unmodified.

    Returns:
        ``{"train": ..., "val": ..., "test": ...}`` datasets.
    """
    actors = {int(row["actor"]) for row in read_index(cache_dir)}
    splits = player_level_split(actors, seed=seed)
    return {
        fold: StrokeWindowDataset(
            cache_dir,
            actors=members,
            classes=classes,
            augment=augment if fold == "train" else None,
        )
        for fold, members in splits.items()
    }
