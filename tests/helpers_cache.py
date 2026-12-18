"""Shared fixtures for tests that need a preprocessed-looking cache.

Writes a synthetic ``.npz`` cache through the real ``write_index`` path, so
tests exercise the same index-reading code the pipeline uses. Class ``k``'s
signal is a sine at frequency ``k+1`` planted in the x-coordinates, which is
separable enough that a tiny model learns it in a handful of CPU epochs.
"""

import numpy as np

from tennis_analyzer.data.preprocess import write_index
from tennis_analyzer.data.thetis import CLASS_TO_TOKEN, V1_CLASSES

#: Window length used throughout the project.
T = 60

#: 8 beginners + 8 experts, so the stratified split gives every fold both groups.
ACTORS = tuple(range(1, 9)) + tuple(range(40, 48))


def make_cache(cache_dir, n_reps=2, seed=0):
    """Write a synthetic keypoint cache and its index.

    Args:
        cache_dir: Directory to create and fill.
        n_reps: Repetitions per actor and class.
        seed: Noise seed.

    Returns:
        The cache directory.
    """
    rng = np.random.default_rng(seed)
    cache_dir.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0, 2 * np.pi, T)
    for actor in ACTORS:
        for k, stroke in enumerate(V1_CLASSES):
            for rep in range(1, n_reps + 1):
                keypoints = np.ones((T, 33, 3), dtype=np.float32)
                keypoints[:, :, 0] = np.sin((k + 1) * t)[:, None] + rng.normal(0, 0.05, (T, 33))
                keypoints[:, :, 1] = rng.normal(0, 0.05, (T, 33))
                np.savez_compressed(
                    cache_dir / f"p{actor}_{CLASS_TO_TOKEN[stroke]}_s{rep}.npz",
                    keypoints=keypoints,
                    clip_id=f"p{actor}_{CLASS_TO_TOKEN[stroke]}_s{rep}",
                    stroke=str(stroke),
                    actor=actor,
                    is_expert=actor > 31,
                    dominant_hand="right",
                    mirrored=False,
                    scale=1.0,
                    n_source_frames=T,
                    peak_frame=T // 2,
                )
    write_index(cache_dir)
    return cache_dir


def write_tiny_config(path, extra_sections=""):
    """Write a config small enough to train in seconds on CPU.

    Args:
        path: Destination YAML path.
        extra_sections: Additional YAML appended verbatim (e.g. a ``sweep``
            section).

    Returns:
        The path written.
    """
    path.write_text(
        "model:\n"
        "  input_size: 99\n"
        "  hidden_size: 16\n"
        "  num_layers: 1\n"
        "  dropout: 0.0\n"
        "  n_classes: 4\n"
        "  bidirectional: true\n"
        "training:\n"
        "  lr: 0.003\n"
        "  weight_decay: 0.0001\n"
        "  batch_size: 16\n"
        "  max_epochs: 4\n"
        "  patience: 4\n"
        "  seed: 42\n" + extra_sections
    )
    return path
