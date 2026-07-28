"""Keypoint normalization: making pose sequences comparable across videos.

Raw estimator output depends on where the player stands in the frame, how far
away the camera is, the frame's aspect ratio, and which hand the player uses.
None of that should matter to a stroke classifier, so this module removes all
four nuisance factors before sequences ever reach a model:

1. **Aspect correction** — estimator ``x``/``y`` are each normalized to
   ``[0, 1]`` by frame *width* and *height* respectively, so on a 16:9 frame a
   horizontal unit is ~1.78x longer than a vertical one and body proportions
   are distorted. Multiplying ``x`` by ``width / height`` puts both axes in
   the same unit (fractions of frame height), making distances and the joint
   angles computed later isotropic.

2. **Translation invariance** — subtract the hip center (midpoint of the two
   hip landmarks) from every landmark, per frame:
   ``p'_i = p_i - (p_LHIP + p_RHIP) / 2``. The player is now at the origin in
   every frame regardless of court position or camera panning.

3. **Scale invariance** — divide by the clip's torso length, the distance
   from hip center to shoulder center. A player 10 m from the camera and one
   3 m away now produce the same-sized skeleton. One *clip-level* scale (the
   median of per-frame torso lengths over confidently detected frames) is
   used rather than a per-frame scale: torso length is anatomically constant,
   so per-frame division would only inject pose-estimation jitter into every
   coordinate.

4. **Handedness canonicalization** — a left-hander's forehand is a
   right-hander's mirror image. Sequences are mirrored (``x -> -x`` about the
   hip center, plus swapping every LEFT_*/RIGHT_* landmark pair) so that all
   training data looks right-handed. The dominant hand is inferred from which
   wrist travels farther over the clip — the racket hand moves much more.

Frames where no person was detected (NaN coordinates, see
:mod:`tennis_analyzer.pose.estimator`) stay NaN throughout; visibility values
are passed through untouched.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from tennis_analyzer.pose.landmarks import LANDMARK_DIMS, N_LANDMARKS, Landmark

#: Minimum landmark visibility for a frame to count as confidently detected
#: when estimating the clip-level torso scale or the dominant hand.
MIN_VISIBILITY: float = 0.5


def _mirror_permutation() -> np.ndarray:
    """Build the landmark index permutation for a horizontal mirror.

    Every left-side landmark (``LEFT_*`` or ``MOUTH_LEFT``-style suffixed)
    maps to its right-side counterpart and vice versa; the only true midline
    landmark, NOSE, maps to itself. Derived from landmark names so it can
    never drift out of sync with the ``Landmark`` enum.

    Returns:
        ``(33,)`` int array where entry ``i`` is the landmark that should
        provide the data for slot ``i`` in the mirrored array.
    """
    perm = np.arange(N_LANDMARKS)
    for landmark in Landmark:
        if landmark.name.startswith("LEFT_"):
            counterpart = Landmark[landmark.name.replace("LEFT_", "RIGHT_", 1)]
        elif landmark.name.startswith("RIGHT_"):
            counterpart = Landmark[landmark.name.replace("RIGHT_", "LEFT_", 1)]
        elif landmark.name.endswith("_LEFT"):
            counterpart = Landmark[landmark.name.replace("_LEFT", "_RIGHT")]
        elif landmark.name.endswith("_RIGHT"):
            counterpart = Landmark[landmark.name.replace("_RIGHT", "_LEFT")]
        else:
            counterpart = landmark
        perm[landmark] = counterpart
    return perm


#: Landmark permutation applied when mirroring a pose horizontally.
MIRROR_PERMUTATION: np.ndarray = _mirror_permutation()


@dataclass(frozen=True)
class NormalizedSequence:
    """A keypoint sequence in canonical (model-ready) coordinates.

    Attributes:
        keypoints: ``(T, 33, 3)`` float32 array. ``x``/``y`` are hip-centered,
            torso-scaled, aspect-corrected coordinates (right-handed
            convention); index 2 is the untouched visibility score.
        scale: Clip-level torso length (in aspect-corrected frame units) that
            coordinates were divided by.
        dominant_hand: Hand inferred (or assumed) to hold the racket, before
            any mirroring.
        mirrored: Whether the sequence was mirrored to canonical
            right-handedness.
    """

    keypoints: np.ndarray
    scale: float
    dominant_hand: Literal["left", "right"]
    mirrored: bool


def _validate(keypoints: np.ndarray) -> np.ndarray:
    """Check shape and return a float32 copy of a keypoint sequence.

    Args:
        keypoints: Candidate ``(T, 33, 3)`` array.

    Returns:
        A float32 copy safe to mutate.

    Raises:
        ValueError: If the array is not ``(T, 33, 3)``.
    """
    keypoints = np.asarray(keypoints)
    if keypoints.ndim != 3 or keypoints.shape[1:] != (N_LANDMARKS, LANDMARK_DIMS):
        raise ValueError(
            f"expected (T, {N_LANDMARKS}, {LANDMARK_DIMS}) keypoints, got {keypoints.shape}"
        )
    return keypoints.astype(np.float32, copy=True)


def hip_center(keypoints: np.ndarray) -> np.ndarray:
    """Compute the per-frame midpoint of the two hip landmarks.

    Args:
        keypoints: ``(T, 33, 3)`` keypoint sequence.

    Returns:
        ``(T, 2)`` array of ``(x, y)`` hip centers. NaN where either hip
        coordinate is NaN (undetected frames).
    """
    hips = keypoints[:, (Landmark.LEFT_HIP, Landmark.RIGHT_HIP), :2]
    return hips.mean(axis=1)


def torso_lengths(keypoints: np.ndarray) -> np.ndarray:
    """Compute the per-frame hip-center-to-shoulder-center distance.

    Args:
        keypoints: ``(T, 33, 3)`` keypoint sequence.

    Returns:
        ``(T,)`` array of torso lengths; NaN for undetected frames.
    """
    shoulders = keypoints[:, (Landmark.LEFT_SHOULDER, Landmark.RIGHT_SHOULDER), :2]
    return np.linalg.norm(shoulders.mean(axis=1) - hip_center(keypoints), axis=1)


def sequence_scale(keypoints: np.ndarray, min_visibility: float = MIN_VISIBILITY) -> float:
    """Estimate a clip-level torso-length scale robust to pose jitter.

    The median of per-frame torso lengths, restricted to frames where all
    four torso landmarks (both hips, both shoulders) are confidently visible.
    Torso length is anatomically constant, so the spread across frames is
    estimation noise — the median ignores both that jitter and occasional
    tracking blowups.

    Args:
        keypoints: ``(T, 33, 3)`` keypoint sequence.
        min_visibility: Minimum visibility for all four torso landmarks for a
            frame to be included.

    Returns:
        Median torso length over confident frames.

    Raises:
        ValueError: If no frame has a confidently visible torso (e.g., an
            all-NaN sequence, or the player is never fully in frame).
    """
    torso_ids = (
        Landmark.LEFT_HIP,
        Landmark.RIGHT_HIP,
        Landmark.LEFT_SHOULDER,
        Landmark.RIGHT_SHOULDER,
    )
    lengths = torso_lengths(keypoints)
    confident = np.isfinite(lengths) & (keypoints[:, torso_ids, 2] >= min_visibility).all(axis=1)
    if not confident.any():
        raise ValueError(
            "cannot estimate torso scale: no frame has all torso landmarks "
            f"visible at >= {min_visibility}"
        )
    return float(np.median(lengths[confident]))


def mirror_sequence(keypoints: np.ndarray) -> np.ndarray:
    """Mirror a pose sequence horizontally.

    Negates ``x`` and swaps every left/right landmark pair, turning a
    left-hander's stroke into its right-handed equivalent. Mirroring about
    ``x = 0`` assumes nothing: any fixed mirror axis differs from another
    only by a translation, which hip-centering removes.

    Args:
        keypoints: ``(T, 33, 3)`` keypoint sequence (raw or centered).

    Returns:
        New mirrored ``(T, 33, 3)`` array; the input is not modified.
    """
    mirrored = np.asarray(keypoints)[:, MIRROR_PERMUTATION, :].copy()
    mirrored[:, :, 0] = -mirrored[:, :, 0]
    return mirrored


def detect_dominant_hand(
    keypoints: np.ndarray, min_visibility: float = MIN_VISIBILITY
) -> Literal["left", "right"]:
    """Infer which hand holds the racket from wrist travel distance.

    During strokes the racket wrist sweeps through large arcs while the free
    arm mostly balances, so the dominant wrist accumulates a much longer path
    over the clip. Path length is summed over frame-to-frame displacements
    where the wrist is confidently visible in both frames.

    Args:
        keypoints: ``(T, 33, 3)`` keypoint sequence.
        min_visibility: Minimum wrist visibility for a displacement to count.

    Returns:
        ``"left"`` or ``"right"``. Ties (including no usable wrist data)
        resolve to ``"right"``, the majority case.
    """
    travel = {}
    for hand, wrist in (("left", Landmark.LEFT_WRIST), ("right", Landmark.RIGHT_WRIST)):
        xy = keypoints[:, wrist, :2]
        visible = keypoints[:, wrist, 2] >= min_visibility
        steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        # A step is trustworthy only if the wrist was seen at both endpoints.
        valid = visible[:-1] & visible[1:] & np.isfinite(steps)
        travel[hand] = float(steps[valid].sum())
    return "left" if travel["left"] > travel["right"] else "right"


def normalize_sequence(
    keypoints: np.ndarray,
    frame_size: tuple[int, int] | None = None,
    handedness: Literal["auto", "left", "right"] = "auto",
    min_visibility: float = MIN_VISIBILITY,
) -> NormalizedSequence:
    """Convert raw estimator output to canonical model-ready coordinates.

    Applies, in order: aspect correction (if ``frame_size`` is given),
    hip-centering, torso-length scaling, and mirroring to right-handedness.
    See the module docstring for the math and rationale of each step.

    Args:
        keypoints: ``(T, 33, 3)`` raw sequence from
            :meth:`tennis_analyzer.pose.PoseEstimator.estimate`.
        frame_size: Source ``(width, height)`` in pixels. When given, ``x``
            is multiplied by ``width / height`` so both axes share one unit;
            omit only if the frames were square.
        handedness: ``"auto"`` infers the dominant hand via
            :func:`detect_dominant_hand`; pass ``"left"`` or ``"right"`` to
            override when the caller knows (e.g., from dataset metadata).
        min_visibility: Visibility threshold used for scale estimation and
            handedness detection.

    Returns:
        A :class:`NormalizedSequence`; left-handed input comes out mirrored.

    Raises:
        ValueError: If the shape is wrong, ``frame_size`` is non-positive, or
            no frame has a confidently visible torso.
    """
    kps = _validate(keypoints)
    if frame_size is not None:
        width, height = frame_size
        if width <= 0 or height <= 0:
            raise ValueError(f"frame_size must be positive, got {frame_size}")
        kps[:, :, 0] *= width / height

    # Handedness is detected pre-normalization, but on aspect-corrected
    # coordinates so horizontal and vertical wrist travel weigh equally.
    hand: Literal["left", "right"] = (
        detect_dominant_hand(kps, min_visibility) if handedness == "auto" else handedness
    )

    scale = sequence_scale(kps, min_visibility)
    kps[:, :, :2] -= hip_center(kps)[:, None, :]
    kps[:, :, :2] /= scale

    mirrored = hand == "left"
    if mirrored:
        kps = mirror_sequence(kps)
    return NormalizedSequence(keypoints=kps, scale=scale, dominant_hand=hand, mirrored=mirrored)
