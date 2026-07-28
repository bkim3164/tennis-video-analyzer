"""Tests for keypoint normalization.

Built around a synthetic stick figure with known anatomy (torso length 0.2 in
normalized coords) so every invariance — translation, scale, aspect,
handedness — can be asserted against exact expected values.
"""

import numpy as np
import pytest

from tennis_analyzer.pose import (
    MIRROR_PERMUTATION,
    N_LANDMARKS,
    Landmark,
    detect_dominant_hand,
    hip_center,
    mirror_sequence,
    normalize_sequence,
    sequence_scale,
    torso_lengths,
)

TORSO = 0.2  # torso length of the synthetic figure, in raw coordinates


def make_pose(
    center: tuple[float, float] = (0.5, 0.6),
    scale: float = 1.0,
    visibility: float = 1.0,
) -> np.ndarray:
    """Build one frame (33, 3) of a plausible upright figure."""
    cx, cy = center
    kps = np.zeros((N_LANDMARKS, 3), dtype=np.float32)
    kps[:, 0] = cx
    kps[:, 1] = cy - 0.3 * scale  # default everything to head height
    kps[:, 2] = visibility

    def put(lm: Landmark, dx: float, dy: float) -> None:
        kps[lm, 0] = cx + dx * scale
        kps[lm, 1] = cy + dy * scale

    put(Landmark.LEFT_HIP, 0.05, 0.0)
    put(Landmark.RIGHT_HIP, -0.05, 0.0)
    put(Landmark.LEFT_SHOULDER, 0.08, -TORSO)
    put(Landmark.RIGHT_SHOULDER, -0.08, -TORSO)
    put(Landmark.LEFT_ELBOW, 0.14, -0.12)
    put(Landmark.RIGHT_ELBOW, -0.14, -0.12)
    put(Landmark.LEFT_WRIST, 0.18, -0.05)
    put(Landmark.RIGHT_WRIST, -0.18, -0.05)
    put(Landmark.LEFT_KNEE, 0.05, 0.15)
    put(Landmark.RIGHT_KNEE, -0.05, 0.15)
    put(Landmark.LEFT_ANKLE, 0.05, 0.3)
    put(Landmark.RIGHT_ANKLE, -0.05, 0.3)
    return kps


def make_sequence(n_frames: int = 10, **kwargs) -> np.ndarray:
    """Repeat a static pose over n_frames."""
    return np.stack([make_pose(**kwargs)] * n_frames)


def swinging_sequence(hand: Landmark, n_frames: int = 20) -> np.ndarray:
    """A sequence where one wrist sweeps a large arc (a 'stroke')."""
    seq = make_sequence(n_frames)
    t = np.linspace(0, np.pi, n_frames, dtype=np.float32)
    seq[:, hand, 0] += 0.3 * np.sin(t)
    seq[:, hand, 1] += 0.2 * np.cos(t)
    return seq


class TestGeometryHelpers:
    def test_hip_center_is_hip_midpoint(self):
        seq = make_sequence(3, center=(0.4, 0.7))
        centers = hip_center(seq)
        assert centers.shape == (3, 2)
        np.testing.assert_allclose(centers, [[0.4, 0.7]] * 3, atol=1e-6)

    def test_torso_lengths_match_construction(self):
        lengths = torso_lengths(make_sequence(4))
        np.testing.assert_allclose(lengths, TORSO, atol=1e-6)

    def test_sequence_scale_is_median_and_robust_to_outlier_frame(self):
        seq = make_sequence(9)
        # One frame with a tracking blowup: shoulders way off.
        seq[4, Landmark.LEFT_SHOULDER, 1] -= 5.0
        seq[4, Landmark.RIGHT_SHOULDER, 1] -= 5.0
        assert sequence_scale(seq) == pytest.approx(TORSO, abs=1e-6)

    def test_sequence_scale_ignores_low_visibility_frames(self):
        good = make_sequence(5)
        bad = make_sequence(5, scale=3.0, visibility=0.1)  # wrong size, low confidence
        assert sequence_scale(np.concatenate([good, bad])) == pytest.approx(TORSO, abs=1e-6)

    def test_sequence_scale_raises_when_never_visible(self):
        with pytest.raises(ValueError, match="torso"):
            sequence_scale(make_sequence(5, visibility=0.0))


class TestMirror:
    def test_permutation_is_an_involution(self):
        assert (MIRROR_PERMUTATION[MIRROR_PERMUTATION] == np.arange(N_LANDMARKS)).all()

    def test_permutation_swaps_left_right_names(self):
        assert MIRROR_PERMUTATION[Landmark.LEFT_WRIST] == Landmark.RIGHT_WRIST
        assert MIRROR_PERMUTATION[Landmark.RIGHT_HEEL] == Landmark.LEFT_HEEL
        assert MIRROR_PERMUTATION[Landmark.MOUTH_LEFT] == Landmark.MOUTH_RIGHT
        assert MIRROR_PERMUTATION[Landmark.NOSE] == Landmark.NOSE

    def test_double_mirror_is_identity(self):
        seq = swinging_sequence(Landmark.RIGHT_WRIST)
        np.testing.assert_allclose(mirror_sequence(mirror_sequence(seq)), seq, atol=1e-6)

    def test_mirror_flips_x_and_swaps_sides(self):
        seq = make_sequence(2)
        mirrored = mirror_sequence(seq)
        # The new left wrist holds the (negated) old right wrist.
        np.testing.assert_allclose(
            mirrored[:, Landmark.LEFT_WRIST, 0], -seq[:, Landmark.RIGHT_WRIST, 0], atol=1e-6
        )
        np.testing.assert_allclose(
            mirrored[:, Landmark.LEFT_WRIST, 1], seq[:, Landmark.RIGHT_WRIST, 1], atol=1e-6
        )

    def test_mirror_does_not_modify_input(self):
        seq = make_sequence(2)
        before = seq.copy()
        mirror_sequence(seq)
        np.testing.assert_array_equal(seq, before)


class TestHandedness:
    def test_detects_right_hander(self):
        assert detect_dominant_hand(swinging_sequence(Landmark.RIGHT_WRIST)) == "right"

    def test_detects_left_hander(self):
        assert detect_dominant_hand(swinging_sequence(Landmark.LEFT_WRIST)) == "left"

    def test_tie_defaults_to_right(self):
        assert detect_dominant_hand(make_sequence(10)) == "right"

    def test_ignores_low_visibility_wrist_motion(self):
        seq = swinging_sequence(Landmark.LEFT_WRIST)
        seq[:, Landmark.LEFT_WRIST, 2] = 0.1  # big motion, but not trusted
        assert detect_dominant_hand(seq) == "right"


class TestNormalizeSequence:
    def test_output_is_hip_centered_and_torso_scaled(self):
        result = normalize_sequence(make_sequence(5), handedness="right")
        np.testing.assert_allclose(hip_center(result.keypoints), 0.0, atol=1e-5)
        np.testing.assert_allclose(torso_lengths(result.keypoints), 1.0, atol=1e-5)
        assert result.scale == pytest.approx(TORSO, abs=1e-6)

    def test_translation_invariance(self):
        a = normalize_sequence(make_sequence(5, center=(0.3, 0.4)), handedness="right")
        b = normalize_sequence(make_sequence(5, center=(0.7, 0.8)), handedness="right")
        np.testing.assert_allclose(a.keypoints, b.keypoints, atol=1e-5)

    def test_scale_invariance(self):
        near = normalize_sequence(make_sequence(5, scale=2.0), handedness="right")
        far = normalize_sequence(make_sequence(5, scale=0.5), handedness="right")
        np.testing.assert_allclose(near.keypoints, far.keypoints, atol=1e-5)

    def test_left_hander_is_mirrored_to_match_right_hander(self):
        righty_input = swinging_sequence(Landmark.RIGHT_WRIST)
        # A left-hander performing the mirror-image stroke of the righty.
        lefty_input = mirror_sequence(righty_input)
        lefty = normalize_sequence(lefty_input)
        righty = normalize_sequence(righty_input)
        assert lefty.mirrored and lefty.dominant_hand == "left"
        assert not righty.mirrored and righty.dominant_hand == "right"
        # Canonicalization must map both onto identical coordinates.
        np.testing.assert_allclose(lefty.keypoints, righty.keypoints, atol=1e-5)

    def test_handedness_override_skips_detection(self):
        result = normalize_sequence(swinging_sequence(Landmark.LEFT_WRIST), handedness="right")
        assert not result.mirrored
        assert result.dominant_hand == "right"

    def test_aspect_correction_uses_frame_size(self):
        seq = make_sequence(5)
        square = normalize_sequence(seq, frame_size=(1080, 1080), handedness="right")
        wide = normalize_sequence(seq, frame_size=(1920, 1080), handedness="right")
        # Wider frame stretches x before scaling, changing body proportions.
        wrist_x_square = square.keypoints[0, Landmark.LEFT_WRIST, 0]
        wrist_x_wide = wide.keypoints[0, Landmark.LEFT_WRIST, 0]
        assert wrist_x_wide != pytest.approx(wrist_x_square)
        # Square frame_size must equal no aspect correction at all.
        plain = normalize_sequence(seq, handedness="right")
        np.testing.assert_allclose(square.keypoints, plain.keypoints, atol=1e-5)

    def test_nan_frames_stay_nan_and_visibility_passes_through(self):
        seq = make_sequence(6)
        seq[2, :, :2] = np.nan
        seq[2, :, 2] = 0.0
        result = normalize_sequence(seq, handedness="right")
        assert np.isnan(result.keypoints[2, :, :2]).all()
        assert np.isfinite(result.keypoints[[0, 1, 3, 4, 5], :, :2]).all()
        np.testing.assert_array_equal(result.keypoints[:, :, 2], seq[:, :, 2])

    def test_input_is_not_modified(self):
        seq = make_sequence(4)
        before = seq.copy()
        normalize_sequence(seq, frame_size=(1920, 1080))
        np.testing.assert_array_equal(seq, before)

    def test_rejects_bad_shape(self):
        with pytest.raises(ValueError, match="expected"):
            normalize_sequence(np.zeros((10, 17, 3), dtype=np.float32))

    def test_rejects_bad_frame_size(self):
        with pytest.raises(ValueError, match="frame_size"):
            normalize_sequence(make_sequence(3), frame_size=(0, 1080))
