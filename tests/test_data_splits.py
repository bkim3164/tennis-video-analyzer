"""Tests for player-level, skill-stratified splitting."""

import pytest

from tennis_analyzer.data.splits import fold_of, player_level_split

ALL_ACTORS = range(1, 56)  # the full THETIS roster


class TestPlayerLevelSplit:
    def test_every_actor_in_exactly_one_fold(self):
        splits = player_level_split(ALL_ACTORS)
        assigned = [a for members in splits.values() for a in members]
        assert sorted(assigned) == list(ALL_ACTORS)  # no dupes, no dropouts

    def test_deterministic_for_fixed_seed(self):
        assert player_level_split(ALL_ACTORS, seed=7) == player_level_split(ALL_ACTORS, seed=7)

    def test_different_seed_changes_assignment(self):
        assert player_level_split(ALL_ACTORS, seed=1) != player_level_split(ALL_ACTORS, seed=2)

    def test_fraction_sizes_respected(self):
        splits = player_level_split(ALL_ACTORS)
        assert len(splits["train"]) == pytest.approx(0.7 * 55, abs=1.5)
        assert len(splits["val"]) == pytest.approx(0.15 * 55, abs=1.5)
        assert len(splits["test"]) == pytest.approx(0.15 * 55, abs=1.5)

    def test_every_fold_has_both_skill_groups(self):
        splits = player_level_split(ALL_ACTORS)
        for members in splits.values():
            assert any(a <= 31 for a in members), "fold lost all beginners"
            assert any(a > 31 for a in members), "fold lost all experts"

    def test_works_on_partial_actor_sets(self):
        # A half-preprocessed cache: only some actors present.
        actors = [1, 2, 3, 40, 41, 42, 50, 55]
        splits = player_level_split(actors)
        assigned = sorted(a for members in splits.values() for a in members)
        assert assigned == actors

    def test_duplicates_ignored(self):
        splits = player_level_split([1, 1, 2, 2, 40, 40])
        assigned = sorted(a for m in splits.values() for a in m)
        assert assigned == [1, 2, 40]

    @pytest.mark.parametrize(
        "fractions",
        [(0.5, 0.5), (0.7, 0.2, 0.2), (0.7, 0.3, 0.0), (-0.1, 0.6, 0.5)],
    )
    def test_rejects_bad_fractions(self, fractions):
        with pytest.raises(ValueError):
            player_level_split(ALL_ACTORS, fractions=fractions)

    def test_rejects_empty_actor_set(self):
        with pytest.raises(ValueError, match="no actors"):
            player_level_split([])


class TestFoldOf:
    def test_finds_fold(self):
        splits = player_level_split(ALL_ACTORS)
        for fold in ("train", "val", "test"):
            member = next(iter(splits[fold]))
            assert fold_of(member, splits) == fold

    def test_unknown_actor_raises(self):
        splits = player_level_split([1, 2, 3, 40, 41, 42])
        with pytest.raises(KeyError):
            fold_of(99, splits)
