"""Tests for the ExpertScorer model and its training experiment.

Skipped where torch isn't installed; CI runs them.
"""

import csv
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from helpers_cache import ACTORS, T, make_cache, write_tiny_config  # noqa: E402
from tennis_analyzer.data.dataset import N_FEATURES, make_datasets  # noqa: E402
from tennis_analyzer.data.preprocess import write_index  # noqa: E402
from tennis_analyzer.models import (  # noqa: E402
    ExpertScorer,
    StrokeClassifier,
    StrokeClassifierConfig,
)
from tennis_analyzer.training.expert_experiment import (  # noqa: E402
    ARMS,
    format_results,
    predict_expert,
    run_expert_experiment,
    select_arm,
)
from tennis_analyzer.training.loop import (  # noqa: E402
    EXPERT_OBJECTIVE,
    TrainingConfig,
    load_checkpoint,
    save_checkpoint,
    train,
)

SMALL = StrokeClassifierConfig(hidden_size=16, num_layers=1, dropout=0.0)
SMALL_SCORER = StrokeClassifierConfig(hidden_size=16, num_layers=1, dropout=0.0, n_classes=1)


def make_expert_cache(cache_dir, n_reps=2):
    """The shared stroke cache, with experts swinging at larger amplitude."""
    make_cache(cache_dir, n_reps=n_reps)
    for path in cache_dir.glob("*.npz"):
        with np.load(path) as data:
            record = dict(data)
        if record["is_expert"]:
            record["keypoints"][:, :, 0] *= 2.0
        np.savez_compressed(path, **record)
    write_index(cache_dir)
    return cache_dir


def tiny_config(path):
    sections = "augmentation:\n  max_shift: 2\nbaseline:\n  max_epochs: 50\n"
    return write_tiny_config(path, sections)


class TestExpertScorer:
    def test_one_logit_per_clip(self):
        assert ExpertScorer()(torch.zeros(5, T, N_FEATURES)).shape == (5,)
        assert ExpertScorer()(torch.zeros(1, T, N_FEATURES)).shape == (1,)  # keeps batch dim

    def test_score_is_sigmoid_percent(self):
        model = ExpertScorer(SMALL_SCORER).eval()
        x = torch.randn(4, T, N_FEATURES)
        score = model.score(x)
        assert ((score >= 0) & (score <= 100)).all()
        assert torch.allclose(score, 100 * torch.sigmoid(model(x)))
        assert not score.requires_grad

    def test_rejects_multiclass_config(self):
        with pytest.raises(ValueError, match="n_classes=4"):
            ExpertScorer(StrokeClassifierConfig(n_classes=4))

    def test_from_classifier_reuses_encoder(self):
        classifier = StrokeClassifier(SMALL).eval()
        scorer = ExpertScorer.from_classifier(classifier).eval()
        x = torch.randn(3, T, N_FEATURES)
        assert torch.equal(scorer.embed(x), classifier.embed(x))

    def test_fine_tuning_leaves_classifier_untouched(self):
        classifier = StrokeClassifier(SMALL)
        before = {k: v.clone() for k, v in classifier.state_dict().items()}
        scorer = ExpertScorer.from_classifier(classifier)
        with torch.no_grad():
            for p in scorer.parameters():
                p.add_(1.0)
        assert all(torch.equal(v, before[k]) for k, v in classifier.state_dict().items())


class TestCheckpoints:
    def test_round_trip(self, tmp_path):
        model = ExpertScorer(SMALL_SCORER).eval()
        save_checkpoint(tmp_path / "e.pt", model, extra={"epoch": 3})
        restored, meta = load_checkpoint(tmp_path / "e.pt", ExpertScorer)
        x = torch.randn(2, T, N_FEATURES)
        assert torch.equal(restored(x), model(x))
        assert meta == {"epoch": 3}

    def test_loading_the_wrong_kind_fails_clearly(self, tmp_path):
        save_checkpoint(tmp_path / "e.pt", ExpertScorer(SMALL_SCORER))
        with pytest.raises(ValueError, match="holds a ExpertScorer, not a StrokeClassifier"):
            load_checkpoint(tmp_path / "e.pt")

    def test_untagged_checkpoint_is_a_classifier(self, tmp_path):
        save_checkpoint(tmp_path / "c.pt", StrokeClassifier(SMALL))
        payload = torch.load(tmp_path / "c.pt", weights_only=True)
        del payload["model_type"]
        torch.save(payload, tmp_path / "c.pt")
        assert isinstance(load_checkpoint(tmp_path / "c.pt")[0], StrokeClassifier)


def test_learns_expert_label_on_held_out_players(tmp_path):
    datasets = make_datasets(make_expert_cache(tmp_path / "cache"), seed=0)
    config = TrainingConfig(lr=3e-3, batch_size=16, max_epochs=15, patience=15, seed=0)
    path = tmp_path / "e.pt"
    train(
        ExpertScorer(SMALL_SCORER),
        datasets["train"],
        datasets["val"],
        config,
        checkpoint_path=path,
        objective=EXPERT_OBJECTIVE,
    )
    model, meta = load_checkpoint(path, ExpertScorer)
    assert meta["seed"] == 0
    predictions = predict_expert(model, datasets["test"])
    assert np.mean([(p.logit > 0) == p.is_expert for p in predictions]) > 0.9


class TestExperiment:
    def test_end_to_end(self, tmp_path):
        cache = make_expert_cache(tmp_path / "cache", n_reps=1)
        out, models = tmp_path / "out", tmp_path / "models"
        metrics = run_expert_experiment(
            cache,
            config_path=tiny_config(tmp_path / "c.yaml"),
            out_dir=out,
            checkpoint_dir=models,
            n_splits=2,
        )
        assert json.loads((out / "metrics.json").read_text()) == metrics
        assert [s["seed"] for s in metrics["splits"]] == [42, 43]
        for split in metrics["splits"]:
            assert sum(f["players"] for f in split["folds"].values()) == len(ACTORS)
            for arm in ARMS:
                assert 0.0 <= split[arm]["test"]["auc"] <= 1.0

        # The kept checkpoint reproduces the exported predictions exactly.
        model, _ = load_checkpoint(models / "expert_scorer.pt", ExpertScorer)
        expected = {p.clip_id: p.logit for p in predict_expert(model, make_datasets(cache)["test"])}
        with (out / "predictions.csv").open() as fh:
            rows = [r for r in csv.DictReader(fh) if r["fold"] == "test"]
        assert {r["clip_id"]: float(r["logit"]) for r in rows} == pytest.approx(expected)

        table = format_results(metrics)
        assert all(f"| {arm} |" in table for arm in ARMS)

    def test_rerun_is_identical(self, tmp_path):
        cache = make_expert_cache(tmp_path / "cache", n_reps=1)
        config = tiny_config(tmp_path / "c.yaml")
        a, b = (
            run_expert_experiment(
                cache,
                config_path=config,
                out_dir=tmp_path / name,
                checkpoint_dir=tmp_path / name,
                n_splits=1,
            )
            for name in ("a", "b")
        )
        assert a["splits"] == b["splits"]

    def test_rejects_zero_splits(self, tmp_path):
        with pytest.raises(ValueError, match="at least 1"):
            run_expert_experiment(tmp_path, n_splits=0)


def test_select_arm_uses_validation_and_prefers_simpler_on_ties():
    def split(scratch, pretrained):
        # Test AUC points the other way, and must be ignored.
        return {
            "scratch": {"val_loss": scratch, "test": {"auc": 1 - scratch}},
            "pretrained": {"val_loss": pretrained, "test": {"auc": 0.0}},
        }

    assert select_arm([split(0.6, 0.5), split(0.6, 0.6)]) == "pretrained"
    assert select_arm([split(0.5, 0.5)]) == "scratch"
