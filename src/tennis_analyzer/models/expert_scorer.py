"""ExpertScorer: how much does this swing look like an expert's?

The same GRU encoder as the StrokeClassifier with a single-logit head,
trained on THETIS's beginner/expert labels. The sigmoid of that logit times
100 is the raw technique score.

Two things the score is *not*:

- It is not a graded judgement. The labels are binary, so 70 means "the
  model leans expert", not "70% as good as an expert".
- It is not calibrated. A network trained on a few dozen players tends to be
  overconfident; mapping logits to trustworthy per-stroke scores is a
  separate step fitted on held-out players.
"""

from dataclasses import replace

import torch
from torch import nn

from tennis_analyzer.models.stroke_classifier import (
    PoseBackbone,
    StrokeClassifier,
    StrokeClassifierConfig,
)


class ExpertScorer(PoseBackbone):
    """Binary expert/beginner model over stroke windows.

    Attributes:
        config: The hyperparameters this instance was built with
            (``n_classes`` is always 1).
    """

    def __init__(self, config: StrokeClassifierConfig | None = None) -> None:
        """Build the network.

        Args:
            config: Hyperparameters; defaults to the StrokeClassifier's with
                a single output.

        Raises:
            ValueError: If ``config.n_classes`` isn't 1.
        """
        cfg = config or StrokeClassifierConfig(n_classes=1)
        if cfg.n_classes != 1:
            raise ValueError(f"ExpertScorer has one output, got n_classes={cfg.n_classes}")
        super().__init__(cfg)
        self.head = nn.Sequential(
            nn.LayerNorm(cfg.embedding_size),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.embedding_size, 1),
        )

    @classmethod
    def from_classifier(cls, classifier: StrokeClassifier) -> "ExpertScorer":
        """Start from a trained StrokeClassifier's encoder.

        Copies the GRU weights and leaves the head freshly initialized. The
        copy is independent: training the scorer never alters the classifier.

        Args:
            classifier: Model whose backbone to reuse.

        Returns:
            A scorer with the same backbone hyperparameters and weights.
        """
        scorer = cls(replace(classifier.config, n_classes=1))
        scorer.gru.load_state_dict(classifier.gru.state_dict())
        return scorer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the expert logit for a batch of sequences.

        Args:
            x: ``(B, T, input_size)`` float32 batch.

        Returns:
            ``(B,)`` logits; positive means "more likely expert".
        """
        return self.head(self.embed(x)).squeeze(-1)

    @torch.no_grad()
    def score(self, x: torch.Tensor) -> torch.Tensor:
        """Score swings from 0 (beginner-like) to 100 (expert-like).

        Call in eval mode; dropout would otherwise make scores random.

        Args:
            x: ``(B, T, input_size)`` float32 batch.

        Returns:
            ``(B,)`` uncalibrated scores in ``[0, 100]``.
        """
        return 100.0 * torch.sigmoid(self(x))
