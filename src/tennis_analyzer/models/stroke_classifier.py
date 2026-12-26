"""StrokeClassifier: a BiGRU over normalized keypoint sequences.

Why this architecture (and not something bigger): the input is already a
highly structured, low-dimensional signal — 60 frames x 99 features of
normalized pose, not pixels. A 2-layer bidirectional GRU over that sequence
captures the temporal shape of a swing (preparation → contact →
follow-through) with ~0.5M parameters and trains in minutes on CPU, which is
the point of the pose-first pipeline. Bidirectionality matters because a
stroke's identity is often clearest *after* contact (follow-through height
separates flat forehands from slices, for instance), so frames benefit from
right-to-left context too.

The backbone (GRU + pooling) lives in :class:`PoseBackbone`, separate from
the classification head, so the ExpertScorer can put a binary head on the
same encoder.

Hyperparameters live in ``configs/stroke_classifier.yaml`` so experiments
change a file, not the code.
"""

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import nn

from tennis_analyzer.data.dataset import N_FEATURES


@dataclass(frozen=True)
class StrokeClassifierConfig:
    """Hyperparameters of the StrokeClassifier.

    Attributes:
        input_size: Features per frame (33 landmarks x (x, y, visibility)).
        hidden_size: GRU hidden units per direction.
        num_layers: Stacked GRU layers.
        dropout: Dropout between GRU layers and before the head.
        n_classes: Output classes (v1: forehand, backhand, backhand-2h, serve);
            1 for the ExpertScorer's single logit.
        bidirectional: Whether the GRU reads the sequence both ways.
    """

    input_size: int = N_FEATURES
    hidden_size: int = 128
    num_layers: int = 2
    dropout: float = 0.3
    n_classes: int = 4
    bidirectional: bool = True

    @property
    def embedding_size(self) -> int:
        """Size of the pooled sequence embedding ``embed()`` produces."""
        return self.hidden_size * (2 if self.bidirectional else 1)


def load_model_config(path: Path | str) -> StrokeClassifierConfig:
    """Load the ``model:`` section of a YAML config file.

    Unknown keys are rejected rather than ignored — a typo'd hyperparameter
    that silently falls back to a default is the worst kind of experiment
    bug.

    Args:
        path: YAML file with a top-level ``model`` mapping.

    Returns:
        The parsed config.

    Raises:
        ValueError: If the ``model`` section is missing or has unknown keys.
    """
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text())
    if "model" not in raw:
        raise ValueError(f"{path} has no 'model' section")
    known = {f.name for f in fields(StrokeClassifierConfig)}
    unknown = set(raw["model"]) - known
    if unknown:
        raise ValueError(f"unknown model config keys: {sorted(unknown)}")
    return StrokeClassifierConfig(**raw["model"])


class PoseBackbone(nn.Module):
    """GRU encoder shared by every model that reads keypoint windows.

    Subclasses add a ``head``. Sharing by inheritance keeps the encoder's
    parameters under the same ``gru.*`` names in each model, which is what
    lets one model's trained backbone be loaded into another.

    Attributes:
        config: The hyperparameters this instance was built with.
    """

    def __init__(self, config: StrokeClassifierConfig) -> None:
        """Build the encoder.

        Args:
            config: Hyperparameters.
        """
        super().__init__()
        self.config = config
        cfg = config
        self.gru = nn.GRU(
            input_size=cfg.input_size,
            hidden_size=cfg.hidden_size,
            num_layers=cfg.num_layers,
            batch_first=True,
            bidirectional=cfg.bidirectional,
            # nn.GRU applies inter-layer dropout only when num_layers > 1
            # and warns otherwise, so mirror that condition here.
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
        )

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a batch of sequences into fixed-size embeddings.

        Uses the final hidden state of the last GRU layer — for the
        bidirectional case, the forward direction's state at t=T and the
        backward direction's at t=1, concatenated, so the embedding has
        digested the sequence end-to-end in both directions.

        Args:
            x: ``(B, T, input_size)`` float32 batch.

        Returns:
            ``(B, embedding_size)`` embeddings.

        Raises:
            ValueError: If the input isn't ``(B, T, input_size)``.
        """
        if x.ndim != 3 or x.shape[-1] != self.config.input_size:
            raise ValueError(
                f"expected (B, T, {self.config.input_size}) input, got {tuple(x.shape)}"
            )
        _, h_n = self.gru(x)  # h_n: (num_layers * num_directions, B, hidden)
        if self.config.bidirectional:
            # Last layer occupies the final two slots: [forward, backward].
            return torch.cat([h_n[-2], h_n[-1]], dim=1)
        return h_n[-1]


class StrokeClassifier(PoseBackbone):
    """BiGRU sequence classifier for stroke windows.

    Attributes:
        config: The hyperparameters this instance was built with.
    """

    def __init__(self, config: StrokeClassifierConfig | None = None) -> None:
        """Build the network.

        Args:
            config: Hyperparameters; defaults to :class:`StrokeClassifierConfig`.
        """
        super().__init__(config or StrokeClassifierConfig())
        cfg = self.config
        self.head = nn.Sequential(
            nn.LayerNorm(cfg.embedding_size),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.embedding_size, cfg.n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute class logits for a batch of sequences.

        Args:
            x: ``(B, T, input_size)`` float32 batch.

        Returns:
            ``(B, n_classes)`` unnormalized logits.
        """
        return self.head(self.embed(x))
