"""Joint losses for a trainable backbone suffix and the Audio Tower."""

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from drama_trainer.core.benchmark import span

from .tower import AudioTower

if TYPE_CHECKING:
    from .backbone import BackboneSuffix


def valid_prefix_indices(audio: Tensor) -> Tensor:
    """Keep the prompt and the EOS predictor, even for a one-frame utterance."""
    # The final True predicts the last audio frame. The following hidden row
    # predicts EOS. A prompt may itself contain an EOS token.
    positions = torch.arange(audio.size(1), device=audio.device)
    last = torch.where(audio, positions, -1).amax(dim=1, keepdim=True)
    keep = positions <= last + 1
    return keep.flatten().nonzero(as_tuple=True)[0]


def semantic_sum(logits: Tensor, frames: Tensor, audio: Tensor) -> Tensor:
    """Class 0 is EOS. Classes 1..V are q0. Exclude prompt and right padding."""
    # batch() has verified the target span, q0 column and final EOS. Include only
    # the first non-audio target after each span, even if the prompt contains EOS.
    after = torch.zeros_like(audio)
    after[:, 1:] = audio[:, :-1]
    supervised = audio | after
    labels = torch.where(audio, frames[:, 1:, 1] + 1, 0)
    return F.cross_entropy(
        logits[supervised].float(), labels[supervised], reduction="sum"
    )


class JointModel(nn.Module):
    split_layer = 32

    def __init__(self, backbone: "BackboneSuffix", tower: AudioTower):
        super().__init__()
        self.backbone = backbone
        self.tower = tower
        self.cfg = tower.cfg

    def set_adapters(self, enabled: bool) -> None:
        self.backbone.set_adapters(enabled)
        self.tower.set_adapters(enabled)

    def forward(
        self,
        prefix: Tensor,
        frames: Tensor,
        mask: Tensor,
        *,
        scores: bool = False,
        profile=None,
    ) -> tuple[Tensor, Tensor]:
        options = {} if profile is None else {"profile": profile}
        backbone_options = options
        if getattr(self.backbone, "compact", False):
            backbone_options = {**options, "valid": valid_prefix_indices(mask)}
        hidden, logits = self.backbone(prefix, **backbone_options)
        # Keep the graph intact: residual CE also trains the suffix.
        with span(profile, "audio_tower"):
            residual = self.tower(hidden, frames, mask, scores=scores, **options)
        return (logits if scores else semantic_sum(logits, frames, mask)), residual
