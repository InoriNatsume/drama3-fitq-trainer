"""Joint losses for a trainable backbone suffix and the Audio Tower."""

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .tower import AudioTower

if TYPE_CHECKING:
    from .backbone import BackboneSuffix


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
        self, prefix: Tensor, frames: Tensor, mask: Tensor, *, scores: bool = False
    ) -> tuple[Tensor, Tensor]:
        hidden, logits = self.backbone(prefix)
        # Keep the graph intact: residual CE also trains the suffix.
        residual = self.tower(hidden, frames, mask, scores=scores)
        return (logits if scores else semantic_sum(logits, frames, mask)), residual
