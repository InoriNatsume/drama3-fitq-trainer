# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Embedding rules adapted from Say-A, copyright 2026 Say-A Contributors.
"""Stream frozen FITQ2 backbone layers up to the unnormalized suffix input."""

import json
from collections.abc import Sequence
from contextlib import ExitStack
from functools import cached_property
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from drama_trainer.config import EXIT_INPUT, EXPERT_MODES, Failure

from ..kernels import fitq_weights as fitq
from ..model.backbone import BackboneLayer, BackboneSuffix, TextShape
from ..model.tower import LoRA, Shape


def _mix_audio(
    frames: Tensor, text: Tensor, codebook_embeds: Tensor | None, cfg: Shape
) -> Tensor:
    # tower_embed_backbone_kernel consumes residuals 1..k. Codebook zero
    # is already represented by the semantic token in the language table.
    k = cfg.vq_backbone_codebooks
    if not k:
        return text
    audio = cfg.semantic(frames)
    if codebook_embeds is None:
        if audio.any():
            raise ValueError("음성 코드북 임베딩이 필요합니다.")
        return text
    table = codebook_embeds.reshape(cfg.num_codebooks, cfg.vocab_size, cfg.dim)
    extra = torch.zeros_like(text, dtype=torch.float32)
    for cb in range(1, k + 1):
        ids = frames[..., 1 + cb].clamp(0, cfg.vocab_size - 1)
        extra.add_(F.embedding(ids, table[cb]).float())
    # The CUDA kernel rounds the residual sum before mixing in FP32.
    mixed = (text.float() + extra.to(text.dtype).float()) * ((1 + k) ** -0.5)
    return torch.where(audio.unsqueeze(-1), mixed.to(text.dtype), text)


def embed_frames(
    frames: Tensor, embed_tokens: Tensor, codebook_embeds: Tensor | None, cfg: Shape
) -> Tensor:
    """Embed every supplied row. The extractor omits EOS before this step."""
    return _mix_audio(
        frames, F.embedding(frames[..., 0], embed_tokens), codebook_embeds, cfg
    )


def _layer_weights(reader: fitq._Reader, index: int, device: str) -> dict[str, Tensor]:
    # load_dense is suffix-only and also loads the output head. Keep just
    # this layer in its rotated layout for BackboneLayer's Plain8Projection.
    prefix = f"model.language_model.layers.{index}."
    weights = {}
    for name, rec in reader.records.items():
        if not name.startswith(prefix) or ".mlp.experts." in name:
            continue
        shape = rec["shape"]
        if rec["kind"] == "exact":
            fp32 = name.endswith((".A_log", ".dt_bias"))
            weights[name] = (
                reader.part(rec, "data")
                .reshape(shape)
                .to(device=device, dtype=torch.float32 if fp32 else torch.bfloat16)
            )
        elif rec["kind"] == "plain8" and rec["rot_in"] == rec["rot_out"] == 128:
            q = reader.part(rec, "u8").reshape(shape).to(device)
            scale = reader.part(rec, "s_row").reshape(shape[0], 1).to(device)
            if q.dtype != torch.uint8 or scale.dtype != torch.float32:
                raise ValueError(f"Invalid plain8 matrix {name}")
            weights[name] = ((q.float() - 128) * scale).bfloat16()
            weights[name + ".sign_in"] = reader.input_signs(rec).to(device)
            weights[name + ".sign_out"] = fitq._signs(
                reader.part(rec, "out_signs"), shape[0]
            ).to(device)
        else:
            raise ValueError(f"Unsupported FITQ prefix matrix {name}")
    return weights


class PrefixExtractor:
    """Read a local FITQ2 checkpoint without constructing a training run."""

    # Use the same cached BF16 rotary tables as the suffix.
    _rope = BackboneSuffix._rope

    def __init__(
        self,
        model_dir: str | Path,
        device: str = "cuda",
        *,
        split_layer: int = 32,
        expert_mode: str = "packed64",
    ):
        root = Path(model_dir)
        model = json.loads((root / "config.json").read_bytes())
        self.cfg = TextShape.from_config(model)
        self.shape = Shape.from_config(model)
        end = self.shape.semantic_start_token_id + self.shape.vocab_size - 1
        if (
            self.cfg.hidden_size != self.shape.dim
            or model.get("semantic_end_token_id", end) != end
            or not 0 <= self.shape.vq_backbone_codebooks < self.shape.num_codebooks
            or not 0 <= split_layer <= self.cfg.num_hidden_layers
            or expert_mode not in EXPERT_MODES
        ):
            raise ValueError("Drama 3 prefix 설정 오류")
        self.device = device
        self.split_layer = split_layer
        self.expert_mode = expert_mode
        self._rope_cache = None

        self.manifest = json.loads((root / "fitq_manifest.json").read_bytes())
        if self.manifest["format"] != "FITQ" or self.manifest["version"] != 2:
            raise ValueError("FITQ 2.0 가중치가 필요합니다.")
        self.shards = []
        for entry in self.manifest["meta"]["shards"]:
            name = entry if isinstance(entry, str) else entry["file"]
            if Path(name).name != name or not name.endswith(".safetensors"):
                raise ValueError("잘못된 FITQ shard 경로")
            self.shards.append(root / name)
        emb = self.manifest["tensors"]["model.language_model.embed_tokens.weight"]
        vocab = model["text_config"].get("vocab_size", 252288)
        if (
            emb["shape"] != [vocab, self.cfg.hidden_size]
            or not 0 <= self.shape.semantic_start_token_id <= end < vocab
            or not 0 <= self.shape.eos_token_id < vocab
        ):
            raise ValueError("토큰 임베딩 차원 오류")

    @cached_property
    def _decoder(self):
        if self.expert_mode.startswith("packed"):
            return fitq.compile_product(
                arch=torch.cuda.get_device_capability(self.device)
            )
        return fitq._compile_decoder()

    def _experts(self, reader: fitq._Reader, index: int) -> fitq.RoutedExperts:
        mode = self.expert_mode
        rows = int(mode[6:]) if mode.startswith("packed") else 0
        experts = fitq.RoutedExperts(
            fitq._pool(reader, self.device, self._decoder, index, "gate_up", rows),
            fitq._pool(reader, self.device, self._decoder, index, "down", rows),
        )
        experts.compact = mode == "compact"
        return experts

    def _embed(self, reader: fitq._Reader, frames: Tensor) -> Tensor:
        # Gather from memory-mapped CPU tables before copying to the GPU.
        rec = reader.records["model.language_model.embed_tokens.weight"]
        ids = frames[..., 0]
        table = None
        if self.shape.vq_backbone_codebooks:
            cb = reader.records["audio_decoder.codebook_embeddings.weight"]
            if cb["kind"] != "exact":
                raise ValueError("Expected exact codebook embeddings")
            table = reader.part(cb, "data").reshape(cb["shape"])
        if rec["kind"] == "exact":
            tokens = reader.part(rec, "data").reshape(rec["shape"])
            text = F.embedding(ids, tokens).bfloat16()
        elif rec["kind"] == "int8row":
            q = reader.part(rec, "u8").reshape(rec["shape"])
            scale = reader.part(rec, "scale").view(torch.float16).reshape(len(q))
            text = (
                (F.embedding(ids, q).float() - 128) * scale[ids, None].float()
            ).bfloat16()
        else:
            raise ValueError("Unsupported FITQ token embedding")
        return _mix_audio(frames, text, table, self.shape).to(self.device)

    def _chunk(self, reader: fitq._Reader, frames: Sequence[Tensor]) -> list[Tensor]:
        rows = []
        for frame in frames:
            if (
                frame.ndim != 2
                or frame.size(1) != self.shape.num_codebooks + 1
                or frame.dtype != torch.long
                or len(frame) < 3
                or frame[-1, 0].item() != self.shape.eos_token_id
            ):
                raise Failure(
                    EXIT_INPUT,
                    "입력 프레임 또는 EOS 경계 오류",
                    stage="cache",
                    component="prefix.extractor",
                )
            rows.append(frame[:-1].cpu())
        lengths = [len(row) for row in rows]
        padded = pad_sequence(rows, batch_first=True)
        x = self._embed(reader, padded)
        angles = self._rope(x)
        # Right padding is causal. Bound the per-expert padded bmm workspace
        # in dense mode even when every token routes to the same expert.
        budget = 8192 if self.expert_mode.startswith("packed") else 2048
        batch = max(1, budget // x.size(1))
        parts = x.split(batch)
        valid = [None] * len(parts)
        if min(lengths) != max(lengths):
            mask = torch.arange(x.size(1)) < torch.tensor(lengths)[:, None]
            valid = [
                m.flatten().nonzero().flatten().to(self.device)
                for m in mask.split(batch)
            ]
        for i in range(self.split_layer):
            layer = BackboneLayer(
                self.cfg,
                i,
                _layer_weights(reader, i, self.device),
                self._experts(reader, i),
                LoRA(groups=()),
            ).eval()
            for part, indices in zip(parts, valid, strict=True):
                part.copy_(layer(part, angles, valid=indices))
            del layer
        # Never apply the final norm or include EOS in the cached state.
        with torch.inference_mode(False):
            states = x.cpu()
            return [states[i, :length].clone() for i, length in enumerate(lengths)]

    @torch.inference_mode()
    def extract_many(
        self, frames_list: Sequence[Tensor], *, chunk_size: int = 16
    ) -> list[Tensor]:
        """Load each layer once per chunk and preserve input order and lengths."""
        if chunk_size < 1:
            raise ValueError("chunk_size는 양수여야 합니다.")
        result = []
        with ExitStack() as stack:
            reader = fitq._Reader(self, stack)
            for start in range(0, len(frames_list), chunk_size):
                result.extend(
                    self._chunk(reader, frames_list[start : start + chunk_size])
                )
        return result

    def extract_one(self, frames: Tensor) -> Tensor:
        return self.extract_many([frames])[0]
