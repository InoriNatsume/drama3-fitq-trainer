"""Teacher-forced Drama 3 Audio Tower. See CREDITS.md and native/NOTICE."""

import math
from dataclasses import dataclass, fields

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from drama_trainer.core.benchmark import checkpoint_block


@dataclass(frozen=True)
class Shape:
    dim: int = 2048
    n_head: int = 16
    n_local_heads: int = 2
    head_dim: int = 256
    intermediate_size: int = 6144
    shared_enrichment_layers: int = 4
    num_codebooks: int = 10
    vocab_size: int = 4096
    norm_eps: float = 1e-6
    rope_base: float = 10000000.0
    rotary_percent: float = 0.25
    rotary_interleaved: bool = True
    vq_backbone_codebooks: int = 1
    semantic_start_token_id: int = 248099
    eos_token_id: int = 248046

    @classmethod
    def from_config(cls, config: dict) -> "Shape":
        ac = config["audio_decoder_config"]
        values = {f.name: ac[f.name] for f in fields(cls) if f.name in ac}
        for key in ("semantic_start_token_id", "eos_token_id"):
            if key in config:
                values[key] = config[key]
        shape = cls(**values)
        if (
            not ac.get("attention_output_gate", True)
            or shape.n_head % shape.n_local_heads
        ):
            raise ValueError("지원하지 않는 attention 구조입니다.")
        if (
            shape.num_codebooks,
            shape.shared_enrichment_layers,
            shape.dim,
            shape.vocab_size,
        ) != (10, 4, 2048, 4096):
            raise ValueError("Drama 3 Audio Tower 설정을 확인하세요.")
        return shape

    @property
    def depth(self) -> int:
        return self.shared_enrichment_layers + self.num_codebooks - 1

    def prefix(self, index: int) -> str:
        if index < self.shared_enrichment_layers:
            return f"audio_decoder_mtp_shared.layers.{index}."
        return f"audio_decoder_mtp.layers.{index - self.shared_enrichment_layers}."

    def semantic(self, rows: Tensor) -> Tensor:
        index = rows[..., 0] - self.semantic_start_token_id
        return (index >= 0) & (index < self.vocab_size)


@dataclass(frozen=True)
class LoRA:
    rank: int = 16
    alpha: float = 32.0
    dropout: float = 0.05
    groups: tuple[str, ...] = ("tower_attn", "tower_mlp")


class Projection(nn.Module):
    """The base tensor is a buffer. Only the two FP32 factors enter the optimizer."""

    def __init__(self, weight: Tensor, tuning: LoRA | None):
        super().__init__()
        self.register_buffer("base", weight.detach(), persistent=False)
        self.enabled = tuning is not None
        if tuning is not None:
            self.scale = tuning.alpha / tuning.rank
            self.dropout = nn.Dropout(tuning.dropout)
            self.a = nn.Parameter(
                torch.empty(
                    tuning.rank,
                    weight.shape[1],
                    device=weight.device,
                    dtype=torch.float32,
                )
            )
            self.b = nn.Parameter(
                torch.zeros(
                    weight.shape[0],
                    tuning.rank,
                    device=weight.device,
                    dtype=torch.float32,
                )
            )
            nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x: Tensor) -> Tensor:
        out = F.linear(x, self.base)
        return self._adapt(x.float() if self.enabled else x, out)

    def _adapt(self, x: Tensor, out: Tensor) -> Tensor:
        # Fused projections share x in FP32 but draw independent dropout masks.
        if not self.enabled:
            return out
        if self.training and self.dropout.p:
            x = self.dropout(x)
        delta = F.linear(F.linear(x, self.a), self.b)
        return torch.add(out, delta, alpha=self.scale).to(out.dtype)

    def merged(self) -> Tensor:
        if not self.enabled:
            return self.base
        return (self.base.float() + self.scale * (self.b @ self.a)).to(self.base.dtype)


def norm(x: Tensor, w: Tensor, eps: float) -> Tensor:
    z = x.float()
    return (
        z * torch.rsqrt(z.square().mean(-1, keepdim=True) + eps) * (1 + w.float())
    ).to(x.dtype)


def rotate(x: Tensor, angles: tuple[Tensor, Tensor], interleaved: bool) -> Tensor:
    cos, sin = angles
    width = 2 * cos.shape[-1]
    if not width:
        return x
    part = x[..., :width].float()
    if interleaved:
        a, b = part[..., ::2], part[..., 1::2]
    else:
        a, b = part.chunk(2, dim=-1)
    # Reuse the products and cast before assembling the two halves.
    first = (a * cos).sub_(b * sin).to(x.dtype)
    second = (a * sin).add_(b * cos).to(x.dtype)
    if not interleaved:
        return torch.cat((first, second, x[..., width:]), -1)
    rotated = torch.stack((first, second), dim=-1).flatten(-2)
    if width == x.shape[-1]:
        return rotated
    return torch.cat((rotated, x[..., width:]), -1)


def _causal_attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    if q.size(1) == k.size(1):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    try:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    except TypeError as exc:
        if "enable_gqa" not in str(exc):
            raise
    except NotImplementedError:
        pass
    except RuntimeError as exc:
        # Only retry unsupported backends. Propagate unrelated failures (e.g. OOM).
        if not any(
            s in str(exc).lower()
            for s in ("gqa", "grouped query", "no available kernel")
        ):
            raise
    repeat = q.size(1) // k.size(1)
    return F.scaled_dot_product_attention(
        q,
        k.repeat_interleave(repeat, 1),
        v.repeat_interleave(repeat, 1),
        is_causal=True,
    )


ATTN = "transformer_layer.attention."
FFN = "transformer_layer.feed_forward."


class Block(nn.Module):
    def __init__(
        self, cfg: Shape, weights: dict[str, Tensor], index: int, tuning: LoRA
    ):
        super().__init__()
        self.cfg = cfg
        self.prefix = cfg.prefix(index)
        d, mid = cfg.dim, cfg.intermediate_size
        q, kv = cfg.n_head * cfg.head_dim, cfg.n_local_heads * cfg.head_dim

        def get(key: str, *shape: int) -> Tensor:
            name = self.prefix + key + ".weight"
            tensor = weights[name]
            if tuple(tensor.shape) != shape:
                raise ValueError(f"가중치 차원 불일치 {name}")
            return tensor.detach()

        emb = (
            "semantic_embedding"
            if index < cfg.shared_enrichment_layers
            else "codebook_embedding"
        )
        if self.prefix + emb + ".weight" not in weights:
            emb = (
                "codebook_embedding"
                if emb == "semantic_embedding"
                else "semantic_embedding"
            )
        self.register_buffer("embedding", get(emb, cfg.vocab_size, d), persistent=False)
        for short, key, size in [
            ("enorm", "enorm", d),
            ("hnorm", "hnorm", d),
            ("anorm", "transformer_layer.attention_norm", d),
            ("qnorm", ATTN + "q_norm", cfg.head_dim),
            ("knorm", ATTN + "k_norm", cfg.head_dim),
            ("fnorm", "transformer_layer.ffn_norm", d),
            ("final", "final_layernorm", d),
        ]:
            self.register_buffer(short, get(key, size), persistent=False)

        attn = tuning if "tower_attn" in tuning.groups else None
        mlp = tuning if "tower_mlp" in tuning.groups else None
        self.eh = Projection(get("eh_proj", d, 2 * d), mlp)
        # Say-A uses four contiguous spans, not alternating Q/gate per head.
        self._qkv_sizes = (q, q, kv, kv)
        self.register_buffer(
            "_wqkv_base",
            get(ATTN + "wqkv", 2 * q + 2 * kv, d).contiguous(),
            persistent=False,
        )
        self.q, self.gate, self.k, self.v = [
            Projection(w, attn) for w in self._wqkv_base.split(self._qkv_sizes)
        ]
        self.out = Projection(get(ATTN + "wo", d, q), attn)
        self.register_buffer(
            "_w13_base",
            torch.cat((get(FFN + "w1", mid, d), get(FFN + "w3", mid, d))),
            persistent=False,
        )
        w1, w3 = self._w13_base.chunk(2)
        self.w1 = Projection(w1, mlp)
        self.w2 = Projection(get(FFN + "w2", d, mid), mlp)
        self.w3 = Projection(w3, mlp)

    def _apply(self, fn, recurse=True):
        # Module.to() transforms each buffer separately. Restore the shared views.
        super()._apply(fn, recurse=recurse)
        self.q.base, self.gate.base, self.k.base, self.v.base = self._wqkv_base.split(
            self._qkv_sizes
        )
        self.w1.base, self.w3.base = self._w13_base.chunk(2)
        return self

    def forward(self, h: Tensor, e: Tensor, angles: tuple[Tensor, Tensor]) -> Tensor:
        cfg = self.cfg
        eps = cfg.norm_eps
        x = self.eh(torch.cat((norm(e, self.enorm, eps), norm(h, self.hnorm, eps)), -1))
        y = norm(x, self.anorm, eps)

        def heads(t: Tensor) -> Tensor:
            return t.unflatten(-1, (-1, cfg.head_dim)).transpose(1, 2)

        q, gate, k, v = F.linear(y, self._wqkv_base).split(self._qkv_sizes, -1)
        if self.q.enabled or self.k.enabled or self.v.enabled or self.gate.enabled:
            y = y.float()
            # Preserve the original q, k, v, gate dropout draw order.
            q = self.q._adapt(y, q)
            k = self.k._adapt(y, k)
            v = self.v._adapt(y, v)
            gate = self.gate._adapt(y, gate)
        q = rotate(norm(heads(q), self.qnorm, eps), angles, cfg.rotary_interleaved)
        k = rotate(norm(heads(k), self.knorm, eps), angles, cfg.rotary_interleaved)
        a = _causal_attention(q, k, heads(v)).transpose(1, 2).flatten(-2)
        gated = (a.float() * gate.float().sigmoid()).to(a.dtype)
        x = x + self.out(gated)
        y = norm(x, self.fnorm, eps)
        w1, w3 = F.linear(y, self._w13_base).chunk(2, dim=-1)
        if self.w1.enabled or self.w3.enabled:
            shared = y.float()
            w1 = self.w1._adapt(shared, w1)
            w3 = self.w3._adapt(shared, w3)
        ff = (F.silu(w1.float()) * w3.float()).to(y.dtype)
        return norm(x + self.w2(ff), self.final, eps)

    def merged_weights(self) -> dict[str, Tensor]:
        merged = {}
        if self.q.enabled:
            merged[ATTN + "wqkv"] = torch.cat(
                [m.merged() for m in (self.q, self.gate, self.k, self.v)]
            )
            merged[ATTN + "wo"] = self.out.merged()
        if self.eh.enabled:
            merged["eh_proj"] = self.eh.merged()
            for name in ("w1", "w2", "w3"):
                merged[FFN + name] = getattr(self, name).merged()
        return {self.prefix + k + ".weight": v for k, v in merged.items()}


class AudioTower(nn.Module):
    def __init__(
        self,
        cfg: Shape,
        weights: dict[str, Tensor],
        tuning: LoRA,
        checkpointing: bool = False,
    ):
        super().__init__()
        self.cfg = cfg
        self.checkpointing = checkpointing
        self._rope_cache: tuple[torch.dtype, Tensor, Tensor] | None = None
        self.blocks = nn.ModuleList(
            Block(cfg, weights, i, tuning) for i in range(cfg.depth)
        )
        table = weights["audio_decoder.codebook_embeddings.weight"].detach()
        self.register_buffer(
            "table",
            table.reshape(cfg.num_codebooks * cfg.vocab_size, cfg.dim),
            persistent=False,
        )
        for i in range(cfg.num_codebooks - 1):
            head = weights[f"audio_decoder_mtp.heads.{i}.weight"].detach()
            if tuple(head.shape) != (cfg.vocab_size, cfg.dim):
                raise ValueError("출력 가중치 차원 불일치")
            self.register_buffer(f"head_{i}", head, persistent=False)

    def _angles(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        length = hidden.size(1)
        cache = self._rope_cache
        if cache is not None:
            dtype, cos, sin = cache
            if (
                dtype == hidden.dtype
                and cos.device == hidden.device
                and cos.size(0) >= length
            ):
                return cos[:length], sin[:length]

        # An evaluation pass can populate the cache before a training backward.
        with torch.inference_mode(False):
            width = int(self.cfg.head_dim * self.cfg.rotary_percent)
            pos = torch.arange(length, device=hidden.device, dtype=torch.float32)
            freq = self.cfg.rope_base ** (
                -torch.arange(0, width, 2, device=hidden.device).float() / width
            )
            angle = torch.outer(pos, freq)
            cos = angle.cos().to(hidden.dtype).float()
            sin = angle.sin().to(hidden.dtype).float()
        self._rope_cache = hidden.dtype, cos, sin
        return cos, sin

    def set_adapters(self, enabled: bool) -> None:
        for module in self.modules():
            if isinstance(module, Projection) and hasattr(module, "a"):
                module.enabled = enabled

    def forward(
        self,
        hidden: Tensor,
        frames: Tensor,
        mask: Tensor,
        *,
        scores: bool = False,
        profile=None,
    ) -> Tensor:
        # Right padding lies strictly in the future of every valid query.
        cfg = self.cfg
        prev, nxt = frames[:, :-1], frames[:, 1:]
        first = 1 + cfg.vq_backbone_codebooks
        offsets = (
            torch.arange(first, cfg.num_codebooks, device=frames.device)
            * cfg.vocab_size
        )
        ids = prev[..., 1 + first :].clamp(0, cfg.vocab_size - 1) + offsets
        extra = F.embedding(ids, self.table).float().sum(-2).to(hidden.dtype)
        extra = extra * cfg.semantic(prev).unsqueeze(-1)
        valid = cfg.semantic(nxt).unsqueeze(-1)
        angles = self._angles(hidden)
        values = []
        targets = nxt[..., 2:][mask]
        for i, block in enumerate(self.blocks):
            residual = i - cfg.shared_enrichment_layers
            code = nxt[..., 1 + max(0, residual)].clamp(0, cfg.vocab_size - 1)
            e = F.embedding(code, block.embedding) * valid
            if i == 0:
                e = e + extra
            if self.training and self.checkpointing:
                hidden = checkpoint_block(
                    profile, "recompute.audio_tower", block, hidden, e, angles
                )
            else:
                hidden = block(hidden, e, angles)
            if residual >= 0:
                logits = F.linear(
                    hidden[mask], getattr(self, f"head_{residual}")
                ).float()
                if scores:
                    values.append(logits)
                else:
                    values.append(
                        F.cross_entropy(logits, targets[:, residual], reduction="sum")
                    )
        return torch.stack(values, dim=1 if scores else 0)
