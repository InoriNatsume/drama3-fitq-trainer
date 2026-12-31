"""Differentiable Drama 3 backbone suffix on top of frozen prefix states.

Weights use native FITQ tensor names. See CREDITS.md and native/NOTICE for
the corresponding Say-A inference operations.
"""

import json
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .fitq_weights import Plain8Projection
from .tower import LoRA, Projection, norm, rotate

if TYPE_CHECKING:
    from .runtime import Run


@dataclass(frozen=True)
class TextShape:
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000000.0
    partial_rotary_factor: float = 0.25
    rotary_interleaved: bool = False
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_value_head_dim: int = 128
    linear_num_value_heads: int = 32
    num_experts: int = 256
    num_experts_per_tok: int = 8
    shared_expert_intermediate_size: int = 512
    layer_types: tuple[str, ...] = (
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    ) * 10

    @classmethod
    def from_config(cls, config: dict) -> "TextShape":
        text = config["text_config"]
        if not all(
            text.get(key, True)
            for key in (
                "attn_output_gate",
                "use_qk_norm",
                "shared_expert_gate",
                "layernorm_zero_centered_gamma",
            )
        ):
            raise ValueError("지원하지 않는 Drama 3 Backbone 설정입니다.")
        vals = {f.name: text[f.name] for f in fields(cls) if f.name in text}
        rope = text.get("rope_parameters") or {}
        for key in ("rope_theta", "partial_rotary_factor"):
            if key in rope:
                vals[key] = rope[key]
        if "layer_types" in vals:
            vals["layer_types"] = tuple(vals["layer_types"])
        result = cls(**vals)
        if (
            result.num_hidden_layers != len(result.layer_types)
            or set(result.layer_types) - {"linear_attention", "full_attention"}
            or result.linear_num_value_heads % result.linear_num_key_heads
            or result.num_attention_heads % result.num_key_value_heads
            or not 1 <= result.num_experts_per_tok <= result.num_experts
            or not 0 < result.rot_dim <= result.head_dim
            or result.rot_dim % 2
        ):
            raise ValueError("Backbone 레이어 및 헤드 설정을 확인하세요.")
        return result

    @property
    def rot_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)


def _gated_delta(
    q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor, chunk_size: int = 64
) -> Tensor:
    """FP32 recurrence with [batch, head, time, dim] inputs and scalar gates.

    Within each chunk, eliminate the state to solve for all rank-one updates
    in a unit lower-triangular system. Only the last state crosses a boundary.
    """
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) * (q.size(-1) ** -0.5)
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    state = q.new_zeros((*q.shape[:2], q.size(-1), v.size(-1)))
    out = []
    for start in range(0, q.size(2), chunk_size):
        span = slice(start, start + chunk_size)
        qc, kc, vc = q[:, :, span], k[:, :, span], v[:, :, span]
        b = beta[:, :, span, None]
        log_decay = g[:, :, span].cumsum(-1)
        decay = log_decay.exp().unsqueeze(-1)
        # Upper entries can have large positive differences. Mask before exp.
        distance = log_decay.unsqueeze(-1) - log_decay.unsqueeze(-2)
        causal = distance.tril().exp().tril()
        kt = kc.transpose(-1, -2)
        lhs = (b * (kc @ kt) * causal).tril(-1)
        rhs = b * (vc - decay * (kc @ state))
        delta = torch.linalg.solve_triangular(lhs, rhs, upper=False, unitriangular=True)
        out.append(decay * (qc @ state) + ((qc @ kt) * causal) @ delta)
        if start + chunk_size < q.size(2):
            tail = causal[..., -1, :, None]
            state = state * decay[..., -1:, :] + kt @ (tail * delta)
    return torch.cat(out, dim=2)


def _route(logits: Tensor, top_k: int) -> tuple[Tensor, Tensor]:
    # Match Say-A's smaller-index tie break, including ties at the cutoff.
    probs = logits.float().softmax(-1)
    ids = probs.argsort(dim=-1, descending=True, stable=True)[:, :top_k].contiguous()
    weights = probs.gather(-1, ids)
    weights = weights / weights.sum(-1, keepdim=True)
    return ids, weights.to(logits.dtype).float()


# The same mapping is used when exporting factors without loading frozen weights.
_PROJECTIONS = {
    "qkv": "linear_attn.in_proj_qkv",
    "z": "linear_attn.in_proj_z",
    "linear_out": "linear_attn.out_proj",
    "q": "self_attn.q_proj",
    "k": "self_attn.k_proj",
    "v": "self_attn.v_proj",
    "attn_out": "self_attn.o_proj",
    "gate": "mlp.shared_expert.gate_proj",
    "up": "mlp.shared_expert.up_proj",
    "down": "mlp.shared_expert.down_proj",
}


def delta_weights(
    state: dict[str, Tensor], tuning: LoRA
) -> dict[str, tuple[Tensor, Tensor]]:
    """Read adapter A and scaled B without materializing any base matrices."""
    result = {}
    for key, value in state.items():
        if not key.startswith("backbone."):
            continue
        parts = key.split(".")
        if (
            len(parts) != 5
            or parts[1] != "layers"
            or not parts[2].isdigit()
            or parts[3] not in _PROJECTIONS
            or parts[4] not in ("a", "b")
        ):
            raise ValueError(f"지원하지 않는 Backbone LoRA 키 {key}")
        pair = key[:-1] + ("b" if parts[4] == "a" else "a")
        if pair not in state:
            raise ValueError(f"Backbone LoRA 계수가 없습니다 {pair}")
        if parts[4] == "b":
            continue
        a, b = value.detach().float(), state[pair].detach().float()
        if (
            a.ndim != 2
            or b.ndim != 2
            or a.size(0) != tuning.rank
            or b.size(1) != tuning.rank
        ):
            raise ValueError(f"Backbone LoRA 차원 불일치 {key}")
        name = f"model.language_model.layers.{parts[2]}.{_PROJECTIONS[parts[3]]}.weight"
        result[name] = (a.contiguous(), (b * (tuning.alpha / tuning.rank)).contiguous())
    return result


class BackboneLayer(nn.Module):
    def __init__(
        self,
        cfg: TextShape,
        index: int,
        weights: dict[str, Tensor],
        experts: nn.Module,
        tuning: LoRA,
    ):
        super().__init__()
        self.cfg = cfg
        self.prefix = f"model.language_model.layers.{index}."
        self.linear = cfg.layer_types[index] == "linear_attention"
        self.experts = experts
        self.projection_keys: dict[str, str] = {}
        attn = tuning if "backbone_attn" in tuning.groups else None
        mlp = tuning if "backbone_shared_mlp" in tuning.groups else None

        def get(key: str, *dims: int) -> Tensor:
            name = self.prefix + key
            t = weights[name].detach()
            if tuple(t.shape) != dims:
                raise ValueError(f"가중치 차원 불일치 {name}: {tuple(t.shape)}")
            return t

        def frozen(attr: str, key: str, *dims: int):
            self.register_buffer(attr, get(key, *dims), persistent=False)

        def projection(attr: str, out: int, inp: int, lora: LoRA | None):
            name = _PROJECTIONS[attr] + ".weight"
            base = get(name, out, inp)
            if self.prefix + name + ".sign_in" in weights:
                module = Plain8Projection(
                    base,
                    lora,
                    get(name + ".sign_in", inp),
                    get(name + ".sign_out", out),
                )
            else:
                module = Projection(base, lora)
            setattr(self, attr, module)
            self.projection_keys[attr] = self.prefix + name

        d = cfg.hidden_size
        frozen("pre", "input_layernorm.weight", d)
        frozen("post", "post_attention_layernorm.weight", d)
        if self.linear:
            p = "linear_attn."
            hv = cfg.linear_num_value_heads
            v = hv * cfg.linear_value_head_dim
            channels = 2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim + v
            projection("qkv", channels, d, attn)
            projection("z", v, d, attn)
            projection("linear_out", d, v, attn)
            frozen("conv", p + "conv1d.weight", channels, 1, cfg.linear_conv_kernel_dim)
            frozen("a_proj", p + "in_proj_a.weight", hv, d)
            frozen("b_proj", p + "in_proj_b.weight", hv, d)
            frozen("a_log", p + "A_log", hv)
            frozen("dt_bias", p + "dt_bias", hv)
            frozen("gate_norm", p + "norm.weight", cfg.linear_value_head_dim)
        else:
            p = "self_attn."
            q = cfg.head_dim * cfg.num_attention_heads
            kv = cfg.head_dim * cfg.num_key_value_heads
            projection("q", 2 * q, d, attn)
            projection("k", kv, d, attn)
            projection("v", kv, d, attn)
            projection("attn_out", d, q, attn)
            frozen("q_norm", p + "q_norm.weight", cfg.head_dim)
            frozen("k_norm", p + "k_norm.weight", cfg.head_dim)

        mid = cfg.shared_expert_intermediate_size
        projection("gate", mid, d, mlp)
        projection("up", mid, d, mlp)
        projection("down", d, mid, mlp)
        frozen("router", "mlp.gate.weight", cfg.num_experts, d)
        frozen("shared_gate", "mlp.shared_expert_gate.weight", 1, d)

    def _linear_attention(self, h: Tensor) -> Tensor:
        cfg = self.cfg
        hk, hv = cfg.linear_num_key_heads, cfg.linear_num_value_heads
        dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
        a = F.linear(h, self.a_proj).float()
        beta = F.linear(h, self.b_proj).float().sigmoid()
        g = -self.a_log.float().exp() * F.softplus(a + self.dt_bias.float())

        qkv = self.qkv(h).float().transpose(1, 2)
        x = F.conv1d(
            F.pad(qkv, (cfg.linear_conv_kernel_dim - 1, 0)),
            self.conv.float(),
            groups=qkv.size(1),
        )
        x = F.silu(x.transpose(1, 2)).to(h.dtype).float()
        q, k, v = x.split((hk * dk, hk * dk, hv * dv), dim=-1)

        def expand(y: Tensor) -> Tensor:
            return (
                y.unflatten(-1, (hk, dk)).transpose(1, 2).repeat_interleave(hv // hk, 1)
            )

        state_out = _gated_delta(
            expand(q),
            expand(k),
            v.unflatten(-1, (hv, dv)).transpose(1, 2),
            g.transpose(1, 2),
            beta.transpose(1, 2),
        ).transpose(1, 2)
        # The DeltaNet gated norm is scaled by weight, not 1 + weight.
        rms = (state_out.square().mean(-1, keepdim=True) + cfg.rms_norm_eps).rsqrt()
        activated = (state_out * rms * self.gate_norm.float()).flatten(-2)
        return self.linear_out((activated * F.silu(self.z(h).float())).to(h.dtype))

    def _full_attention(self, h: Tensor, angles: tuple[Tensor, Tensor]) -> Tensor:
        cfg = self.cfg
        d = cfg.head_dim
        # Backbone gates interleave by head, unlike the flat Audio Tower spans.
        q, gate = self.q(h).unflatten(-1, (cfg.num_attention_heads, 2 * d)).chunk(2, -1)
        k = self.k(h).unflatten(-1, (cfg.num_key_value_heads, d))
        v = self.v(h).unflatten(-1, (cfg.num_key_value_heads, d))
        q = rotate(
            norm(q.transpose(1, 2), self.q_norm, cfg.rms_norm_eps),
            angles,
            cfg.rotary_interleaved,
        )
        k = rotate(
            norm(k.transpose(1, 2), self.k_norm, cfg.rms_norm_eps),
            angles,
            cfg.rotary_interleaved,
        )
        ratio = cfg.num_attention_heads // cfg.num_key_value_heads
        attn = F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(ratio, 1),
            v.transpose(1, 2).repeat_interleave(ratio, 1),
            is_causal=True,
        ).transpose(1, 2)
        gated = (attn.float() * gate.float().sigmoid()).to(h.dtype)
        return self.attn_out(gated.flatten(-2))

    def _moe(self, h: Tensor) -> Tensor:
        x = h.flatten(0, 1)
        ids, weights = _route(F.linear(x, self.router), self.cfg.num_experts_per_tok)
        routed = self.experts(x, ids, weights)
        mid = (F.silu(self.gate(x).float()) * self.up(x).float()).to(h.dtype)
        gate = F.linear(x, self.shared_gate).float().sigmoid()
        shared = (self.down(mid).float() * gate).to(h.dtype)
        return (routed + shared.float()).to(h.dtype).reshape_as(h)

    def forward(self, x: Tensor, angles: tuple[Tensor, Tensor]) -> Tensor:
        h = norm(x, self.pre, self.cfg.rms_norm_eps)
        delta = (
            self._linear_attention(h)
            if self.linear
            else self._full_attention(h, angles)
        )
        x = x + delta
        return x + self._moe(norm(x, self.post, self.cfg.rms_norm_eps))


class BackboneSuffix(nn.Module):
    """Process unnormalized states at the split, then apply final norm and head."""

    def __init__(
        self,
        cfg: TextShape,
        first_layer: int,
        weights: dict[str, Tensor],
        experts: dict[int, nn.Module],
        tuning: LoRA,
        checkpointing: bool = True,
    ):
        super().__init__()
        self.cfg = cfg
        self.checkpointing = checkpointing
        if not 0 <= first_layer < cfg.num_hidden_layers:
            raise ValueError("Backbone 학습 시작 위치를 확인하세요.")
        self.layers = nn.ModuleDict(
            {
                str(i): BackboneLayer(cfg, i, weights, experts[i], tuning)
                for i in range(first_layer, cfg.num_hidden_layers)
            }
        )
        final = weights["model.language_model.norm.weight"].detach()
        head = weights["lm_head.weight"].detach()
        if (
            final.shape != (cfg.hidden_size,)
            or head.ndim != 2
            or head.size(1) != cfg.hidden_size
        ):
            raise ValueError("Backbone 출력 차원 불일치")
        self.register_buffer("final", final, persistent=False)
        self.register_buffer("head", head, persistent=False)

    @classmethod
    def from_run(cls, run: "Run", device: str, first_layer: int) -> "BackboneSuffix":
        from .fitq_weights import load_suffix

        model = json.loads((run.config.model_dir / "config.json").read_bytes())
        cfg = TextShape.from_config(model)
        weights, experts = load_suffix(run, device, first_layer)
        if weights["lm_head.weight"].size(0) != run.shape.vocab_size + 1:
            raise ValueError("음성 코드 및 EOS 출력 크기 불일치")
        return cls(
            cfg,
            first_layer,
            weights,
            experts,
            run.tuning(),
            run.config.sections.get("training", {}).get("gradient_checkpointing", True),
        )

    def set_adapters(self, enabled: bool) -> None:
        for module in self.modules():
            if isinstance(module, Projection) and hasattr(module, "a"):
                module.enabled = enabled

    def merged_weights(self) -> dict[str, Tensor]:
        result = {}
        for layer in self.layers.values():
            for attr, key in layer.projection_keys.items():
                module = getattr(layer, attr)
                if module.enabled:
                    result[key] = module.merged()
        return result

    def forward(self, prefix: Tensor) -> tuple[Tensor, Tensor]:
        if (
            prefix.ndim != 3
            or prefix.size(-1) != self.cfg.hidden_size
            or not prefix.size(1)
        ):
            raise ValueError("Backbone 입력은 [배치, 길이, 차원]이어야 합니다.")
        x = prefix
        pos = torch.arange(x.size(1), device=x.device, dtype=torch.float32)
        idx = torch.arange(0, self.cfg.rot_dim, 2, device=x.device, dtype=torch.float32)
        angles = torch.outer(pos, self.cfg.rope_theta ** (-idx / self.cfg.rot_dim))
        rope = (angles.cos().to(x.dtype).float(), angles.sin().to(x.dtype).float())
        for layer in self.layers.values():
            if self.training and self.checkpointing:
                x = checkpoint(layer, x, rope, use_reentrant=False)
            else:
                x = layer(x, rope)
        hidden = norm(x, self.final, self.cfg.rms_norm_eps)
        return hidden, F.linear(hidden, self.head).float()
