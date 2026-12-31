# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright 2026 Say-A Contributors
"""PyTorch adaptation of Say-A's Drama 3 Modded-DAC. See native/NOTICE."""

from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .wav import load_wav


@dataclass(frozen=True)
class CodecConfig:
    enc_strides: tuple[int, ...] = (2, 4, 8, 8)
    dec_strides: tuple[int, ...] = (8, 8, 4, 2)
    enc_channels: tuple[int, ...] = (64, 128, 256, 512, 1024)
    dec_channels: tuple[int, ...] = (1536, 768, 384, 192, 96)
    dilations: tuple[int, ...] = (1, 3, 9)
    latent_dim: int = 1024
    num_heads: int = 16
    head_dim: int = 64
    ffn_dim: int = 3072
    enc_layers: int = 4
    enc_window: int = 512
    quantizer_layers: int = 8
    quantizer_window: int = 128
    rvq_dim: int = 8
    sem_vocab: int = 4096
    res_vocab: int = 1024
    num_res_codebooks: int = 9

    @property
    def hop_length(self) -> int:
        # Two further stride-2 convolutions in quantizer.downsample.
        return math.prod(self.enc_strides) * 4

    def __post_init__(self) -> None:
        if (
            not self.enc_strides
            or len(self.enc_channels) != len(self.enc_strides) + 1
            or len(self.dec_channels) != len(self.dec_strides) + 1
            or self.enc_channels[-1] != self.latent_dim
            or math.prod(self.dec_strides) * 4 != self.hop_length
        ):
            raise ValueError("Inconsistent codec channels or strides")
        if (
            self.num_heads * self.head_dim != self.latent_dim
            or self.head_dim % 2
            or min(
                self.num_heads, self.head_dim, self.enc_window, self.quantizer_window
            )
            < 1
        ):
            raise ValueError("Invalid attention dimensions or window")


# Decoder history is local to one decode_codes call. Clone short tails so the
# previous chunk's full activation storage can be released immediately.
_History = dict[nn.Module, Tensor]


class CausalConv1d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
    ):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            dilation=dilation,
            groups=groups,
        )
        self.left = (kernel_size - 1) * dilation + 1 - stride
        self.stride = stride

    def forward(self, x: Tensor, history: _History | None = None) -> Tensor:
        right = -x.size(-1) % self.stride
        if history is not None and self.left:
            # Only unit-stride decoder convolutions use streaming history.
            x = (
                torch.cat((history[self], x), dim=-1)
                if self in history
                else F.pad(x, (self.left, 0))
            )
            history[self] = x[..., -self.left :].clone()
        elif self.left or right:
            x = F.pad(x, (self.left, right))
        return self.conv(x)


class CausalConvTranspose1d(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int, stride: int
    ):
        super().__init__()
        self.conv = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride)
        self.stride = stride

    def forward(self, x: Tensor, history: _History | None = None) -> Tensor:
        length = x.size(-1) * self.stride
        start = 0
        if history is not None:
            # Decoder kernels span exactly two strides. The previous input
            # supplies the second half of its kernel to the first output.
            if self in history:
                x = torch.cat((history[self], x), dim=-1)
                start = self.stride
            history[self] = x[..., -1:].clone()
        return self.conv(x)[..., start : start + length]


class Snake1d(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x: Tensor) -> Tensor:
        a = self.alpha.float()
        y = x.float()
        return (y + (a * y).sin().square() / (a + 1e-9)).to(x.dtype)


class ConvNeXt(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dwconv = CausalConv1d(dim, dim, 7, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        h = self.dwconv(x).transpose(1, 2)
        if h.is_cuda:
            h = self.norm(h)
        else:
            # The CPU backend accumulates both moments in double precision.
            v = h.double()
            mean = v.mean(-1, keepdim=True)
            var = (v.square().mean(-1, keepdim=True) - mean.square()).clamp_min(0)
            h = (h.float() - mean.float()) * (var + self.norm.eps).rsqrt().float()
            h = (h * self.norm.weight + self.norm.bias).to(x.dtype)
        h = self.pwconv2(F.gelu(self.pwconv1(h)))
        return (x + (h * self.gamma).transpose(1, 2)).to(x.dtype)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        v = x.float() if x.is_cuda else x.double()
        inv = (v.square().mean(dim=-1, keepdim=True) + 1e-5).rsqrt().float()
        return (x.float() * inv * self.weight).to(x.dtype)


def _rope_table(
    length: int, head_dim: int, device: torch.device
) -> tuple[Tensor, Tensor]:
    exponent = (
        torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim
    )
    inv = (10000.0**exponent).reciprocal()
    angles = torch.arange(length, device=device, dtype=torch.float32)[:, None] * inv
    # Say-A rounds the tables even for its FP32 path.
    return angles.cos().bfloat16().float(), angles.sin().bfloat16().float()


def _rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    even, odd = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    pairs = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
    return pairs.flatten(-2).to(x.dtype)


def _window_attention(q: Tensor, k: Tensor, v: Tensor, window: int) -> Tensor:
    # Limit each SDPA call to a block of queries and its visible keys. Avoid
    # a quadratic attention mask for long reference recordings.
    length = q.size(-2)
    if length <= window:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    parts = []
    for start in range(0, length, window):
        stop = min(start + window, length)
        left = max(0, start - window + 1)
        pos = torch.arange(left, stop, device=q.device)
        distance = pos[start - left :, None] - pos
        mask = (distance >= 0) & (distance < window)
        parts.append(
            F.scaled_dot_product_attention(
                q[..., start:stop, :],
                k[..., left:stop, :],
                v[..., left:stop, :],
                attn_mask=mask,
            )
        )
    return torch.cat(parts, dim=-2)


class _Attention(nn.Module):
    def __init__(self, cfg: CodecConfig, window: int):
        super().__init__()
        d = cfg.latent_dim
        self.wqkv = nn.Linear(d, 3 * d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.heads = cfg.num_heads
        self.window = window

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        q, k, v = (
            self.wqkv(x).unflatten(-1, (3, self.heads, -1)).transpose(1, 3).unbind(2)
        )
        y = _window_attention(
            _rotate(q, cos, sin), _rotate(k, cos, sin), v, self.window
        )
        return self.wo(y.transpose(1, 2).flatten(2))


class _FeedForward(nn.Module):
    def __init__(self, cfg: CodecConfig):
        super().__init__()
        d, f = cfg.latent_dim, cfg.ffn_dim
        self.w1 = nn.Linear(d, f, bias=False)
        self.w2 = nn.Linear(f, d, bias=False)
        self.w3 = nn.Linear(d, f, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class _LayerScale(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        return self.gamma * x


class _TransformerLayer(nn.Module):
    def __init__(self, cfg: CodecConfig, window: int):
        super().__init__()
        self.attention_norm = _RMSNorm(cfg.latent_dim)
        self.attention = _Attention(cfg, window)
        self.attention_layer_scale = _LayerScale(cfg.latent_dim)
        self.ffn_norm = _RMSNorm(cfg.latent_dim)
        self.feed_forward = _FeedForward(cfg)
        self.ffn_layer_scale = _LayerScale(cfg.latent_dim)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        attn = self.attention(self.attention_norm(x), cos, sin)
        x = x + self.attention_layer_scale(attn)
        return x + self.ffn_layer_scale(self.feed_forward(self.ffn_norm(x)))


class CausalTransformer(nn.Module):
    def __init__(self, cfg: CodecConfig, layers: int, window: int):
        super().__init__()
        self.layers = nn.ModuleList(
            _TransformerLayer(cfg, window) for _ in range(layers)
        )
        self.norm = _RMSNorm(cfg.latent_dim)
        self.head_dim = cfg.head_dim

    def forward(self, x: Tensor) -> Tensor:
        h = x.transpose(1, 2)
        cos, sin = _rope_table(h.size(1), self.head_dim, x.device)
        for layer in self.layers:
            h = layer(h, cos, sin)
        return self.norm(h).transpose(1, 2)


class _Block(nn.Module):
    def __init__(self, *layers: nn.Module):
        super().__init__()
        self.block = nn.Sequential(*layers)

    def forward(self, x: Tensor, history: _History | None = None) -> Tensor:
        if history is None:
            return self.block(x)
        return _stream(self.block, x, history)


def _stream(layers: nn.Sequential, x: Tensor, history: _History) -> Tensor:
    for layer in layers:
        x = layer(x) if isinstance(layer, Snake1d) else layer(x, history)
    return x


class _Residual(_Block):
    def __init__(self, channels: int, dilation: int):
        super().__init__(
            Snake1d(channels),
            CausalConv1d(channels, channels, 7, dilation=dilation),
            Snake1d(channels),
            CausalConv1d(channels, channels, 1),
        )

    def forward(self, x: Tensor, history: _History | None = None) -> Tensor:
        return x + super().forward(x, history)


class _Encoder(_Block):
    def __init__(self, cfg: CodecConfig):
        channels = cfg.enc_channels
        layers = [CausalConv1d(1, channels[0], 7)]
        for i, stride in enumerate(cfg.enc_strides):
            c = channels[i]
            block = _Block(
                *(_Residual(c, d) for d in cfg.dilations),
                Snake1d(c),
                CausalConv1d(c, channels[i + 1], 2 * stride, stride),
            )
            if i == len(cfg.enc_strides) - 1:
                block.block.append(
                    CausalTransformer(cfg, cfg.enc_layers, cfg.enc_window)
                )
            layers.append(block)
        super().__init__(
            *layers,
            Snake1d(cfg.latent_dim),
            CausalConv1d(cfg.latent_dim, cfg.latent_dim, 3),
        )


class _Decoder(nn.Module):
    def __init__(self, cfg: CodecConfig):
        super().__init__()
        channels = cfg.dec_channels
        layers = [CausalConv1d(cfg.latent_dim, channels[0], 7)]
        for i, stride in enumerate(cfg.dec_strides):
            c = channels[i + 1]
            layers.append(
                _Block(
                    Snake1d(channels[i]),
                    CausalConvTranspose1d(channels[i], c, 2 * stride, stride),
                    *(_Residual(c, d) for d in cfg.dilations),
                )
            )
        self.model = nn.Sequential(
            *layers, Snake1d(channels[-1]), CausalConv1d(channels[-1], 1, 7)
        )

    def forward(self, x: Tensor) -> Tensor:
        history = {}
        # Each quantized frame has already been expanded by two 2x stages.
        parts = [
            _stream(self.model, chunk, history) for chunk in x.split(16 * 4, dim=-1)
        ]
        return torch.cat(parts, dim=-1).flatten().float().tanh()


class _Codebook(nn.Module):
    def __init__(self, cfg: CodecConfig, vocab: int):
        super().__init__()
        self.in_proj = nn.Conv1d(cfg.latent_dim, cfg.rvq_dim, 1)
        self.out_proj = nn.Conv1d(cfg.rvq_dim, cfg.latent_dim, 1)
        self.codebook = nn.Embedding(vocab, cfg.rvq_dim)

    def search(self, residual: Tensor) -> Tensor:
        z = self.in_proj(residual).transpose(1, 2).float()
        rows = F.normalize(self.codebook.weight.float(), dim=-1, eps=1e-12)
        scores = F.normalize(z, dim=-1, eps=1e-12) @ rows.T
        return scores.argmax(dim=-1)

    def lookup(self, ids: Tensor) -> Tensor:
        # Only the similarity search uses normalized embeddings.
        raw = self.codebook(ids.clamp(0, self.codebook.num_embeddings - 1))
        return self.out_proj(raw.transpose(1, 2))


class _Codebooks(nn.Module):
    def __init__(self, cfg: CodecConfig, vocab: int, count: int):
        super().__init__()
        self.quantizers = nn.ModuleList(_Codebook(cfg, vocab) for _ in range(count))


class ResidualVectorQuantizer(nn.Module):
    def __init__(self, cfg: CodecConfig):
        super().__init__()
        d = cfg.latent_dim
        self.downsample = nn.Sequential(
            *(nn.Sequential(CausalConv1d(d, d, 2, 2), ConvNeXt(d)) for _ in range(2))
        )
        self.pre_module = CausalTransformer(
            cfg, cfg.quantizer_layers, cfg.quantizer_window
        )
        self.semantic_quantizer = _Codebooks(cfg, cfg.sem_vocab, 1)
        self.quantizer = _Codebooks(cfg, cfg.res_vocab, cfg.num_res_codebooks)
        self.post_module = CausalTransformer(
            cfg, cfg.quantizer_layers, cfg.quantizer_window
        )
        self.upsample = nn.Sequential(
            *(
                nn.Sequential(CausalConvTranspose1d(d, d, 2, 2), ConvNeXt(d))
                for _ in range(2)
            )
        )

    @property
    def books(self) -> tuple[_Codebook, ...]:
        return (*self.semantic_quantizer.quantizers, *self.quantizer.quantizers)

    def quantize(self, residual: Tensor) -> Tensor:
        ids = []
        for book in self.books:
            code = book.search(residual)
            ids.append(code)
            residual = residual - book.lookup(code)
        return torch.stack(ids, dim=-1)

    def dequantize(self, codes: Tensor) -> Tensor:
        semantic, *residuals = self.books
        result = semantic.lookup(codes[..., 0]).float()
        for i, book in enumerate(residuals, 1):
            result = result + book.lookup(codes[..., i]).float()
        return result.to(semantic.codebook.weight.dtype)

    def encode(self, x: Tensor) -> Tensor:
        return self.quantize(self.pre_module(self.downsample(x)))

    def decode(self, codes: Tensor) -> Tensor:
        return self.upsample(self.post_module(self.dequantize(codes)))


class Drama3Codec(nn.Module):
    """Single-recording codec. Internal activations have shape [batch, channels, time]."""

    def __init__(self, cfg: CodecConfig = CodecConfig()):
        super().__init__()
        self.cfg = cfg
        self.encoder = _Encoder(cfg)
        self.quantizer = ResidualVectorQuantizer(cfg)
        self.decoder = _Decoder(cfg)

    @classmethod
    def expected_tensor_specs(
        cls, cfg: CodecConfig = CodecConfig()
    ) -> dict[str, tuple[int, ...]]:
        # Module paths mirror the file, so the loader and the network share one schema.
        with torch.device("meta"):
            model = cls(cfg)
        return {key: tuple(t.shape) for key, t in model.state_dict().items()}

    @classmethod
    def from_model_dir(
        cls,
        model_dir: Path,
        *,
        device: str = "cuda",
        dtype: torch.dtype = torch.float32,
        cfg: CodecConfig = CodecConfig(),
    ) -> Drama3Codec:
        from safetensors import safe_open

        supported = (torch.float32, torch.bfloat16)
        if dtype not in supported:
            raise ValueError(f"Unsupported codec dtype {dtype}")
        with torch.device("meta"):
            model = cls(cfg)
        expected = model.state_dict()
        path = model_dir / "drama3_codec.safetensors"
        with safe_open(str(path), framework="pt", device="cpu") as src:
            keys = set(src.keys())
            missing = expected.keys() - keys
            extra = keys - expected.keys()
            if missing or extra:
                raise ValueError(
                    f"Codec tensors missing={sorted(missing)}, unexpected={sorted(extra)}"
                )
            for name, target in expected.items():
                shape = tuple(src.get_slice(name).get_shape())
                if shape != target.shape:
                    raise ValueError(
                        f"{name} shape {shape}, expected {tuple(target.shape)}"
                    )
            for name in expected:
                t = src.get_tensor(name)
                if t.dtype not in supported:
                    raise ValueError(f"{name} unsupported dtype {t.dtype}")
                expected[name] = t.to(device=device, dtype=dtype)
        model.load_state_dict(expected, strict=True, assign=True)
        return model.eval().requires_grad_(False)

    def _precision(self):
        if next(self.parameters()).is_cuda:
            # cuDNN permits TF32 convolutions by default, unlike Say-A FP32.
            return torch.backends.cudnn.flags(enabled=True, allow_tf32=False)
        return nullcontext()

    @torch.inference_mode()
    def encode_pcm(self, pcm: Tensor) -> Tensor:
        if pcm.ndim != 1 or pcm.dtype != torch.float32:
            raise ValueError("Expected 1D float32 PCM")
        weight = next(self.parameters())
        if not pcm.numel():
            return torch.empty(
                0,
                1 + self.cfg.num_res_codebooks,
                device=weight.device,
                dtype=torch.long,
            )
        x = F.pad(pcm.to(weight), (0, -pcm.numel() % self.cfg.hop_length))
        with self._precision():
            return self.quantizer.encode(self.encoder(x[None, None]))[0]

    def encode_wav(self, path: Path) -> Tensor:
        return self.encode_pcm(load_wav(path))

    @torch.inference_mode()
    def decode_codes(self, codes: Tensor) -> Tensor:
        """Decode either layout, preferring frames first for square matrices."""
        count = self.cfg.num_res_codebooks + 1
        if codes.ndim != 2 or count not in codes.shape or codes.dtype != torch.long:
            raise ValueError(f"Expected a 2D int64 tensor with {count} codebooks")
        if codes.size(1) != count:
            codes = codes.T
        device = next(self.parameters()).device
        if not codes.numel():
            return torch.empty(0, device=device, dtype=torch.float32)
        with self._precision():
            return self.decoder(self.quantizer.decode(codes.to(device)[None]))
