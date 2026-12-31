# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Load the frozen suffix of the slim Drama 3 FITQ 2.0 checkpoint.

The only compiled part is a small host wrapper around the pinned Say-A tile
decoder. It runs during loading, never in the training loop. See native/NOTICE.
"""

import ctypes
import math
import subprocess
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import torch
from safetensors import safe_open
from torch import Tensor, nn
from torch.nn import functional as F

from .tower import LoRA, Projection

if TYPE_CHECKING:
    from .runtime import Run


_PREFIX = "model.language_model."
_CODES = (
    "fq0p5",
    "fq0p75",
    "fq1",
    "fq1p25",
    "fq1p5",
    "fq1p75",
    "fq2",
    "fq2p5",
    "fq3",
    "fq3p5",
    "fq4",
    "fq4p5",
    "fq5",
    "fq5p5",
    "fq6",
)

# Decode one batch of expert matrices from input-major tiles. Validate the
# physical stream length *before* calling the templated decoder.
_DECODER = r"""
#include <cstdint>
#include <cstring>
#include "fitq2_decode.cuh"

template<int Code>
void unpack(const uint32_t* src, uint8_t* dst, int count, int n, int k) {
    constexpr int words = fitq2::CodeTraits<Code>::W;
    const int nt = n / 16, kt = k / 16;
    #pragma omp parallel for num_threads(4) schedule(static)
    for (int i = 0; i < count * kt * nt; ++i) {
        const int e = i / (kt * nt);
        const int col = (i / nt) % kt;
        const int row = i % nt;
        uint8_t* base = dst + ((e * n + 16 * row) * k + col * 16);
        for (int r = 0; r < 16; ++r) {
            uint32_t v[4];
            fitq2::decode_tile_row<Code>(src + i * words, r, v[0], v[1], v[2], v[3]);
            std::memcpy(base + r * k, v, sizeof(v));
        }
    }
}

extern "C" float decode(const uint32_t* src, uint8_t* dst, int code,
                        int bytes, int count, int n, int k) {
    const int words = fitq2::code_words(code);
    if (!words || bytes != (count * (n / 16) * (k / 16)) * words * 4) return -1;
    FITQ2_DISPATCH_CODE(code, unpack, src, dst, count, n, k)
    return fitq2::code_centre(code);
}
"""


def _compile_decoder(bridge: Path):
    for binary in (bridge, Path("build/drama_bridge")):
        headers = binary.resolve().parent.parent / "native/fitq2/kernels"
        if (headers / "fitq2_decode.cuh").is_file():
            break
    else:
        raise FileNotFoundError("Build the pinned Say-A bridge before loading FITQ.")
    with TemporaryDirectory() as tmp:
        lib = Path(tmp) / "decode.so"
        subprocess.run(
            [
                "g++",
                "-std=c++20",
                "-O3",
                "-fopenmp",
                "-shared",
                "-fPIC",
                "-I",
                str(headers),
                "-x",
                "c++",
                "-",
                "-o",
                str(lib),
            ],
            input=_DECODER,
            text=True,
            check=True,
        )
        decode = ctypes.CDLL(str(lib)).decode
        decode.argtypes = [ctypes.c_void_p, ctypes.c_void_p] + [ctypes.c_int] * 5
        decode.restype = ctypes.c_float
        return decode


def _decode_tiles(decode, streams: Tensor, code: str, n: int, k: int):
    if streams.device.type != "cpu" or streams.ndim != 2 or not streams.is_contiguous():
        raise ValueError("Expected a contiguous host stream per expert")
    count = len(streams)
    if not (
        0 < count <= 16 and 0 < n <= 2048 and 0 < k <= 2048 and not (n % 16 or k % 16)
    ):
        raise ValueError("Invalid FITQ tile dimensions")
    if streams.data_ptr() % 4 or streams.nbytes > 2**31 - 1:
        raise ValueError("Invalid FITQ stream alignment or length")
    out = torch.empty((count, n, k), dtype=torch.uint8)
    centre = decode(
        streams.data_ptr(),
        out.data_ptr(),
        _CODES.index(code),
        streams.nbytes,
        count,
        n,
        k,
    )
    if centre < 0:
        raise ValueError("Inconsistent FITQ stream length")
    return out, centre


def _signs(bits: Tensor, width: int) -> Tensor:
    raw = bits.contiguous().view(torch.uint8).flatten()
    if raw.numel() != (width + 7) // 8:
        raise ValueError("Unexpected FITQ sign vector length")
    shifts = torch.arange(8, device=bits.device, dtype=torch.uint8)
    flags = ((raw[:, None] >> shifts) & 1).flatten()[:width]
    return 1 - 2 * flags.to(torch.int8)


def _hadamard(device: torch.device | str) -> Tensor:
    h = torch.ones((1, 1), device=device, dtype=torch.float32)
    for _ in range(7):
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    return h


def _rotate(x: Tensor, h: Tensor) -> Tensor:
    if x.shape[-1] % 128:
        raise ValueError("FITQ rotation requires blocks of 128")
    return ((x.reshape(-1, 128) @ h) * (128**-0.5)).view_as(x)


def _plain8(
    q: Tensor,
    s: Tensor,
    sign_in: Tensor,
    sign_out: Tensor,
    h: Tensor,
) -> Tensor:
    # W = D_out H diag(s) (Q - 128) H D_in, with normalized block rotations.
    if q.dtype != torch.uint8 or s.dtype != torch.float32:
        raise ValueError("Malformed plain8 weight or scale")
    w = _rotate(q.float() - 128, h) * sign_in
    w = _rotate((w * s.reshape(-1, 1)).T, h).T
    return (w * sign_out[:, None]).to(torch.bfloat16).contiguous()


class _Reader:
    def __init__(self, run: "Run", stack: ExitStack):
        self.records = run.manifest["tensors"]
        self.stack = stack
        self.shards = run.shards
        self.files = {}
        self.signs = {}

    def part(self, rec: dict, key: str) -> Tensor:
        idx = rec["shard"]
        if not 0 <= idx < len(self.shards):
            raise ValueError("Invalid FITQ shard index")
        if idx not in self.files:
            self.files[idx] = self.stack.enter_context(
                safe_open(str(self.shards[idx]), framework="pt", device="cpu")
            )
        return self.files[idx].get_tensor(rec["parts"][key])

    def input_signs(self, rec: dict) -> Tensor:
        key = rec["sign_in"]
        if key not in self.signs:
            sign = self.records[key]
            if sign["kind"] != "signs" or sign["block"] != 128:
                raise ValueError(f"Invalid input signs for {key}")
            self.signs[key] = _signs(self.part(sign, "bits"), sign["n"])
        if self.signs[key].numel() != rec["shape"][1]:
            raise ValueError(f"Invalid input sign length for {key}")
        return self.signs[key]


@torch.no_grad()
def load_dense(
    run: "Run", device: str, first_layer: int, *, rotated: bool = False
) -> dict[str, Tensor]:
    """Load only non-routed projections, small vectors and the semantic head."""
    if not 32 <= first_layer < 40:
        raise ValueError("Only the final one to eight Drama 3 layers are supported")
    weights = {}
    h = _hadamard(device)
    with ExitStack() as stack:
        reader = _Reader(run, stack)
        head = reader.records["audio_head.weight"]
        start = run.shape.semantic_start_token_id
        if head["row_ids_spec"] != {
            "eos_id": run.shape.eos_token_id,
            "sem_start": start,
            "sem_end": start + run.shape.vocab_size - 1,
        } or head["shape"] != [run.shape.vocab_size + 1, run.shape.dim]:
            raise ValueError("Unexpected slim audio head order")
        prefixes = tuple(f"{_PREFIX}layers.{i}." for i in range(first_layer, 40))
        for key, rec in reader.records.items():
            if key not in (_PREFIX + "norm.weight", "audio_head.weight") and (
                not key.startswith(prefixes) or ".mlp.experts." in key
            ):
                continue
            shape = rec["shape"]
            if rec["kind"] == "exact":
                fp32 = key.endswith((".A_log", ".dt_bias"))
                t = reader.part(rec, "data").reshape(shape)
                val = t.to(
                    device=device, dtype=torch.float32 if fp32 else torch.bfloat16
                )
            elif rec["kind"] == "plain8" and rec["rot_in"] == rec["rot_out"] == 128:
                q = reader.part(rec, "u8").reshape(shape).to(device)
                s = reader.part(rec, "s_row").reshape(shape[0]).to(device)
                si = reader.input_signs(rec).to(device)
                so = _signs(reader.part(rec, "out_signs"), shape[0]).to(device)
                if rotated:
                    if q.dtype != torch.uint8 or s.dtype != torch.float32:
                        raise ValueError(f"Invalid plain8 matrix {key}")
                    val = ((q.float() - 128) * s[:, None]).bfloat16()
                    weights[key + ".sign_in"] = si
                    weights[key + ".sign_out"] = so
                else:
                    val = _plain8(q, s, si, so, h)
            else:
                raise ValueError(f"Unsupported FITQ suffix matrix {key}")
            weights["lm_head.weight" if key == "audio_head.weight" else key] = val
    return weights


def _route_slots(ids: Tensor, count: int) -> tuple[Tensor, int]:
    """Map each token/expert pair to one unique slot in a padded expert batch."""
    flat = ids.flatten()
    order = flat.argsort(stable=True)
    counts = torch.zeros(count, device=ids.device, dtype=torch.long)
    counts.scatter_add_(0, flat, torch.ones_like(flat))
    width = int(counts.max())
    starts = counts.cumsum(0) - counts
    rank = torch.empty_like(order)
    rank.scatter_(0, order, torch.arange(len(order), device=ids.device))
    return flat * width + (rank - starts[flat]), width


def _a8_ste(x: Tensor) -> Tensor:
    """Match the native per-128 activation quantizer with identity derivative."""
    blocks = x.reshape(-1, 128)
    with torch.no_grad():
        amplitude = blocks.abs().amax(-1, keepdim=True).clamp_min_(1e-8)
        rounded = (blocks * (127 / amplitude)).round().clamp_(-127, 127)
        adjustment = rounded * (amplitude / 127) - blocks
    return (blocks + adjustment).view_as(x)


class Plain8Projection(Projection):
    """Use native prefill coordinates for the base, original coordinates for LoRA."""

    def __init__(
        self, base: Tensor, tuning: LoRA | None, sign_in: Tensor, sign_out: Tensor
    ):
        super().__init__(base, tuning)
        if sign_in.shape != (base.size(1),) or sign_out.shape != (base.size(0),):
            raise ValueError("Invalid plain8 rotation dimensions")
        self.register_buffer("sign_in", sign_in, persistent=False)
        self.register_buffer("sign_out", sign_out, persistent=False)
        self.register_buffer("h", _hadamard(base.device), persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        rotated = _rotate(x.float() * self.sign_in, self.h)
        inputs = _a8_ste(rotated).to(self.base.dtype)
        y = F.linear(inputs, self.base)
        out = (_rotate(y.float(), self.h) * self.sign_out).to(y.dtype)
        if not self.enabled:
            return out
        delta = F.linear(F.linear(self.dropout(x.float()), self.a), self.b)
        return (out.float() + delta * self.scale).to(out.dtype)

    def merged(self) -> Tensor:
        # Dense export cannot fold the input-dependent A8 rounding into W.
        # Native inference applies the low-rank correction separately.
        w = _rotate(self.base.float(), self.h) * self.sign_in
        w = _rotate(w.T, self.h).T * self.sign_out[:, None]
        if self.enabled:
            w = w + self.scale * (self.b @ self.a)
        return w.to(self.base.dtype).contiguous()


class _PackedProjection(nn.Module):
    """BF16 tile values in FITQ's rotated basis with per-expert FP32 scales."""

    def __init__(
        self, codes: Tensor, scales: Tensor, sign_in: Tensor, sign_out: Tensor
    ):
        super().__init__()
        for name, t in (
            ("codes", codes),
            ("scales", scales),
            ("sign_in", sign_in),
            ("sign_out", sign_out),
        ):
            self.register_buffer(name, t.detach(), persistent=False)

    def forward(self, x, expert, slots, width, h):
        count, n, k = self.codes.shape
        rotated = _rotate(x.float() * self.sign_in[expert], h)
        a = _a8_ste(rotated).to(self.codes.dtype)
        # Pad activations, never copy or repeat full matrices per routed token.
        padded = a.new_zeros((count * width, k))
        padded.index_copy_(0, slots, a)
        products = torch.bmm(padded.view(count, width, k), self.codes.transpose(1, 2))
        y = products.reshape(-1, n).index_select(0, slots).float()
        return (_rotate(y * self.scales[expert], h) * self.sign_out[expert]).to(a.dtype)


class RoutedExperts(nn.Module):
    """Frozen experts. Gradients flow into the hidden state and router probabilities."""

    def __init__(self, gate_up: _PackedProjection, down: _PackedProjection):
        super().__init__()
        self.gate_up = gate_up
        self.down = down
        self.register_buffer("h", _hadamard(gate_up.codes.device), persistent=False)

    def forward(self, x: Tensor, ids: Tensor, weights: Tensor) -> Tensor:
        if (
            ids.shape != weights.shape
            or ids.ndim != 2
            or x.ndim != 2
            or len(x) != len(ids)
        ):
            raise ValueError("Invalid routed expert batch")
        if not len(x):
            return x.float()
        slots, width = _route_slots(ids, len(self.gate_up.codes))
        args = (ids.flatten(), slots, width, self.h)
        tokens = x.repeat_interleave(ids.shape[1], dim=0)
        gate, up = self.gate_up(tokens, *args).float().chunk(2, -1)
        out = self.down(F.silu(gate) * up, *args)
        return (out.reshape(*ids.shape, -1).float() * weights[..., None]).sum(1)


def _pool(reader: _Reader, device: str, decode, index: int, projection: str):
    prefix = f"{_PREFIX}layers.{index}.mlp.experts."
    records = [reader.records[f"{prefix}{e}.{projection}"] for e in range(256)]
    code = records[0]["code"]
    n, k = (1024, 2048) if projection == "gate_up" else (2048, 512)
    for r in records:
        if not (
            r["kind"] == "packed"
            and r["code"] == code
            and r["shape"] == [n, k]
            and r["tile_order"] == "input_major"
            and r["rot_in"] == r["rot_out"] == 128
            and math.isfinite(r["unit"])
            and r["unit"] > 0
        ):
            raise ValueError(f"Inconsistent expert matrix in {prefix}{projection}")
    codes = torch.empty((len(records), n, k), dtype=torch.bfloat16, device=device)
    # Decode at most 8 experts per chunk. Never allocate a second full layer.
    for j in range(0, len(records), 8):
        chunks = [
            reader.part(r, "streams").contiguous().view(torch.uint8).flatten()
            for r in records[j : j + 8]
        ]
        q, centre = _decode_tiles(decode, torch.stack(chunks), code, n, k)
        codes[j : j + len(q)].copy_(q.to(device).float().sub_(centre))
    scales = torch.stack(
        [reader.part(r, "s_row").reshape(n).float() * r["unit"] for r in records]
    ).to(device)
    si = torch.stack([reader.input_signs(r) for r in records]).to(device)
    so = torch.stack([_signs(reader.part(r, "out_signs"), n) for r in records]).to(
        device
    )
    return _PackedProjection(codes, scales, si, so)


@torch.no_grad()
def load_suffix(
    run: "Run", device: str, first_layer: int
) -> tuple[dict[str, Tensor], dict[int, nn.Module]]:
    """Load eight layers with 12 GiB of frozen expert values on a Colab L4."""
    if torch.device(device).type != "cuda":
        raise ValueError(
            "Training the FITQ suffix requires CUDA. Use load_dense for export."
        )
    weights = load_dense(run, device, first_layer, rotated=True)
    decode = _compile_decoder(run.bridge)
    layers: dict[int, nn.Module] = {}
    with ExitStack() as stack:
        reader = _Reader(run, stack)
        for i in range(first_layer, 40):
            layers[i] = RoutedExperts(
                _pool(reader, device, decode, i, "gate_up"),
                _pool(reader, device, decode, i, "down"),
            )
    return weights, layers
