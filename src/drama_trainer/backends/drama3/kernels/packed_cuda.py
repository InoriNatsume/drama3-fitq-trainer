"""Colab CUDA kernels for frozen FITQ expert products and block rotations."""

import ctypes
import hashlib
import os
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import torch


def _library(arch, headers=None):
    if arch < (8, 0):
        raise RuntimeError("BF16 Tensor Core 지원 GPU가 필요합니다.")
    source = Path(__file__).resolve().with_name("fitq_matmul.cu")
    sm = f"sm_{arch[0]}{arch[1]}"
    source_bytes = source.read_bytes()
    digest = hashlib.sha256(source_bytes)
    if headers is None:
        flags = ["-DFITQ_TRANSFORMS_ONLY"]
        kind = "transform"
    else:
        headers = headers.resolve()
        digest.update((headers / "fitq2_decode.cuh").read_bytes())
        flags = ["-I", str(headers)]
        kind = "product"
    cache = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache") / "drama-fitq"
    cache.mkdir(parents=True, exist_ok=True)
    lib = cache / f"{kind}-{sm}-{digest.hexdigest()}.so"
    if not lib.is_file():
        # Publish atomically, including when two processes build the same key.
        with TemporaryDirectory(dir=cache) as tmp:
            output = Path(tmp) / lib.name
            if headers is not None and headers != source.parent:
                # A quoted include searches the .cu directory before -I.
                source = Path(tmp) / source.name
                source.write_bytes(source_bytes)
            subprocess.run(
                [
                    "nvcc",
                    "-std=c++20",
                    "-O3",
                    "--shared",
                    "-Xcompiler=-fPIC",
                    f"-arch={sm}",
                    *flags,
                    str(source),
                    "-o",
                    str(output),
                ],
                check=True,
            )
            output.replace(lib)
    return _load_library(lib)


@lru_cache(maxsize=8)
def _load_library(lib):
    return ctypes.CDLL(str(lib))


def compile_product(headers: Path | None = None, arch: tuple[int, int] | None = None):
    if headers is None:
        headers = Path(__file__).resolve().parent
    if arch is None:
        arch = torch.cuda.get_device_capability()
    api = _library(arch, headers)
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    api.tile_bytes.argtypes = [integer]
    api.tile_bytes.restype = integer
    api.build_tiles.argtypes = [ptr] * 3 + [integer] * 2 + [ptr]
    api.build_tiles.restype = integer
    api.product.argtypes = [ptr] * 4 + [integer] * 8 + [ptr]
    api.product.restype = integer
    return api


@lru_cache(maxsize=4)
def _transform_api(device):
    # Also usable before building the native bridge, e.g. for plain8 export.
    api = _library(torch.cuda.get_device_capability(device))
    ptr = ctypes.c_void_p
    api.transform.argtypes = [ptr] * 7 + [ctypes.c_int] * 7 + [ptr]
    api.transform.restype = ctypes.c_int
    return api


# Keep in sync with enum Op in fitq_matmul.cu. Adjoint op = forward op + 3
# except for the symmetric, normalized rotation itself.
ROTATE, INPUT, OUTPUT, SWIGLU, INPUT_GRAD, OUTPUT_GRAD, SWIGLU_GRAD = range(7)


def _transform(op, x, signs, scales, expert, order, top_k, saved, dtype):
    width = x.size(-1) // (2 if op == SWIGLU else 1)
    if width <= 0 or width % 128 or top_k < 1:
        raise ValueError("Invalid FITQ block width or fanout")
    rows = x.numel() // x.size(-1) * (top_k if op == INPUT else 1)
    num_experts = len(signs) if signs is not None and expert is not None else 1
    out_width = width * (2 if op == SWIGLU_GRAD else 1)
    default = torch.float32 if op == ROTATE else torch.bfloat16
    valid_input = x.dtype == default or (op == INPUT and x.dtype == torch.float32)
    valid_output = dtype == default or (op == INPUT_GRAD and dtype == torch.float32)
    if (
        x.numel() > 2**31 - 1
        or rows * out_width > 2**31 - 1
        or not 0 < num_experts * width <= 2**31 - 1
        or (op == SWIGLU and x.size(-1) != 2 * width)
        or (op not in (INPUT, INPUT_GRAD) and top_k != 1)
        or (top_k > 1 and order is None)
        or (op != ROTATE and signs is None)
        or (op == SWIGLU_GRAD and saved is None)
        or not valid_input
        or not valid_output
    ):
        raise ValueError("Invalid FITQ transform")
    x = x.contiguous()
    y = x.new_empty((rows, out_width), dtype=dtype)
    if not rows:
        return y
    args = [x.data_ptr()]
    for t, dt, size in (
        (signs, torch.int8, num_experts * width),
        (scales, torch.float32, num_experts * width),
        (expert, torch.int32, rows),
        (order, torch.int32, rows),
        (saved, torch.bfloat16, rows * out_width),
    ):
        if t is not None and (
            t.device != x.device
            or t.dtype != dt
            or t.numel() != size
            or not t.is_contiguous()
        ):
            raise ValueError("Invalid FITQ transform buffer")
        args.append(None if t is None else t.data_ptr())
    with torch.cuda.device(x.device):
        status = _transform_api(x.device).transform(
            *args,
            y.data_ptr(),
            rows,
            width,
            top_k,
            num_experts,
            op,
            int(x.dtype == torch.float32),
            int(dtype == torch.float32),
            torch.cuda.current_stream(x.device).cuda_stream,
        )
    if status:
        raise RuntimeError(f"FITQ CUDA transform failed ({status})")
    return y


class BlockTransform(torch.autograd.Function):
    """Frozen block transforms. Only SwiGLU needs to save an activation."""

    @staticmethod
    def forward(ctx, op, x, signs, scales, expert, order, top_k):
        if not x.is_cuda or op not in (ROTATE, INPUT, OUTPUT, SWIGLU):
            raise ValueError("Invalid CUDA transform")
        ctx.op, ctx.shape, ctx.dtype, ctx.top_k = op, x.shape, x.dtype, top_k
        saved = x.contiguous() if op == SWIGLU else None
        ctx.save_for_backward(signs, scales, expert, order, saved)
        out = _transform(
            op,
            x if saved is None else saved,
            signs,
            scales,
            expert,
            order,
            top_k,
            None,
            torch.float32 if op == ROTATE else torch.bfloat16,
        )
        return out if order is not None else out.view(*x.shape[:-1], out.size(-1))

    @staticmethod
    def backward(ctx, grad):
        signs, scales, expert, order, saved = ctx.saved_tensors
        op = ctx.op + 3 if ctx.op else ROTATE
        dx = _transform(
            op, grad, signs, scales, expert, order, ctx.top_k, saved, ctx.dtype
        )
        if ctx.top_k > 1:
            # InputGrad has already scattered the pairs into original token order.
            dx = dx.view(-1, ctx.top_k, dx.size(-1)).sum(1)
        return None, dx.view(ctx.shape), None, None, None, None, None


def _assignments(ids, experts):
    if ids.dtype != torch.long or ids.ndim != 2 or not 0 < experts <= 256:
        raise ValueError("잘못된 전문가 배정")
    flat = ids.flatten()
    if flat.numel() > (2**31 - 1) // 2048:
        raise ValueError("CUDA 인덱스 범위 초과")
    counts = torch.zeros(experts, dtype=torch.int32, device=ids.device)
    counts.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.int32))
    return flat.argsort(stable=True).int(), counts


def compact_layout(ids, experts):
    order, counts = _assignments(ids, experts)
    return order, counts.cumsum(0, dtype=torch.int32)


def assignment_layout(ids, experts, rows):
    """Device-only schedule reused for gate/up, down and both input gradients."""
    if rows not in (16, 32, 64):
        raise ValueError("잘못된 전문가 배정 또는 타일 크기")
    order, counts = _assignments(ids, experts)
    tiles = (counts + rows - 1) // rows
    return (
        order,
        counts.cumsum(0, dtype=torch.int32),
        tiles.cumsum(0, dtype=torch.int32),
    )


def grouped_layout(ids, experts, rows, api):
    """Materialize a GPU tile directory once for the four matrix products."""
    if not ids.is_cuda:
        raise ValueError("CUDA expert IDs required")
    order, ends, tiles = assignment_layout(ids, experts, rows)
    # The allocation is an upper bound. Only plan[0, 2] records are processed.
    plan = ends.new_empty((1 + order.numel() // rows + experts, 3))
    with torch.cuda.device(ids.device):
        status = api.build_tiles(
            ends.data_ptr(),
            tiles.data_ptr(),
            plan.data_ptr(),
            experts,
            rows,
            torch.cuda.current_stream(ids.device).cuda_stream,
        )
    if status:
        raise RuntimeError(f"FITQ CUDA tile builder failed ({status})")
    return order, plan


class ProductSpec(NamedTuple):
    api: object
    code: int
    n: int
    k: int
    tile_bytes: int
    rows: int


@lru_cache(maxsize=256)
def product_spec(api, code, n, k, rows):
    return ProductSpec(api, code, n, k, api.tile_bytes(code), rows)


def _launch(x, streams, plan, spec, transpose):
    api, code, n, k, size, rows = spec
    count = len(streams)
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.shape == (len(x), n if transpose else k)
        and 0 < count <= 256
        and 0 < n <= 2048
        and 0 < k <= 2048
        and n % 16 == k % 16 == 0
        and rows in (16, 32, 64)
        and 0 <= code < 15
        and size > 0
        and streams.dtype == torch.uint8
        and streams.data_ptr() % 4 == 0
        and streams.shape == (count, (n // 16) * (k // 16) * size)
        and streams.is_contiguous()
        and streams.device == x.device
        and len(x) <= (2**31 - 1) // 2048
        and plan.shape == (1 + len(x) // rows + count, 3)
        and plan.device == x.device
        and plan.is_contiguous()
        and plan.dtype == torch.int32
    ):
        raise ValueError("Invalid FITQ CUDA matrix product")
    x = x.contiguous()
    if x.data_ptr() % 16:
        x = x.clone()
    y = x.new_empty((len(x), k if transpose else n))
    if not len(x):
        return y
    with torch.cuda.device(x.device):
        blocks = torch.cuda.get_device_properties(x.device).multi_processor_count * 6
        status = api.product(
            x.data_ptr(),
            streams.data_ptr(),
            plan.data_ptr(),
            y.data_ptr(),
            len(x),
            count,
            n,
            k,
            rows,
            code,
            int(transpose),
            blocks,
            torch.cuda.current_stream(x.device).cuda_stream,
        )
    if status:
        raise RuntimeError(f"FITQ CUDA launch failed ({status})")
    return y


def _product(x, streams, order, plan, spec, transpose):
    # RoutedExperts already works in expert order. Keep the original public
    # FrozenProduct.apply(x, streams, order, plan, spec) in assignment order.
    if order is None:
        return _launch(x, streams, plan, spec, transpose)
    if (
        order.device != x.device
        or order.dtype != torch.int32
        or order.shape != (len(x),)
        or not order.is_contiguous()
    ):
        raise ValueError("Invalid FITQ assignment order")
    index = order.long()
    y = _launch(x.index_select(0, index), streams, plan, spec, transpose)
    return torch.empty_like(y).index_copy_(0, index, y)


class FrozenProduct(torch.autograd.Function):
    """Y=X W^T. Only dX=dY W is needed for frozen experts."""

    @staticmethod
    def forward(ctx, x, streams, order, plan, spec):
        ctx.save_for_backward(streams, order, plan)
        ctx.spec = spec if isinstance(spec, ProductSpec) else product_spec(*spec)
        return _product(x, streams, order, plan, ctx.spec, False)

    @staticmethod
    def backward(ctx, grad):
        dx = _product(grad, *ctx.saved_tensors, ctx.spec, True)
        return dx, None, None, None, None
