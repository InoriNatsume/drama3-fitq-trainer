"""Numerical comparisons for the last eight layers, without training a full run."""

import gc
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from .cache import batch, bridge, cached_rows, extract
from .runtime import Failure, Run
from .sampling import overlay
from .training import Settings, read, update


def _compare(pred: torch.Tensor, ref: torch.Tensor) -> dict:
    a, b = pred.float().cpu(), ref.float().cpu()
    if a.shape != b.shape or not torch.isfinite(a - b).all():
        raise Failure(6, "원본 엔진 출력의 차원이나 유한성 오류")
    return {
        "relative_l2": ((a - b).norm() / b.norm().clamp_min(1e-12)).item(),
        "kl": F.kl_div(a.log_softmax(-1), b.softmax(-1), reduction="none")
        .sum(-1)
        .mean()
        .item(),
        "top1": (a.argmax(-1) == b.argmax(-1)).float().mean().item(),
    }


@torch.no_grad()
def _scores(model, inputs, p):
    semantic, codes = model.eval()(*inputs, scores=True)
    return semantic[0, p - 1 :].cpu(), codes.cpu()


def verify_joint(run: Run) -> dict:
    paths, _ = cached_rows(run, 1)
    record = read(paths[0])
    if not all(
        k in record for k in ("semantic_reference", "reference", "native_hidden")
    ):
        raise Failure(4, "첫 녹음의 32층 비교 캐시가 필요합니다.")
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    model = run.model("cuda")
    p = record["prompt"]
    inputs = batch([record], run.shape, run.limit, "cuda", split_layer=32)
    model.set_adapters(False)
    base = _scores(model, inputs, p)
    model.set_adapters(True)
    if not all(torch.equal(a, b) for a, b in zip(base, _scores(model, inputs, p))):
        raise Failure(6, "초기 LoRA가 출력을 변경했습니다.")
    report = {
        "semantic": _compare(base[0], record["semantic_reference"]),
        "codebook": _compare(base[1], record["reference"]),
    }
    print("Native comparison", report, flush=True)
    settings = Settings.read(run.config.sections["training"], 1)
    optimizer = settings.build_optimizer(model.parameters())
    report["one_update"] = update(
        model.train(), optimizer, [record], settings, run.limit, "cuda"
    )
    trained = _scores(model, inputs, p)
    for i, part in enumerate(("backbone", "tower")):
        changed = [
            bool(t.count_nonzero())
            for n, t in model.named_parameters()
            if n.startswith(part + ".") and n.endswith(".b")
        ]
        if not any(changed) or torch.equal(base[i], trained[i]):
            raise Failure(6, f"{part} 갱신 후 변화가 없습니다.")
        report[part + "_updated"] = sum(changed)
    with TemporaryDirectory() as directory:
        adapter = Path(directory) / "joint.safetensors"
        run.save_adapter(model, adapter)
        with torch.no_grad():
            for param in model.parameters():
                param.zero_()
        run.load_adapter(model, adapter)
        reloaded = _scores(model, inputs, p)
        if not all(torch.equal(a, b) for a, b in zip(trained, reloaded)):
            raise Failure(6, "저장 후 재로드 결과 불일치")
        report["reload_equal"] = True
        report["peak_bytes"] = torch.cuda.max_memory_allocated()
        print("Joint update", report, flush=True)
        del model, optimizer, param, inputs
        gc.collect()
        torch.cuda.empty_cache()
        weights = Path(directory) / "overlay.safetensors"
        count = overlay(run, adapter, weights)
        with bridge(
            run, "joint_eval", str(weights), "42", "0.8", "0.8", str(count)
        ) as stream:
            native = extract(run, stream, p, record["frames"], True)
        if not torch.equal(native["hidden"], record["hidden"]):
            raise Failure(6, "고정된 32층 출력이 변경됐습니다.")
        if torch.equal(native["semantic_reference"], record["semantic_reference"]):
            raise Failure(6, "합성 엔진에서 Backbone 변화가 없습니다.")
        report["native_pairs"] = count
        report["adapted_semantic"] = _compare(trained[0], native["semantic_reference"])
        report["adapted_codebook"] = _compare(trained[1], native["reference"])
    return report
