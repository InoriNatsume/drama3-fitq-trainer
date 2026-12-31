"""Numerical comparisons for the last eight layers, without training a full run."""

import gc
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from drama_trainer.core.loop import Settings, update

from ..data.cache import batch, comparison_record, extract
from .bridge import bridge
from .parity import compare_scores
from .runtime import Failure, Run
from .sampling import overlay


@torch.no_grad()
def _scores(model, inputs, p):
    semantic, codes = model.eval()(*inputs, scores=True)
    return semantic[0, p - 1 :].cpu(), codes.cpu()


def verify_joint(run: Run, *, backend=None) -> dict:
    record = comparison_record(run)
    limits = run.config.sections.get("verification", {})
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    model = run.model("cuda")
    model._drama_run = run
    p = record["prompt"]
    inputs = batch([record], run.shape, run.limit, "cuda", split_layer=32)
    model.set_adapters(False)
    base = _scores(model, inputs, p)
    model.set_adapters(True)
    if not all(torch.equal(a, b) for a, b in zip(base, _scores(model, inputs, p))):
        raise Failure(6, "초기 LoRA가 출력을 변경했습니다.")
    report = {
        "semantic": compare_scores(
            base[0], record["semantic_reference"], "semantic", limits
        ),
        "codebook": compare_scores(base[1], record["reference"], "codebook", limits),
    }
    settings = Settings.read(run.config.sections["training"], 1)
    optimizer = settings.build_optimizer(model.parameters())
    report["one_update"] = update(
        model.train(), optimizer, [record], settings, run.limit, "cuda", backend=backend
    )
    trained = _scores(model, inputs, p)
    report["update_max_abs"] = {
        "q0": (trained[0][:-1] - base[0][:-1]).abs().max().item(),
        "eos": (trained[0][-1] - base[0][-1]).abs().max().item(),
        "q1_to_q9": (trained[1] - base[1]).abs().amax(dim=(0, 2)).tolist(),
    }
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
        report["adapted_semantic"] = compare_scores(
            trained[0], native["semantic_reference"], "adapted_semantic", limits
        )
        report["adapted_codebook"] = compare_scores(
            trained[1], native["reference"], "adapted_codebook", limits
        )
    return report


def verify_tower(run: Run, *, backend=None) -> dict:
    record = comparison_record(run)
    torch.manual_seed(42)
    tower = run.tower("cuda").eval()
    tower._drama_run = run
    inputs = batch([record], run.shape, run.limit, "cuda")
    with torch.no_grad():
        tower.set_adapters(False)
        original = tower(*inputs, scores=True)
        tower.set_adapters(True)
        initialized = tower(*inputs, scores=True)
        if not torch.equal(original, initialized):
            raise Failure(6, "LoRA 초기화 출력 불일치")
        metrics = compare_scores(
            original,
            record["reference"],
            "codebook",
            run.config.sections.get("verification", {}),
        )
        for key in ("max_abs", "kl", "top1"):
            metrics[key] = [head[key] for head in metrics["per_codebook"]]
    settings = Settings.read(run.config.sections.get("training", {}), 1)
    optimizer = settings.build_optimizer(tower.parameters())
    stats = update(
        tower.train(), optimizer, [record], settings, run.limit, "cuda", backend=backend
    )
    if not any(
        bool(torch.count_nonzero(p))
        for name, p in tower.named_parameters()
        if name.endswith(".b")
    ):
        raise Failure(6, "LoRA B에 갱신이 없습니다.")
    with TemporaryDirectory() as tmp, torch.no_grad():
        path = Path(tmp) / "adapter.safetensors"
        before = tower.eval()(*inputs, scores=True)
        run.save_adapter(tower, path)
        for p in tower.parameters():
            p.zero_()
        run.load_adapter(tower, path)
        after = tower(*inputs, scores=True)
        if not torch.equal(before, after):
            raise Failure(6, "저장 후 재로드 결과 불일치")
    return {"parity": metrics, "one_update": stats, "reload_equal": True}
