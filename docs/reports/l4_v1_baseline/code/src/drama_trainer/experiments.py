"""Short independent updates and paired replay of saved AdamW gradients."""

import math
import time
from dataclasses import replace
from pathlib import Path

import torch

from .cache import cached_rows
from .config import ConfigError
from .runtime import Failure, Run, numeric, positive
from .training import Settings, read, update


def benchmark(
    run: Run, steps: int, size: int | None, rank: int | None, longest: bool
) -> dict:
    steps = positive(steps, "steps")
    sec = run.config.sections
    settings = Settings.read(sec.get("training", {}), 1)
    if size is not None:
        settings = replace(settings, batch=positive(size, "batch"))
    if rank is not None:
        lora = run.tuning()
        target = positive(rank, "rank")
        local = dict(
            sec.get("lora", {}), rank=target, alpha=lora.alpha * target / lora.rank
        )
        run = replace(run, config=replace(run.config, sections={**sec, "lora": local}))
    paths, _ = cached_rows(run)
    lengths = [len(read(path)["frames"]) for path in paths]
    mean = sum(lengths) / len(lengths)
    chosen = sorted(
        range(len(paths)),
        key=lambda i: -lengths[i] if longest else abs(lengths[i] - mean),
    )
    count = settings.batch * settings.accumulation
    examples = [read(paths[chosen[i % len(chosen)]]) for i in range(count)]
    torch.manual_seed(settings.seed)
    tower = run.model("cuda").train()
    optimizer = settings.build_optimizer(tower.parameters())
    results = []
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = settings.rate(step, max(steps, math.ceil(len(paths) / count)))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        stats = update(tower, optimizer, examples, settings, run.limit, "cuda")
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        free, total = torch.cuda.mem_get_info()
        results.append(
            {
                "step": step + 1,
                "ms": 1000 * elapsed,
                "rows_per_second": count / elapsed,
                "peak_allocated": torch.cuda.max_memory_allocated(),
                "peak_reserved": torch.cuda.max_memory_reserved(),
                "device_used": total - free,
                "loss": stats["loss"],
            }
        )
    return {
        "rank": run.tuning().rank,
        "batch": settings.batch,
        "accumulation": settings.accumulation,
        "max_length": max(len(r["frames"]) for r in examples),
        "measurements": results,
    }


def cosine(a, b):
    den = a.norm() * b.norm()
    return None if den.item() == 0 else (torch.dot(a, b) / den).item()


@torch.no_grad()
def replay(config, first: int, last: int, multiplier: float) -> dict:
    first = positive(first, "first")
    last = positive(last, "last", first)
    if numeric(multiplier, "lr_scale") <= 0:
        raise ConfigError("lr_scale은 양수여야 합니다.")
    folder = Path(config.sections["gradient_capture"]["dir"])
    initial = read(folder / f"grad-{first:09d}.pt")
    if "adapter" not in initial or initial.get("optimizer_name") != "adamw":
        raise ConfigError("AdamW 채취 구간의 첫 step이 필요합니다.")
    settings = Settings.read(config.sections.get("training", {}), 1)
    keys = list(initial["adapter"])
    adam = [p.cuda().clone() for p in initial["adapter"].values()]
    muon = [p.clone() for p in adam]
    adam_opt = replace(settings, optimizer="adamw").build_optimizer(adam)
    adam_opt.load_state_dict(initial["optimizer"])
    muon_opt = replace(settings, optimizer="muon").build_optimizer(muon)
    results = []
    for step in range(first, last + 1):
        sample = read(folder / f"grad-{step:09d}.pt")
        if (
            sample["identity"] != initial["identity"]
            or sample["step"] != step
            or list(sample["gradients"]) != keys
            or (step > first and "adapter" in sample)
        ):
            raise Failure(5, "서로 다른 채취 구간입니다.")
        updates = []
        durations = []
        for params, opt, scale in ((adam, adam_opt, 1.0), (muon, muon_opt, multiplier)):
            opt.param_groups[0]["lr"] = sample["lr"] * scale
            for name, p in zip(keys, params, strict=True):
                p.grad = sample["gradients"][name].cuda()
            torch.nn.utils.clip_grad_norm_(
                params, sample["max_grad_norm"], error_if_nonfinite=True
            )
            before = torch.cat([p.flatten() for p in params])
            torch.cuda.synchronize()
            start = time.monotonic()
            opt.step()
            torch.cuda.synchronize()
            durations.append((time.monotonic() - start) * 1000)
            updates.append(torch.cat([p.flatten() for p in params]) - before)
        grad = torch.cat([p.grad.flatten() for p in adam])
        if not all(torch.isfinite(delta).all() for delta in updates):
            raise Failure(6, "비정상적인 optimizer 갱신값")
        results.append(
            {
                "step": step,
                "adamw_ms": durations[0],
                "muon_ms": durations[1],
                "adamw_rms": updates[0].square().mean().sqrt().item(),
                "muon_rms": updates[1].square().mean().sqrt().item(),
                "update_cosine": cosine(*updates),
                "adamw_descent_cosine": cosine(-grad, updates[0]),
                "muon_descent_cosine": cosine(-grad, updates[1]),
            }
        )
    return {"muon_lr_scale": multiplier, "measurements": results}
