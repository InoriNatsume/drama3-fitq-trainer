"""Short independent updates and paired replay of saved AdamW gradients."""

import math
import time
from dataclasses import replace
from pathlib import Path

import torch

from .cache import cached_rows
from .config import ConfigError
from .profiling import UpdateProfile
from .runtime import Failure, Run, numeric, positive
from .training import Settings, batch_layout, epoch_order, prepare_model, read, update


def select_batch(lengths: list[int], settings: Settings, mode: str) -> list[int]:
    """Return zero-based CSV indices, preserving the training order within a batch."""
    count = settings.batch * settings.accumulation
    if mode == "mixed":
        if count < 2 or len(lengths) < count:
            raise ConfigError(
                "--mixed에는 두 건 이상으로 구성된 전체 배치가 필요합니다."
            )
        order = epoch_order(settings, 0, len(lengths), lengths)

        def padding(indices):
            return batch_layout(settings, [lengths[i] for i in indices])[1]

        batches = (
            order[i : i + count] for i in range(0, len(order) - count + 1, count)
        )
        chosen = max(batches, key=padding)
        if not settings.length_bucketing and not padding(chosen):
            raise ConfigError("분할 후 길이가 섞인 배치가 없습니다.")
        return chosen
    mean = sum(lengths) / len(lengths)
    chosen = sorted(
        range(len(lengths)),
        key=lambda i: -lengths[i] if mode == "longest" else abs(lengths[i] - mean),
    )
    return [chosen[i % len(chosen)] for i in range(count)]


def benchmark(
    run: Run,
    steps: int,
    size: int | None,
    rank: int | None,
    longest: bool,
    *,
    mixed: bool = False,
    profile: bool = False,
) -> dict:
    steps = positive(steps, "steps")
    sec = run.config.sections
    settings = Settings.read(sec.get("training", {}), 1)
    if settings.expert_mode != "dense" and run.split_layer != 32:
        raise ConfigError("전문가 비교에는 공동 학습 설정이 필요합니다.")
    if size is not None:
        settings = replace(settings, batch=positive(size, "batch"))
    if rank is not None:
        lora = run.tuning()
        target = positive(rank, "rank")
        local = dict(
            sec.get("lora", {}), rank=target, alpha=lora.alpha * target / lora.rank
        )
        run = replace(run, config=replace(run.config, sections={**sec, "lora": local}))
    paths, dataset = cached_rows(run)
    lengths = [len(read(path)["frames"]) for path in paths]
    mode = "mixed" if mixed else "longest" if longest else "mean"
    chosen = select_batch(lengths, settings, mode)
    count = len(chosen)
    examples = [read(paths[i]) for i in chosen]
    torch.manual_seed(settings.seed)
    torch.cuda.synchronize()
    prepare_start = time.monotonic()
    tower = prepare_model(run.model("cuda"), settings)
    optimizer = settings.build_optimizer(tower.parameters())
    torch.cuda.synchronize()
    prepare_seconds = time.monotonic() - prepare_start
    results = []
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = settings.rate(step, max(steps, math.ceil(len(paths) / count)))
        trace = UpdateProfile() if profile else None
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        stats = update(
            tower,
            optimizer,
            examples,
            settings,
            run.limit,
            "cuda",
            profile=trace,
            verify=False,
        )
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        free, total = torch.cuda.mem_get_info()
        results.append(
            {
                "step": step + 1,
                "phase": "first" if step == 0 else "repeat",
                "ms": 1000 * elapsed,
                "rows_per_second": count / elapsed,
                "micro_batch": stats["micro_batch"],
                "micro_batches": [
                    min(count - i, stats["micro_batch"])
                    for i in range(0, count, stats["micro_batch"])
                ],
                "padding_rows": stats["padding_rows"],
                "peak_allocated": torch.cuda.max_memory_allocated(),
                "peak_reserved": torch.cuda.max_memory_reserved(),
                "device_used": total - free,
                "allocated": torch.cuda.memory_allocated(),
                "reserved": torch.cuda.memory_reserved(),
                "lr": stats["lr"],
                "loss": stats["loss"],
            }
        )
        if trace is not None:
            results[-1]["profile"] = trace.report()
            del trace
    return {
        "mode": mode,
        "expert_mode": settings.expert_mode,
        "model_optimizer_seconds": prepare_seconds,
        "profiled": profile,
        "dataset": dataset,
        "seed": settings.seed,
        "rows": [i + 1 for i in chosen],
        "lengths": [lengths[i] for i in chosen],
        "cache_ids": [paths[i].stem for i in chosen],
        "max_padded_tokens": settings.max_padded_tokens,
        "checkpointing": settings.checkpointing,
        "gradient_checkpointing": settings.checkpointing,
        "length_bucketing": settings.length_bucketing,
        "compile_model": settings.compile_model,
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
    opt_state = initial["optimizer"]
    if isinstance(adam_opt, torch.optim.AdamW) and adam_opt.defaults.get("fused"):
        for group in opt_state["param_groups"]:
            group.update(fused=True, foreach=None)
    adam_opt.load_state_dict(opt_state)
    muon_opt = replace(settings, optimizer="muon").build_optimizer(muon)
    results = []
    for step in range(first, last + 1):
        sample = read(folder / f"grad-{step:09d}.pt")
        if (
            sample["identity"] != initial["identity"]
            or sample.get("capture_id") != initial.get("capture_id")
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
    return {
        "capture_id": initial.get("capture_id"),
        "first": first,
        "last": last,
        "muon_lr_scale": multiplier,
        "muon_adjust_lr_fn": settings.muon_adjust,
        "weight_decay": settings.decay,
        "measurements": results,
    }
