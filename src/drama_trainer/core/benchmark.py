"""GPU profiling, paired optimizer replay and expert-mode comparisons."""

from __future__ import annotations

import gc
import math
import time
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from drama_trainer.config import (
    EXIT_INPUT,
    EXIT_NUMERICAL,
    EXIT_RUNTIME,
    EXPERT_MODES,
    AppConfig,
    ConfigError,
    Failure,
)

from .contracts import ModelBackend
from .loop import (
    Settings,
    batch_layout,
    build_model,
    epoch_order,
    microbatch_size,
    numeric,
    positive,
    read,
    update,
)
from .optimizers import load_optimizer_state

if TYPE_CHECKING:
    import torch


def routing_stats(
    ids: torch.Tensor, lengths: list[int], experts: int, compact=False, tile_rows=0
) -> dict:
    """Lengths are prefix-state rows, including the prompt and excluding final EOS."""
    import torch

    width = max(lengths)
    valid = torch.arange(width)[None, :] < torch.tensor(lengths)[:, None]
    ids = ids.cpu()
    total = torch.bincount(ids.flatten(), minlength=experts)
    if len(ids) != (sum(lengths) if compact else valid.numel()):
        raise ValueError("전문가 입력 행 수 불일치")
    padding = (
        torch.zeros_like(total)
        if compact
        else torch.bincount(ids[~valid.flatten()].flatten(), minlength=experts)
    )
    peak = int(total.max())
    slots = experts * peak
    if tile_rows:
        slots = int(((total + tile_rows - 1) // tile_rows).sum()) * tile_rows
    return {
        "compact": compact,
        "tile_rows": tile_rows,
        "valid_rows": sum(lengths),
        "padding_rows": valid.numel() - sum(lengths),
        "assignments": ids.numel(),
        "padding_assignments": int(padding.sum()),
        "max_tokens_per_expert": peak,
        "max_valid_tokens_per_expert": int((total - padding).max()),
        "slots_per_projection": slots,
        "tokens_by_expert": total.tolist(),
        "padding_by_expert": padding.tolist(),
    }


def span(profile, name):
    return nullcontext() if profile is None else profile.measure(name)


def checkpoint_block(profile, name, block, *args, **kwargs):
    from torch.utils.checkpoint import checkpoint

    if profile is not None:
        # Non-reentrant checkpointing can leave the block before forward returns.
        # The context still closes when recomputation stops early.
        kwargs["context_fn"] = lambda: (nullcontext(), profile.measure(name))
    return checkpoint(block, *args, use_reentrant=False, **kwargs)


class Profiler:
    def __init__(self):
        self.events = []
        self.routes = []
        self.chunk = 0
        self.lengths = []
        self.recomputing = False

    def start_chunk(self, lengths):
        self.chunk += 1
        self.lengths = [n - 1 for n in lengths]

    def route(self, layer, ids, experts, compact=False, tile_rows=0):
        if not self.recomputing:
            # Defer the CPU copy and histogram until after the timed update.
            self.routes.append(
                (
                    self.chunk,
                    layer,
                    ids.detach(),
                    self.lengths,
                    experts,
                    compact,
                    tile_rows,
                )
            )

    @contextmanager
    def measure(self, name):
        import torch

        previous = self.recomputing
        if previous:
            name = "recompute." + name
        self.recomputing = name.startswith("recompute.")
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        before = torch.cuda.memory_allocated()
        start.record()
        try:
            yield
        finally:
            end.record()
            self.recomputing = previous
            self.events.append(
                (name, start, end, before, torch.cuda.memory_allocated())
            )

    def report(self):
        elapsed = defaultdict(float)
        samples = defaultdict(int)
        for name, start, end, before, after in self.events:
            elapsed[name] += start.elapsed_time(end)
            samples[name] = max(samples[name], before, after)
        return {
            "inclusive_ms": dict(elapsed),
            "max_boundary_allocated": dict(samples),
            "routing": [
                {"chunk": chunk, "layer": layer, **routing_stats(*args)}
                for chunk, layer, *args in self.routes
            ],
        }


UpdateProfile = Profiler


def select_batch(lengths: list[int], settings: Settings, mode: str) -> list[int]:
    """Return zero-based CSV indices, preserving the training order within a batch."""
    if not lengths:
        raise Failure(EXIT_INPUT, "학습할 캐시가 없습니다.", "benchmark", "loop")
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


def benchmark_run(
    backend: ModelBackend,
    config: AppConfig,
    *,
    steps: int = 3,
    batch: int | None = None,
    rank: int | None = None,
    longest: bool = False,
    mixed: bool = False,
    profile: bool = False,
    **options,
) -> dict:
    import torch

    steps = positive(steps, "steps")
    if config.kernel.expert_mode != "dense" and config.adapter.target != "joint":
        raise ConfigError("전문가 비교에는 공동 학습 설정이 필요합니다.")
    config = config.model_copy(deep=True)
    if batch is not None:
        config.training.micro_batch_size = positive(batch, "batch")
    if rank is not None:
        target = positive(rank, "rank")
        config.adapter.alpha = config.adapter.alpha * target / config.adapter.rank
        config.adapter.rank = target
    settings = Settings.read(config, 1)
    data = backend.cached_dataset(config, **options)
    paths, dataset = data.paths, data.cache_id
    lengths = data.lengths or [len(read(p)["frames"]) for p in paths]
    mode = "mixed" if mixed else "longest" if longest else "mean"
    chosen = select_batch(lengths, settings, mode)
    count = len(chosen)
    examples = [read(paths[i]) for i in chosen]
    torch.manual_seed(settings.seed)
    torch.cuda.synchronize()
    prepare_start = time.monotonic()
    tower, _, optimizer = build_model(backend, config, settings, options)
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
            config.dataset.max_seq_len,
            "cuda",
            backend=backend,
            step=step + 1,
            batch_ids=tuple(paths[i].stem for i in chosen),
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
        "rank": config.adapter.rank,
        "batch": settings.batch,
        "accumulation": settings.accumulation,
        "max_length": max(len(r["frames"]) for r in examples),
        "measurements": results,
    }


def cosine(a, b):
    import torch

    den = a.norm() * b.norm()
    return None if den.item() == 0 else (torch.dot(a, b) / den).item()


def replay_run(
    backend: ModelBackend,
    config: AppConfig,
    *,
    first: int,
    last: int,
    lr_scale: float = 1.0,
    **options,
) -> dict:
    import torch

    with torch.no_grad():
        return _replay(config, first, last, lr_scale)


def _replay(config, first, last, multiplier):
    import torch

    first = positive(first, "first")
    last = positive(last, "last", first)
    if numeric(multiplier, "lr_scale") <= 0:
        raise ConfigError("lr_scale은 양수여야 합니다.")
    if config.gradient_capture is None:
        raise ConfigError("gradient_capture 설정이 필요합니다.")
    folder = Path(config.gradient_capture.dir)
    initial = read(folder / f"grad-{first:09d}.pt")
    if "adapter" not in initial or initial.get("optimizer_name") != "adamw":
        raise ConfigError("AdamW 채취 구간의 첫 step이 필요합니다.")
    settings = Settings.read(config, 1)
    keys = list(initial["adapter"])
    adam = [p.cuda().clone() for p in initial["adapter"].values()]
    muon = [p.clone() for p in adam]
    adam_opt = replace(settings, optimizer="adamw").build_optimizer(adam)
    load_optimizer_state(adam_opt, initial["optimizer"])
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
            raise Failure(EXIT_RUNTIME, "서로 다른 채취 구간입니다.")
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
            raise Failure(EXIT_NUMERICAL, "비정상적인 optimizer 갱신값")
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


def variant(config: AppConfig, mode: str) -> AppConfig:
    if mode not in EXPERT_MODES:
        raise ConfigError("전문가 연산 모드 오류")
    if config.adapter.target != "joint" or config.optimizer.type != "adamw":
        raise ConfigError("전문가 비교는 공동 학습과 AdamW를 사용합니다.")
    current = config.model_copy(deep=True)
    current.kernel.expert_mode = mode
    return current


class RouteCheck(UpdateProfile):
    def __init__(self):
        super().__init__()
        self.forward = {}
        self.replayed = set()

    def route(self, layer, ids, experts, compact=False, tile_rows=0):
        import torch

        key = (self.chunk, layer)
        # This is a diagnostic pass, outside the throughput benchmark.
        if self.recomputing:
            if not torch.equal(self.forward[key], ids):
                raise Failure(EXIT_NUMERICAL, f"재계산 중 전문가 배정 변화 {key}")
            self.replayed.add(key)
        else:
            self.forward[key] = ids.detach()
            super().route(layer, ids, experts, compact, tile_rows)

    def selected(self, checkpointing):
        import torch

        if checkpointing and self.replayed != set(self.forward):
            raise Failure(EXIT_NUMERICAL, "전문가 재계산 기록 누락")
        for chunk, layer, ids, lengths, _, compact, _ in self.routes:
            if not compact:
                keep = (
                    torch.arange(max(lengths))[None, :] < torch.tensor(lengths)[:, None]
                )
                ids = ids.cpu()[keep.flatten()]
            yield f"route/{chunk}/{layer}", ids.cpu()


def _scores(backend, model, records, settings):
    import torch

    model.eval()
    size = microbatch_size(
        settings, len(records), max(len(r["frames"]) for r in records)
    )
    for i in range(0, len(records), size):
        chunk = records[i : i + size]
        inputs = backend.collate_batch(chunk, model, "cuda")
        with torch.no_grad():
            semantic, residual = model(*inputs, scores=True)
            # Each record predicts EOS on its last valid hidden row.
            lengths = torch.tensor(
                [len(r["frames"]) - 1 for r in chunk], device=semantic.device
            )
            valid = (
                torch.arange(semantic.size(1), device=semantic.device)
                < lengths[:, None]
            )
            yield f"semantic/{i}", semantic[valid].cpu()
            for j in range(residual.size(1)):
                yield f"q{j + 1}/{i}", residual[:, j].cpu()
            del semantic, residual, inputs


def _snapshot(backend, config, records, total, options):
    import torch

    settings = Settings.read(config, 1)
    torch.manual_seed(settings.seed)
    model, _, optimizer = build_model(backend, config, settings, options)
    before = {k: p.detach().cpu() for k, p in model.named_parameters()}
    snapshots = {"initial/" + k: v for k, v in before.items()}
    for step in range(2):
        values = {}
        values.update(_scores(backend, model, records, settings))
        for group in optimizer.param_groups:
            group["lr"] = settings.rate(step, total)
        trace = RouteCheck()

        def capture(module, _optimizer, values=values):
            for name, p in module.named_parameters():
                values["grad/" + name] = p.grad.detach().cpu()

        stats = update(
            model.train(),
            optimizer,
            records,
            settings,
            config.dataset.max_seq_len,
            "cuda",
            capture,
            backend=backend,
            step=step + 1,
            profile=trace,
        )
        values.update(trace.selected(settings.checkpointing))
        values["loss"] = torch.tensor([stats["semantic_loss"], *stats["head_loss"]])
        values["rng"] = torch.cuda.get_rng_state()
        for name, param in model.named_parameters():
            after = param.detach().cpu()
            values["delta/" + name] = after - before[name]
            before[name] = after
        for group in ("backbone", "tower"):
            for suffix in (".a", ".b") if step else (".b",):
                for kind in ("grad", "delta"):
                    if not any(
                        bool(t.count_nonzero())
                        for key, t in values.items()
                        if key.startswith(f"{kind}/{group}.") and key.endswith(suffix)
                    ):
                        raise Failure(
                            EXIT_NUMERICAL,
                            f"{step + 1}회차 {kind} {group}{suffix} 변화 없음",
                        )
        snapshots.update({f"{step + 1}/{k}": v for k, v in values.items()})
    return snapshots


def _difference(reference, actual):
    import torch

    if reference.keys() != actual.keys():
        raise Failure(EXIT_NUMERICAL, "비교 항목 불일치")
    errors = {}
    for key, a in reference.items():
        b = actual[key]
        if b.shape != a.shape or b.dtype != a.dtype:
            raise Failure(EXIT_NUMERICAL, f"비교 형식 불일치 {key}")
        if not torch.is_floating_point(a):
            if not torch.equal(a, b):
                errors[key] = {"mismatches": int((a != b).sum())}
            continue
        delta = b.float() - a.float()
        if not torch.isfinite(delta).all():
            raise Failure(EXIT_NUMERICAL, f"비유한 비교값 {key}")
        if delta.count_nonzero():
            norm = a.float().norm().item()
            rounded = torch.nextafter(a, b).float() - a.float()
            l2 = delta.norm().item()
            errors[key] = {
                "max_abs": delta.abs().max().item(),
                "l2": l2,
                "relative_l2": l2 / norm if norm else None,
                "one_ulp_l2": rounded.norm().item(),
                "outside_one_ulp": int((delta.abs() > rounded.abs()).sum()),
            }
    return errors


def compare_updates(
    backend: ModelBackend, config: AppConfig, mode: str, **options
) -> dict:
    import torch

    baseline, candidate = variant(config, "dense"), variant(config, mode)
    settings = Settings.read(baseline, 1)
    data = backend.cached_dataset(baseline, **options)
    paths, dataset = data.paths, data.cache_id
    lengths = data.lengths or [len(read(p)["frames"]) for p in paths]
    chosen = select_batch(lengths, settings, "mixed")
    records = [read(paths[i]) for i in chosen]
    total = math.ceil(len(paths) / len(chosen))

    def sample(current):
        gc.collect()
        torch.cuda.empty_cache()
        return _snapshot(backend, current, records, total, options)

    reference = sample(baseline)
    repeat = _difference(reference, sample(baseline))
    errors = _difference(reference, sample(candidate))
    review = [
        k
        for k, v in errors.items()
        if "mismatches" in v
        or k.startswith("initial/")
        or v["max_abs"] > repeat.get(k, {}).get("max_abs", 0)
        or v["l2"] > repeat.get(k, {}).get("l2", 0)
    ]
    return {
        "expert_mode": mode,
        "dataset": dataset,
        "rows": [i + 1 for i in chosen],
        "seed": settings.seed,
        "checkpointing": settings.checkpointing,
        "compared_tensors": len(reference),
        "baseline_repeat": repeat,
        "candidate_differences": errors,
        "review": review,
        "exact": not errors,
    }
