"""Backend-independent gradient accumulation, checkpoints and training."""

import gc
import hashlib
import json
import math
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import copy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from drama_trainer.config import (
    EXIT_INPUT,
    EXIT_NUMERICAL,
    EXIT_RUNTIME,
    AppConfig,
    ConfigError,
    Failure,
    OptimizerConfig,
    expert_mode,
    training_flag,
)
from drama_trainer.config.reports import _atomic_write

from .contracts import AdapterMethod, ModelBackend, StepMetrics, TrainHook
from .hooks import GradientCaptureHook, atomic_save, build_hooks
from .optimizers import load_optimizer_state
from .registry import get_adapter, get_backend, get_optimizer


def positive(n: object, name: str, minimum: int = 1) -> int:
    if type(n) is not int or n < minimum:
        raise ConfigError(f"{name} 설정을 확인하세요.")
    return n


def numeric(n: object, name: str, minimum: float = 0) -> float:
    if (
        isinstance(n, bool)
        or not isinstance(n, (int, float))
        or not math.isfinite(n)
        or n < minimum
    ):
        raise ConfigError(f"{name} 설정을 확인하세요.")
    return float(n)


@dataclass(frozen=True)
class Settings:
    epochs: int
    batch: int
    accumulation: int
    seed: int
    lr: float
    warmup: int
    minimum: float
    decay: float
    clip: float
    optimizer: str
    scheduler: str
    checkpointing: bool
    muon_adjust: str | None
    max_padded_tokens: int = 0
    expert_mode: str = "dense"
    length_bucketing: bool = False
    compile_model: bool = False
    fused: bool = True

    @classmethod
    def read(cls, train: dict | AppConfig, epochs: int | None = None) -> "Settings":
        if isinstance(train, AppConfig):
            train = {
                **train.training.model_dump(),
                **train.kernel.model_dump(),
                **train.optimizer.model_dump(),
                "optimizer": train.optimizer.type,
            }
        if epochs is None and "epochs" not in train:
            raise ConfigError("측정 후 training.epochs 또는 --epochs를 지정하세요.")
        s = cls(
            positive(train.get("epochs") if epochs is None else epochs, "epochs"),
            positive(train.get("micro_batch_size", 1), "micro_batch_size"),
            positive(train.get("gradient_accumulation", 1), "gradient_accumulation"),
            positive(train.get("seed", 42), "seed", 0),
            numeric(train.get("learning_rate", 4e-5), "learning_rate"),
            positive(train.get("warmup_steps", 0), "warmup_steps", 0),
            numeric(train.get("min_lr_ratio", 0.0), "min_lr_ratio"),
            numeric(train.get("weight_decay", 0.01), "weight_decay"),
            numeric(train.get("max_grad_norm", 1.0), "max_grad_norm"),
            train.get("optimizer", "adamw"),
            train.get("scheduler", "cosine"),
            training_flag(train, "gradient_checkpointing", True),
            train.get("muon_adjust_lr_fn"),
            positive(train.get("max_padded_tokens", 0), "max_padded_tokens", 0),
            expert_mode(train),
            training_flag(train, "length_bucketing"),
            training_flag(train, "compile_model"),
            training_flag(train, "fused", True),
        )
        if (
            s.lr <= 0
            or s.clip <= 0
            or s.minimum > 1
            or s.scheduler not in ("cosine", "constant")
            or s.muon_adjust not in (None, "match_rms_adamw", "original")
        ):
            raise ConfigError("학습 설정의 범위 또는 종류를 확인하세요.")
        return s

    def optimizer_config(self) -> OptimizerConfig:
        return OptimizerConfig(
            type=self.optimizer,
            learning_rate=self.lr,
            warmup_steps=self.warmup,
            min_lr_ratio=self.minimum,
            weight_decay=self.decay,
            max_grad_norm=self.clip,
            scheduler=self.scheduler,
            muon_adjust_lr_fn=self.muon_adjust,
            fused=self.fused,
        )

    def rate(self, step: int, total: int) -> float:
        return get_optimizer(self.optimizer).lr_for_step(
            step, total, self.optimizer_config()
        )

    def build_optimizer(self, parameters):
        return get_optimizer(self.optimizer).build_optimizer(
            parameters, self.optimizer_config()
        )


def read(path: Path) -> dict:
    import torch

    return torch.load(path, map_location="cpu", weights_only=True)


def order_for(
    epoch: int,
    count: int,
    seed: int,
    lengths: list[int] | None = None,
    batch_size: int = 1,
) -> list[int]:
    rng = random.Random(seed + epoch)
    order = list(range(count))
    if lengths is None:
        rng.shuffle(order)
        return order
    if len(lengths) != count or batch_size < 1:
        raise ValueError("배치 크기 또는 캐시 길이 목록 오류")
    # Jitter by up to 2% so neighbors can cross batch boundaries each epoch.
    order.sort(key=lambda i: lengths[i] * (1 + 0.02 * rng.random()))
    end = count - count % batch_size
    groups = [order[i : i + batch_size] for i in range(0, end, batch_size)]
    rng.shuffle(groups)
    # Keep the partial optimizer step last so resume offsets stay valid.
    return [i for group in groups for i in group] + order[end:]


def epoch_order(
    settings: Settings, epoch: int, count: int, lengths: list[int] | None
) -> list[int]:
    if settings.length_bucketing and lengths is None:
        raise ValueError("길이별 배치에 캐시 길이 목록이 필요합니다.")
    return order_for(
        epoch,
        count,
        settings.seed,
        lengths if settings.length_bucketing else None,
        settings.batch * settings.accumulation,
    )


def _prefetch(
    pool, paths, settings, lengths, start, stop, per_epoch, *, with_ids=False
):
    """Queue only the next update. Resolve futures in dataset order."""
    effective = settings.batch * settings.accumulation
    pending = []
    ids = ()
    for step in range(start, stop):
        epoch, offset = divmod(step, per_epoch)
        if step == start or offset == 0:
            order = epoch_order(settings, epoch, len(paths), lengths)
        indices = order[offset * effective : (offset + 1) * effective]
        ready = [future.result() for future in pending]
        pending = [pool.submit(read, paths[i]) for i in indices]
        if ready:
            yield (ready, ids) if with_ids else ready
        if with_ids:
            ids = tuple(paths[i].stem for i in indices)
    if pending:
        ready = [future.result() for future in pending]
        yield (ready, ids) if with_ids else ready


def microbatch_size(settings: Settings, count: int, longest: int) -> int:
    """Bound padded sequence length without changing the optimizer batch."""
    size = settings.batch
    if settings.max_padded_tokens:
        capacity = max(1, settings.max_padded_tokens // longest)
        if capacity < size:
            size = math.ceil(count / math.ceil(count / capacity))
    return min(count, size)


def batch_layout(settings: Settings, lengths: list[int]) -> tuple[int, int]:
    """Use the same padded-row count for training and mixed-batch selection."""
    count = len(lengths)
    size = microbatch_size(settings, count, max(lengths))
    valid = sum(lengths) - count  # Final EOS has no hidden row.
    while True:
        chunks = (lengths[i : i + size] for i in range(0, count, size))
        padding = sum(len(c) * max(c) - sum(c) for c in chunks)
        if (
            not settings.length_bucketing
            or size == 1
            or padding < 0.05 * (valid + padding)
        ):
            return size, padding
        # Sparse tails may lack close neighbors. Split only the microbatch,
        # preserving the optimizer step and per-target loss normalization.
        size = (size + 1) // 2


def _all_finite(tensors):
    import torch

    with torch.no_grad():
        norms = torch._foreach_norm(tensors, math.inf)
        return torch.isfinite(torch.stack(norms)).all()


def _check_capture(params, totals, stats, semantic, codebook, step, ids):
    import torch

    gradients = [p.grad for p in params]
    tensors = [totals, *gradients]
    if stats.numel():
        tensors.append(stats)
    if not _all_finite(tensors):
        norm = torch.stack(torch._foreach_norm(gradients, 2.0)).norm()
        _numerical_error(
            "저장할 gradient에 비정상값이 있습니다.",
            step,
            tuple(ids),
            float(semantic),
            float(codebook),
            float(norm),
        )


@dataclass
class TrainContext:
    backend: ModelBackend
    config: AppConfig
    settings: Settings
    model: Any
    adapter: AdapterMethod
    optimizer: Any
    identity: str
    capture_id: str
    step: int = 0


def build_model(backend, config, settings, options):
    # Never bind model weights to the global registry prototype.
    adapter = copy(get_adapter(config.adapter.type))
    model = backend.build_training_model(config, adapter, **options)
    model = backend.prepare_model(model, config)
    optimizer = settings.build_optimizer(adapter.trainable_parameters())
    return model, adapter, optimizer


def _numerical_error(message, step, ids, semantic, codebook, norm):
    print(
        f"[train/loop] step={step} batch_ids={ids!r} semantic_loss={semantic} "
        f"codebook_loss={codebook} grad_norm={norm}",
        file=sys.stderr,
        flush=True,
    )
    raise Failure(EXIT_NUMERICAL, message, stage="train", component="loop")


def update(
    tower,
    optimizer,
    records: list[dict],
    settings: Settings,
    limit: int,
    device: str,
    capture=None,
    *,
    backend: ModelBackend | None = None,
    profile=None,
    verify: bool = True,
    context: TrainContext | None = None,
    hooks: tuple[TrainHook, ...] | list[TrainHook] = (),
    step: int = 1,
    batch_ids: tuple[str, ...] = (),
) -> dict:
    import torch

    from .benchmark import span

    if backend is None:
        backend = get_backend("drama3")
    optimizer.zero_grad(set_to_none=True)
    frames = sum(len(r["frames"]) - 1 - r["prompt"] for r in records)
    if frames < 1:
        raise Failure(EXIT_INPUT, "학습할 음성 프레임이 없습니다.", "train", "loop")
    semantic_tokens = frames + len(records)
    row_lengths = [len(r["frames"]) for r in records]
    size, padding = batch_layout(settings, row_lengths)
    ids = []
    sums = None
    modified = False
    totals = torch.zeros(3, device=device)
    joint = False
    for i in range(0, len(records), size):
        chunk = records[i : i + size]
        inputs = backend.collate_batch(chunk, tower, device, verify=verify)
        if profile is not None:
            profile.start_chunk(row_lengths[i : i + size])
        with span(profile, "forward"):
            batch = backend.compute_batch_loss(
                tower,
                inputs,
                frames=frames,
                semantic_tokens=semantic_tokens,
                profile=profile,
            )
            if not batch.batch_ids:
                batch.batch_ids = batch_ids[i : i + size] or tuple(
                    str(r.get("id", r.get("cache_id", i + j)))
                    for j, r in enumerate(chunk)
                )
            ids.extend(batch.batch_ids)
            original = batch.loss
            for hook in hooks:
                batch.loss = hook.modify_loss(context, batch)
            loss = batch.loss
            modified |= loss is not original
            del original
        with span(profile, "backward"):
            loss.backward()
        totals[0] += loss.detach()
        if batch.semantic_loss is not None:
            joint = True
            totals[1] += torch.as_tensor(batch.semantic_loss, device=device).detach()
        if batch.head_loss is None and batch.codebook_loss is not None:
            totals[2] += torch.as_tensor(batch.codebook_loss, device=device).detach()
        if batch.head_loss is not None:
            if sums is None:
                sums = torch.zeros_like(batch.head_loss, dtype=torch.float32)
            sums += batch.head_loss.detach()
        del batch, loss, inputs

    params = [p for group in optimizer.param_groups for p in group["params"]]
    if any(p.grad is None for p in params):
        raise Failure(
            EXIT_NUMERICAL, "연결되지 않은 LoRA 계수가 있습니다.", "train", "loop"
        )
    stats = sums / frames if sums is not None else totals.new_empty(0)
    semantic = totals[1] / semantic_tokens
    codebook = stats.mean() if sums is not None else totals[2]
    capturing = capture is not None or any(
        isinstance(h, GradientCaptureHook) and h.window_start(step) is not None
        for h in hooks
    )
    if capturing:
        _check_capture(params, totals, stats, semantic, codebook, step, ids)
    if capture is not None:
        capture(tower, optimizer)
    for hook in hooks:
        hook.on_before_step(context, step)
    norm = torch.nn.utils.clip_grad_norm_(params, settings.clip)
    # One device-to-host transfer for the entire accumulated step, including hook loss.
    summary = torch.stack((norm, codebook, semantic, totals[0]))
    grad_norm, codebook_loss, semantic_loss, actual_loss, *head_loss = torch.cat(
        (summary, stats)
    ).tolist()
    if not all(
        map(math.isfinite, (actual_loss, codebook_loss, semantic_loss, *head_loss))
    ):
        _numerical_error(
            "유한하지 않은 손실값",
            step,
            tuple(ids),
            semantic_loss,
            codebook_loss,
            grad_norm,
        )
    if not math.isfinite(grad_norm):
        _numerical_error(
            "유한하지 않은 gradient",
            step,
            tuple(ids),
            semantic_loss,
            codebook_loss,
            grad_norm,
        )
    with span(profile, "optimizer"):
        optimizer.step()
    if not _all_finite(params):
        _numerical_error(
            "갱신된 LoRA 파라미터에 비정상값이 있습니다.",
            step,
            tuple(ids),
            semantic_loss,
            codebook_loss,
            grad_norm,
        )
    result = {
        "loss": codebook_loss,
        "head_loss": head_loss,
        "frames": frames,
        "micro_batch": size,
        "max_length": max(row_lengths),
        "padding_rows": padding,
        "gradient_norm": grad_norm,
        "clip_scale": min(1.0, settings.clip / (grad_norm + 1e-6)),
        "lr": optimizer.param_groups[0]["lr"],
    }
    if joint:
        result.update(
            semantic_tokens=semantic_tokens,
            semantic_loss=semantic_loss,
            codebook_loss=result["loss"],
            loss=semantic_loss + result["loss"],
        )

    if sums is None or modified:
        result["loss"] = actual_loss
    if hooks:
        metrics = StepMetrics(
            step=step,
            batch_ids=tuple(ids),
            **{k: v for k, v in result.items() if k != "semantic_tokens"},
        )
        for hook in hooks:
            hook.on_step_end(context, metrics)
    return result


def save_checkpoint(
    path: Path,
    tower,
    optimizer,
    identity: str,
    step: int,
    per_epoch: int,
    *,
    status: dict | None = None,
    capture_id: str | None = None,
) -> None:
    import torch

    atomic_save(
        path,
        {
            "version": 1,
            "identity": identity,
            "status": status,
            "capture_id": capture_id,
            "step": step,
            "epoch": step // per_epoch,
            "next_update": step % per_epoch,
            "adapter": tower.state_dict(),
            "optimizer": optimizer.state_dict(),
            "cpu_rng": torch.get_rng_state(),
            "gpu_rng": torch.cuda.get_rng_state()
            if torch.cuda.is_available()
            else None,
        },
    )


def restore(
    path: Path, tower, optimizer, identity: str, total: int, per_epoch: int
) -> int:
    import torch

    state = read(path)
    if state["version"] != 1 or state["identity"] != identity:
        raise Failure(
            EXIT_RUNTIME, "데이터, 모델 또는 학습 설정이 체크포인트와 다릅니다."
        )
    step = state["step"]
    if not 0 <= step <= total or divmod(step, per_epoch) != (
        state["epoch"],
        state["next_update"],
    ):
        raise Failure(EXIT_RUNTIME, "체크포인트 위치 오류")

    if isinstance(tower, torch.nn.Module):
        tower.load_state_dict(state["adapter"], strict=True)
    else:
        tower.load_state_dict(state["adapter"])
    load_optimizer_state(optimizer, state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    if state["gpu_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["gpu_rng"])
    return step


def write_json(path, data):
    _atomic_write(path, json.dumps(data, ensure_ascii=False, allow_nan=False))


def _segment(
    context,
    paths,
    per_epoch,
    stop,
    resume,
    writer,
    lengths,
    hooks,
    options,
    *,
    first_segment,
):
    import torch

    backend, config, settings = context.backend, context.config, context.settings
    identity, capture_id = context.identity, context.capture_id
    ck, logging = config.checkpoint, config.logging
    out = Path(config.training.output_dir)
    save_every = ck.save_every_steps
    log_every = logging.every_steps
    sample_every = config.sampling.every_steps
    total = per_epoch * settings.epochs
    torch.manual_seed(settings.seed)
    tower, context.adapter, optimizer = build_model(backend, config, settings, options)
    context.model, context.optimizer = tower, optimizer
    device = str(optimizer.param_groups[0]["params"][0].device)
    cuda = torch.device(device).type == "cuda"
    step = (
        restore(resume, context.adapter, optimizer, identity, total, per_epoch)
        if resume
        else 0
    )
    if step >= stop:
        raise ConfigError("요청한 마지막 step까지 학습된 상태입니다.")
    context.step = step
    if first_segment:
        for hook in hooks:
            hook.on_train_start(context)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    if config.sampling.enabled:
        stop = min(stop, (step // sample_every + 1) * sample_every)
    with ThreadPoolExecutor(max_workers=2) as pool:
        batches = _prefetch(
            pool, paths, settings, lengths, step, stop, per_epoch, with_ids=True
        )
        while step < stop:
            epoch = step // per_epoch
            start = time.monotonic()
            records, ids = next(batches)
            for group in optimizer.param_groups:
                group["lr"] = settings.rate(step, total)
            context.step = step + 1
            for hook in hooks:
                hook.on_step_start(context, step + 1)
            metrics = update(
                tower,
                optimizer,
                records,
                settings,
                config.dataset.max_seq_len,
                device,
                backend=backend,
                verify=False,
                context=context,
                hooks=hooks,
                step=step + 1,
                batch_ids=ids,
            )
            step += 1
            if step % per_epoch == 0:
                for hook in hooks:
                    hook.on_epoch_end(context, epoch + 1)
            sample = config.sampling.enabled and step % sample_every == 0
            save = (
                step == stop
                or sample
                or step % save_every == 0
                or (step % per_epoch == 0 and ck.save_every_epoch)
            )
            if step == 1 or step % log_every == 0 or save:
                if cuda:
                    torch.cuda.synchronize()
                metrics.update(
                    step=step,
                    epoch=epoch + 1,
                    total_steps=total,
                    rows=len(records),
                    seconds=time.monotonic() - start,
                    peak_bytes=torch.cuda.max_memory_allocated() if cuda else 0,
                )
                if logging.jsonl:
                    with (out / "train.jsonl").open("a", encoding="utf-8") as f:
                        f.write(json.dumps(metrics, allow_nan=False) + "\n")
                if writer:
                    for key in (
                        "loss",
                        "gradient_norm",
                        "clip_scale",
                        "lr",
                        "seconds",
                        "peak_bytes",
                    ):
                        writer.add_scalar("train/" + key, metrics[key], step)
                    for n, value in enumerate(metrics["head_loss"], 1):
                        writer.add_scalar(f"loss/q{n}", value, step)
                    if "semantic_loss" in metrics:
                        for key in ("semantic_loss", "codebook_loss"):
                            writer.add_scalar("train/" + key, metrics[key], step)
                components = (
                    f" semantic {metrics['semantic_loss']:.6f}"
                    f" codebook {metrics['codebook_loss']:.6f}"
                    if "semantic_loss" in metrics
                    else ""
                )
                print(
                    f"step {step}/{total} loss {metrics['loss']:.6f}{components}",
                    file=sys.stderr,
                    flush=True,
                )
            if save:
                checkpoint = out / f"step-{step:09d}.pt"
                adapter = out / f"adapter-{step:09d}.safetensors"
                backend.save_adapter(tower, adapter, config)
                status = {
                    "run_id": identity[:16],
                    "step": step,
                    "total_steps": total,
                    "loss": metrics["loss"],
                    "checkpoint": str(checkpoint),
                    "adapter": str(adapter),
                    "complete": step == total,
                }
                if "semantic_loss" in metrics:
                    for key in ("semantic_loss", "codebook_loss"):
                        status[key] = metrics[key]
                # The atomic checkpoint commits the adapter and its matching status.
                save_checkpoint(
                    checkpoint,
                    context.adapter,
                    optimizer,
                    identity,
                    step,
                    per_epoch,
                    status=status,
                    capture_id=capture_id,
                )
                write_json(out / "status.json", status)
            if sample or step == stop:
                return status, sample

    raise AssertionError


def _identity(settings, metadata, data_id):
    policy = asdict(settings)
    if settings.fused:
        del policy["fused"]
    if settings.expert_mode == "dense":
        del policy["expert_mode"]
    for key in ("length_bucketing", "compile_model", "max_padded_tokens"):
        if not policy[key]:
            del policy[key]
    encoded = json.dumps([policy, metadata, data_id], sort_keys=True, allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def train_run(
    backend: ModelBackend,
    config: AppConfig,
    *,
    epochs: int | None = None,
    max_steps: int | None = None,
    dry_run: bool = False,
    non_interactive: bool = False,
    resume_checkpoint: Path | None = None,
    **options,
) -> dict:
    settings = Settings.read(config, epochs)
    if not config.checkpoint.save_optimizer:
        raise ConfigError("학습 재개에는 save_optimizer=true가 필요합니다.")
    if settings.expert_mode != "dense" and config.adapter.target != "joint":
        raise ConfigError("전문가 연산 비교에는 공동 학습 설정이 필요합니다.")
    hooks = build_hooks(config)
    dataset = backend.cached_dataset(config, **options)
    paths, data_id = dataset.paths, dataset.cache_id
    if not paths:
        raise Failure(EXIT_INPUT, "학습할 캐시가 없습니다.", "train", "loop")
    per_epoch = math.ceil(len(paths) / (settings.batch * settings.accumulation))
    total = per_epoch * settings.epochs
    stop = total if max_steps is None else min(positive(max_steps, "max_steps"), total)

    if dry_run:
        return {
            "rows": len(paths),
            "steps_per_epoch": per_epoch,
            "total_steps": total,
            "stop_step": stop,
        }
    import torch

    resume = resume_checkpoint
    out = Path(config.training.output_dir)
    metadata = (
        backend.adapter_metadata(config)
        if hasattr(backend, "adapter_metadata")
        else {"base": dataset.identity, **config.adapter.model_dump()}
    )
    identity = _identity(settings, metadata, data_id)
    if (
        not resume
        and out.exists()
        and any(
            p.name not in {"samples", "resolved-config.toml", "stage-report.json"}
            for p in out.iterdir()
        )
    ):
        raise ConfigError(
            "출력 폴더가 비어 있지 않습니다. resume 또는 새 output_dir를 사용하세요."
        )
    if resume and not resume.is_file():
        raise ConfigError("체크포인트를 찾을 수 없습니다.")
    capture_id = uuid4().hex
    if resume:
        previous = read(resume)
        if previous["identity"] != identity or previous["version"] != 1:
            raise Failure(
                EXIT_RUNTIME, "데이터, 모델 또는 학습 설정이 체크포인트와 다릅니다."
            )
        saved_step = previous["step"]
        capture_id = previous.get("capture_id") or capture_id
        del previous
        if saved_step >= stop:
            raise ConfigError("요청한 마지막 step까지 학습된 상태입니다.")
        if (out / "run.json").is_file() and json.loads((out / "run.json").read_bytes())[
            "run_id"
        ] != identity[:16]:
            raise ConfigError("기존 실행과 다른 output_dir를 사용하세요.")
        if any(int(p.stem[5:]) > saved_step for p in out.glob("step-*.pt")):
            raise ConfigError(
                "이후 체크포인트를 보호하려면 새 output_dir를 사용하세요."
            )

    lengths = None
    if settings.length_bucketing:
        lengths = dataset.lengths or [len(read(p)["frames"]) for p in paths]
    context = TrainContext(
        backend, config, settings, None, None, None, identity, capture_id
    )
    out.mkdir(parents=True, exist_ok=True)
    write_json(
        out / "run.json",
        {
            "run_id": identity[:16],
            "capture_id": capture_id,
            "training": asdict(settings),
            "adapter": metadata,
            "dataset": data_id,
            "rows": len(paths),
            "steps_per_epoch": per_epoch,
            "total_steps": total,
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
        },
    )
    with ExitStack() as stack:
        writer = None
        if config.logging.tensorboard:
            from torch.utils.tensorboard import SummaryWriter

            writer = SummaryWriter(log_dir=str(out / "events"))
            stack.callback(writer.close)

        first_segment = True
        while True:
            status, sample = _segment(
                context,
                paths,
                per_epoch,
                stop,
                resume,
                writer,
                lengths,
                hooks,
                options,
                first_segment=first_segment,
            )
            first_segment = False
            if status["step"] >= stop:
                for hook in hooks:
                    hook.on_train_end(context)
            if sample:
                context.model = context.optimizer = context.adapter = None
                gc.collect()
                torch.cuda.empty_cache()
                backend.sample(
                    config, **{**options, "adapter": Path(status["adapter"])}
                )
            if status["step"] >= stop:
                return status
            resume = Path(status["checkpoint"])
