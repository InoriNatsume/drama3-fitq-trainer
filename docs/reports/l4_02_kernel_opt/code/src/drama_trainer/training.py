"""Audio Tower and optional backbone suffix fine-tuning with FP32 LoRA."""

import gc
import inspect
import json
import math
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import torch

from .cache import batch, cached_rows, comparison_record
from .config import ConfigError, expert_mode, training_flag
from .joint import JointModel
from .parity import compare_scores
from .profiling import span
from .runtime import Failure, Run, atomic, numeric, positive, signature, write_json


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

    @classmethod
    def read(cls, train: dict, epochs: int | None) -> "Settings":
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
        )
        if (
            s.lr <= 0
            or s.clip <= 0
            or s.minimum > 1
            or s.optimizer not in ("adamw", "muon")
            or s.scheduler not in ("cosine", "constant")
            or s.muon_adjust not in (None, "match_rms_adamw", "original")
        ):
            raise ConfigError("학습 설정의 범위 또는 종류를 확인하세요.")
        return s

    def rate(self, step: int, total: int) -> float:
        # step counts completed updates. Recomputable at any checkpoint boundary.
        if step < self.warmup:
            return self.lr * (step + 1) / self.warmup
        if self.scheduler == "constant":
            return self.lr
        progress = (step - self.warmup) / max(1, total - self.warmup)
        return self.lr * (
            self.minimum + (1 - self.minimum) * 0.5 * (1 + math.cos(math.pi * progress))
        )

    def build_optimizer(self, parameters):
        if self.optimizer == "adamw":
            params = list(parameters)
            options = {}
            if (
                params
                and all(p.is_cuda and p.is_floating_point() for p in params)
                and "fused" in inspect.signature(torch.optim.AdamW).parameters
            ):
                options["fused"] = True
            return torch.optim.AdamW(
                params, lr=self.lr, weight_decay=self.decay, **options
            )
        cls = getattr(torch.optim, "Muon", None)
        if cls is None:
            raise Failure(3, "이 PyTorch에는 Muon이 없습니다.")
        kwargs = {} if self.muon_adjust is None else {"adjust_lr_fn": self.muon_adjust}
        return cls(parameters, lr=self.lr, weight_decay=self.decay, **kwargs)


def read(path: Path) -> dict:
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


def _prefetch(pool, paths, settings, lengths, start, stop, per_epoch):
    """Queue only the next update. Resolve futures in dataset order."""
    effective = settings.batch * settings.accumulation
    pending = []
    for step in range(start, stop):
        epoch, offset = divmod(step, per_epoch)
        if step == start or offset == 0:
            order = epoch_order(settings, epoch, len(paths), lengths)
        indices = order[offset * effective : (offset + 1) * effective]
        ready = [future.result() for future in pending]
        pending = [pool.submit(read, paths[i]) for i in indices]
        if ready:
            yield ready
    if pending:
        yield [future.result() for future in pending]


def prepare_model(model, settings: Settings):
    """Compile bound callables in place, leaving adapter paths and MoE dispatch intact."""
    audio = model.tower if isinstance(model, JointModel) else model
    audio.checkpointing = settings.checkpointing
    if isinstance(model, JointModel):
        model.backbone.checkpointing = settings.checkpointing
    if settings.compile_model:
        if not callable(getattr(torch, "compile", None)):
            raise Failure(3, "이 PyTorch에는 torch.compile이 없습니다.")
        for block in audio.blocks:
            block.forward = torch.compile(block.forward, dynamic=True)
        if isinstance(model, JointModel):
            for layer in model.backbone.layers.values():
                if not layer.linear:
                    layer._full_attention = torch.compile(
                        layer._full_attention, dynamic=True
                    )
    return model.train()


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


def _all_finite(tensors) -> torch.Tensor:
    with torch.no_grad():
        norms = torch._foreach_norm(tensors, math.inf)
        return torch.isfinite(torch.stack(norms)).all()


def update(
    tower,
    optimizer,
    records: list[dict],
    settings: Settings,
    limit: int,
    device: str,
    capture=None,
    *,
    profile=None,
    verify: bool = True,
) -> dict:
    optimizer.zero_grad(set_to_none=True)
    frames = sum(len(r["frames"]) - 1 - r["prompt"] for r in records)
    if frames < 1:
        raise Failure(4, "학습할 음성 프레임이 없습니다.")
    joint = isinstance(tower, JointModel)
    sums = torch.zeros(tower.cfg.num_codebooks - 1, device=device)
    sem_sum = torch.zeros((), device=device)
    # Include one EOS per utterance for q0. Residual targets never include EOS.
    semantic_tokens = frames + len(records)
    # Weight each true target equally, including uneven microbatches and the last group.
    row_lengths = [len(r["frames"]) for r in records]
    size, padding = batch_layout(settings, row_lengths)
    for i in range(0, len(records), size):
        chunk = records[i : i + size]
        inputs = batch(
            chunk,
            tower.cfg,
            limit,
            device,
            split_layer=tower.split_layer if joint else 40,
            verify=verify,
        )
        if profile is not None:
            profile.start_chunk(row_lengths[i : i + size])
        with span(profile, "forward"):
            output = (
                tower(*inputs) if profile is None else tower(*inputs, profile=profile)
            )
            if joint:
                semantic, losses = output
                sem_sum += semantic.detach()
                loss = semantic / semantic_tokens + losses.sum() / (frames * len(sums))
            else:
                losses = output
                loss = losses.sum() / (frames * len(sums))
        with span(profile, "backward"):
            loss.backward()
        sums += losses.detach()
    params = list(tower.parameters())
    if any(p.grad is None for p in params):
        raise Failure(6, "연결되지 않은 LoRA 계수가 있습니다.")
    if capture is not None:
        if not _all_finite([sums, sem_sum, *(p.grad for p in params)]):
            raise Failure(6, "저장할 gradient에 비정상값이 있습니다.")
        capture(tower, optimizer)
    norm = torch.nn.utils.clip_grad_norm_(params, settings.clip)
    stats = sums / frames
    # Read the entire step once before committing an optimizer update.
    summary = torch.stack((norm, stats.mean(), sem_sum / semantic_tokens))
    grad_norm, codebook_loss, semantic_loss, *head_loss = torch.cat(
        (summary, stats)
    ).tolist()
    if not math.isfinite(codebook_loss + semantic_loss) or not all(
        map(math.isfinite, head_loss)
    ):
        raise Failure(6, "유한하지 않은 손실값")
    if not math.isfinite(grad_norm):
        raise Failure(6, "유한하지 않은 gradient")
    with span(profile, "optimizer"):
        optimizer.step()
    if not _all_finite(params):
        raise Failure(6, "갱신된 LoRA 파라미터에 비정상값이 있습니다.")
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
    with atomic(path) as tmp:
        torch.save(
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
                "gpu_rng": torch.cuda.get_rng_state(),
            },
            tmp,
        )


def restore(
    path: Path, tower, optimizer, identity: str, total: int, per_epoch: int
) -> int:
    state = read(path)
    if state["version"] != 1 or state["identity"] != identity:
        raise Failure(5, "데이터, 모델 또는 학습 설정이 체크포인트와 다릅니다.")
    step = state["step"]
    if not 0 <= step <= total or divmod(step, per_epoch) != (
        state["epoch"],
        state["next_update"],
    ):
        raise Failure(5, "체크포인트 위치 오류")
    tower.load_state_dict(state["adapter"], strict=True)
    # Legacy AdamW groups store fused=None. Set this before loading so the
    # optimizer places the saved step tensors on the right device too.
    if isinstance(optimizer, torch.optim.AdamW) and optimizer.defaults.get("fused"):
        for group in state["optimizer"]["param_groups"]:
            group.update(fused=True, foreach=None)
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["gpu_rng"])
    return step


def gradient_writer(section: dict, step: int, identity: str, clip: float):
    if not section.get("enabled"):
        return None
    if (
        section.get("upload")
        or section.get("stage", "after_accumulation_before_clip")
        != "after_accumulation_before_clip"
        or section.get("dtype", "fp32") != "fp32"
    ):
        raise ConfigError("gradient_capture 설정 오류")
    for first, last in section["windows"]:
        if first <= step <= last:

            def write(tower, optimizer, first=first):
                data = {
                    "step": step,
                    "optimizer_name": type(optimizer).__name__.lower(),
                    "identity": identity,
                    "capture_id": section.get("capture_id"),
                    "max_grad_norm": clip,
                    "lr": optimizer.param_groups[0]["lr"],
                    "gradients": {
                        k: p.grad.detach().cpu() for k, p in tower.named_parameters()
                    },
                }
                if step == first:
                    data.update(
                        adapter=tower.state_dict(), optimizer=optimizer.state_dict()
                    )
                with atomic(Path(section["dir"]) / f"grad-{step:09d}.pt") as tmp:
                    torch.save(data, tmp)

            return write
    return None


def _segment(
    run,
    settings,
    paths,
    identity,
    per_epoch,
    stop,
    resume,
    writer,
    capture_id,
    lengths=None,
):
    sec = run.config.sections
    ck = sec.get("checkpoint", {})
    logging = sec.get("logging", {})
    sampling = sec.get("sampling", {})
    capture = dict(sec.get("gradient_capture", {}), capture_id=capture_id)
    out = run.config.output_dir
    save_every = positive(ck.get("save_every_steps", 500), "save_every_steps")
    log_every = positive(logging.get("every_steps", 10), "every_steps")
    sample_every = positive(sampling.get("every_steps", 500), "sampling.every_steps")
    total = per_epoch * settings.epochs
    torch.manual_seed(settings.seed)
    tower = prepare_model(run.model("cuda"), settings)
    optimizer = settings.build_optimizer(tower.parameters())
    step = (
        restore(resume, tower, optimizer, identity, total, per_epoch) if resume else 0
    )
    if step >= stop:
        raise ConfigError("요청한 마지막 step까지 학습된 상태입니다.")
    torch.cuda.reset_peak_memory_stats()
    if sampling.get("enabled", False):
        stop = min(stop, (step // sample_every + 1) * sample_every)
    with ThreadPoolExecutor(max_workers=2) as pool:
        batches = _prefetch(pool, paths, settings, lengths, step, stop, per_epoch)
        while step < stop:
            epoch = step // per_epoch
            start = time.monotonic()
            records = next(batches)
            for group in optimizer.param_groups:
                group["lr"] = settings.rate(step, total)
            metrics = update(
                tower,
                optimizer,
                records,
                settings,
                run.limit,
                "cuda",
                gradient_writer(capture, step + 1, identity, settings.clip),
                verify=False,
            )
            step += 1
            sample = sampling.get("enabled", False) and step % sample_every == 0
            save = (
                step == stop
                or sample
                or step % save_every == 0
                or (step % per_epoch == 0 and ck.get("save_every_epoch", True))
            )
            if step == 1 or step % log_every == 0 or save:
                torch.cuda.synchronize()
                metrics.update(
                    step=step,
                    epoch=epoch + 1,
                    total_steps=total,
                    rows=len(records),
                    seconds=time.monotonic() - start,
                    peak_bytes=torch.cuda.max_memory_allocated(),
                )
                if logging.get("jsonl", True):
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
                run.save_adapter(tower, adapter)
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
                    tower,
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


def train(
    run: Run, *, epochs=None, max_steps=None, resume: Path | None = None, dry_run=False
) -> dict:
    sec = run.config.sections
    settings = Settings.read(sec.get("training", {}), epochs)
    if not sec.get("checkpoint", {}).get("save_optimizer", True):
        raise ConfigError("학습 재개에는 save_optimizer=true가 필요합니다.")
    paths, data_id = cached_rows(run)
    per_epoch = math.ceil(len(paths) / (settings.batch * settings.accumulation))
    total = per_epoch * settings.epochs
    stop = total if max_steps is None else min(positive(max_steps, "max_steps"), total)
    policy = asdict(settings)
    if settings.expert_mode == "dense":
        del policy["expert_mode"]
    elif run.split_layer != 32:
        raise ConfigError("전문가 연산 비교에는 공동 학습 설정이 필요합니다.")
    if not settings.max_padded_tokens:
        del policy["max_padded_tokens"]  # Preserve pre-limit checkpoint identities.
    for key in ("length_bucketing", "compile_model"):
        if not policy[key]:
            del policy[key]
    identity = signature([policy, run.adapter_metadata(), data_id])
    if dry_run:
        return {
            "rows": len(paths),
            "steps_per_epoch": per_epoch,
            "total_steps": total,
            "stop_step": stop,
        }
    out = run.config.output_dir
    if not resume and out.exists() and any(p.name != "samples" for p in out.iterdir()):
        raise ConfigError(
            "출력 폴더가 비어 있지 않습니다. resume 또는 새 output_dir를 사용하세요."
        )
    if resume and not resume.is_file():
        raise ConfigError("체크포인트를 찾을 수 없습니다.")
    capture_id = uuid4().hex
    if resume:
        previous = read(resume)
        if previous["identity"] != identity or previous["version"] != 1:
            raise Failure(5, "데이터, 모델 또는 학습 설정이 체크포인트와 다릅니다.")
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
    lengths = (
        [len(read(p)["frames"]) for p in paths] if settings.length_bucketing else None
    )
    out.mkdir(parents=True, exist_ok=True)
    write_json(
        out / "run.json",
        {
            "run_id": identity[:16],
            "capture_id": capture_id,
            "training": asdict(settings),
            "adapter": run.adapter_metadata(),
            "dataset": data_id,
            "rows": len(paths),
            "steps_per_epoch": per_epoch,
            "total_steps": total,
            "gpu": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
        },
    )
    with ExitStack() as stack:
        writer = None
        if sec.get("logging", {}).get("tensorboard", True):
            from torch.utils.tensorboard import SummaryWriter

            writer = SummaryWriter(log_dir=str(out / "events"))
            stack.callback(writer.close)
        while True:
            status, sample = _segment(
                run,
                settings,
                paths,
                identity,
                per_epoch,
                stop,
                resume,
                writer,
                capture_id,
                lengths,
            )
            if sample:
                from .sampling import synthesize

                gc.collect()
                torch.cuda.empty_cache()
                synthesize(run, Path(status["adapter"]))
            if status["step"] >= stop:
                return status
            resume = Path(status["checkpoint"])


def verify(run: Run) -> dict:
    if run.split_layer == 32:
        from .joint_verify import verify_joint

        return verify_joint(run)
    record = comparison_record(run)
    torch.manual_seed(42)
    tower = run.tower("cuda").eval()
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
    stats = update(tower.train(), optimizer, [record], settings, run.limit, "cuda")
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
