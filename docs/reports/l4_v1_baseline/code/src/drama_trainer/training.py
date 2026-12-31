"""Audio Tower and optional backbone suffix fine-tuning with FP32 LoRA."""

import gc
import json
import math
import random
import sys
import time
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from .cache import batch, cached_rows
from .config import ConfigError
from .joint import JointModel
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
            train.get("gradient_checkpointing", True),
            train.get("muon_adjust_lr_fn"),
        )
        if (
            s.lr <= 0
            or s.clip <= 0
            or s.minimum > 1
            or s.optimizer not in ("adamw", "muon")
            or s.scheduler not in ("cosine", "constant")
            or type(s.checkpointing) is not bool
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
            return torch.optim.AdamW(parameters, lr=self.lr, weight_decay=self.decay)
        cls = getattr(torch.optim, "Muon", None)
        if cls is None:
            raise Failure(3, "이 PyTorch에는 Muon이 없습니다.")
        kwargs = {} if self.muon_adjust is None else {"adjust_lr_fn": self.muon_adjust}
        return cls(parameters, lr=self.lr, weight_decay=self.decay, **kwargs)


def read(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def order_for(epoch: int, count: int, seed: int) -> list[int]:
    order = list(range(count))
    random.Random(seed + epoch).shuffle(order)
    return order


def update(
    tower,
    optimizer,
    records: list[dict],
    settings: Settings,
    limit: int,
    device: str,
    capture=None,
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
    for i in range(0, len(records), settings.batch):
        inputs = batch(
            records[i : i + settings.batch],
            tower.cfg,
            limit,
            device,
            split_layer=tower.split_layer if joint else 40,
        )
        if joint:
            semantic, losses = tower(*inputs)
            sem_sum += semantic.detach()
            loss = semantic / semantic_tokens + losses.sum() / (frames * len(sums))
        else:
            losses = tower(*inputs)
            loss = losses.sum() / (frames * len(sums))
        if not torch.isfinite(loss):
            raise Failure(6, "유한하지 않은 손실값")
        loss.backward()
        sums += losses.detach()
    if any(p.grad is None for p in tower.parameters()):
        raise Failure(6, "연결되지 않은 LoRA 계수가 있습니다.")
    if capture is not None:
        if not torch.stack(
            [torch.isfinite(p.grad).all() for p in tower.parameters()]
        ).all():
            raise Failure(6, "저장할 gradient에 비정상값이 있습니다.")
        capture(tower, optimizer)
    norm = torch.nn.utils.clip_grad_norm_(tower.parameters(), settings.clip)
    if not torch.isfinite(norm):
        raise Failure(6, "유한하지 않은 gradient")
    optimizer.step()
    if not torch.stack(
        [torch.isfinite(p.detach()).all() for p in tower.parameters()]
    ).all():
        raise Failure(6, "갱신된 LoRA 파라미터에 비정상값이 있습니다.")
    stats = sums / frames
    result = {
        "loss": stats.mean().item(),
        "head_loss": stats.tolist(),
        "frames": frames,
        "gradient_norm": norm.item(),
        "clip_scale": min(1.0, settings.clip / (norm.item() + 1e-6)),
        "lr": optimizer.param_groups[0]["lr"],
    }
    if joint:
        semantic_loss = (sem_sum / semantic_tokens).item()
        result.update(
            semantic_tokens=semantic_tokens,
            semantic_loss=semantic_loss,
            codebook_loss=result["loss"],
            loss=semantic_loss + result["loss"],
        )
    return result


def save_checkpoint(
    path: Path, tower, optimizer, identity: str, step: int, per_epoch: int
) -> None:
    with atomic(path) as tmp:
        torch.save(
            {
                "version": 1,
                "identity": identity,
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


def _segment(run, settings, paths, identity, per_epoch, stop, resume, writer):
    sec = run.config.sections
    ck = sec.get("checkpoint", {})
    logging = sec.get("logging", {})
    sampling = sec.get("sampling", {})
    capture = sec.get("gradient_capture", {})
    out = run.config.output_dir
    save_every = positive(ck.get("save_every_steps", 500), "save_every_steps")
    log_every = positive(logging.get("every_steps", 10), "every_steps")
    sample_every = positive(sampling.get("every_steps", 500), "sampling.every_steps")
    total = per_epoch * settings.epochs
    torch.manual_seed(settings.seed)
    tower = run.model("cuda").train()
    optimizer = settings.build_optimizer(tower.parameters())
    step = (
        restore(resume, tower, optimizer, identity, total, per_epoch) if resume else 0
    )
    if step >= stop:
        raise ConfigError("요청한 마지막 step까지 학습된 상태입니다.")
    torch.cuda.reset_peak_memory_stats()
    effective = settings.batch * settings.accumulation
    epoch = -1
    while step < stop:
        current, offset = divmod(step, per_epoch)
        if current != epoch:
            epoch = current
            order = order_for(epoch, len(paths), settings.seed)
        indices = order[offset * effective : (offset + 1) * effective]
        start = time.monotonic()
        for group in optimizer.param_groups:
            group["lr"] = settings.rate(step, total)
        records = [read(paths[i]) for i in indices]
        metrics = update(
            tower,
            optimizer,
            records,
            settings,
            run.limit,
            "cuda",
            gradient_writer(capture, step + 1, identity, settings.clip),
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
                rows=len(indices),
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
            save_checkpoint(checkpoint, tower, optimizer, identity, step, per_epoch)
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
    identity = signature([asdict(settings), run.adapter_metadata(), data_id])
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
    if resume:
        previous = read(resume)
        if previous["identity"] != identity or previous["version"] != 1:
            raise Failure(5, "데이터, 모델 또는 학습 설정이 체크포인트와 다릅니다.")
        saved_step = previous["step"]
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
    out.mkdir(parents=True, exist_ok=True)
    write_json(
        out / "run.json",
        {
            "run_id": identity[:16],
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
                run, settings, paths, identity, per_epoch, stop, resume, writer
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
    paths, _ = cached_rows(run, 1)
    record = read(paths[0])
    if "reference" not in record:
        raise Failure(4, "첫 발화 비교용 캐시가 필요합니다.")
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
        ref = record["reference"].cuda()
        diff = original - ref
        metrics = {
            "max_abs": diff.abs().amax((0, 2)).tolist(),
            "relative_l2": (diff.norm() / ref.norm().clamp_min(1e-12)).item(),
            "kl": F.kl_div(original.log_softmax(-1), ref.softmax(-1), reduction="none")
            .sum(-1)
            .mean(0)
            .tolist(),
            "top1": (original.argmax(-1) == ref.argmax(-1)).float().mean(0).tolist(),
        }
        if not torch.isfinite(diff).all():
            raise Failure(6, "비교 점수에 비정상값이 있습니다.")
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
