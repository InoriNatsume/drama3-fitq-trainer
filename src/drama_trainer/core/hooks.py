"""Lifecycle callbacks. Capture windows use one-based, inclusive step numbers."""

import os
from copy import copy
from pathlib import Path
from tempfile import NamedTemporaryFile

from drama_trainer.config import AppConfig, ConfigError, GradientCaptureConfig

from .contracts import BatchMetrics, StepMetrics, TrainHook
from .registry import get_hook


def atomic_save(path: Path, data: dict) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        torch.save(data, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


class BaseTrainHook:
    def on_train_start(self, context) -> None:
        pass

    def on_step_start(self, context, step: int) -> None:
        pass

    def modify_loss(self, context, batch: BatchMetrics):
        return batch.loss

    def on_before_step(self, context, step: int) -> None:
        pass

    def on_step_end(self, context, metrics: StepMetrics) -> None:
        pass

    def on_epoch_end(self, context, epoch: int) -> None:
        pass

    def on_train_end(self, context) -> None:
        pass


class GradientCaptureHook(BaseTrainHook):
    def __init__(self, config: GradientCaptureConfig | None = None):
        self.config = config or GradientCaptureConfig()
        if self.config.enabled and (
            self.config.upload
            or self.config.dtype != "fp32"
            or self.config.stage != "after_accumulation_before_clip"
        ):
            raise ConfigError("gradient_capture 설정 오류")

    def window_start(self, step: int) -> int | None:
        if self.config.enabled:
            for first, last in self.config.windows:
                if first <= step <= last:
                    return first
        return None

    def on_before_step(self, context, step: int) -> None:
        first = self.window_start(step)
        if first is None:
            return
        optimizer = context.optimizer
        data = {
            "step": step,
            "optimizer_name": type(optimizer).__name__.lower(),
            "identity": context.identity,
            "capture_id": context.capture_id,
            "max_grad_norm": context.settings.clip,
            "lr": optimizer.param_groups[0]["lr"],
            "gradients": {
                k: p.grad.detach().cpu()
                for k, p in context.model.named_parameters()
                if p.requires_grad
            },
        }
        if step == first:
            data.update(
                adapter=context.adapter.state_dict(), optimizer=optimizer.state_dict()
            )
        atomic_save(Path(self.config.dir) / f"grad-{step:09d}.pt", data)


def build_hooks(config: AppConfig) -> list[TrainHook]:
    entries = config.hooks
    if isinstance(entries, dict):
        entries = [
            {
                "type": name,
                **(values if isinstance(values, dict) else {"enabled": values}),
            }
            for name, values in entries.items()
        ]
    if config.gradient_capture and config.gradient_capture.enabled:
        entries = [{"type": "gradient_capture"}, *entries]
    hooks = []
    for entry in entries:
        options = dict(entry)
        name = options.pop("type", options.pop("name", ""))
        if not options.pop("enabled", True):
            continue
        hook = get_hook(name)
        if isinstance(hook, GradientCaptureHook):
            section = config.gradient_capture or GradientCaptureConfig()
            hook = GradientCaptureHook(
                GradientCaptureConfig.model_validate(
                    {**section.model_dump(), "enabled": True, **options}
                )
            )
            if any(isinstance(h, GradientCaptureHook) for h in hooks):
                raise ConfigError("gradient_capture 중복 설정")
        elif options:
            hook = copy(hook)
            for key, value in options.items():
                if key.startswith("_") or callable(getattr(hook, key, None)):
                    raise ConfigError("hook 설정 오류")
                setattr(hook, key, value)
        hooks.append(hook)
    return hooks
