"""Optimizer construction, update-indexed schedules and checkpoint migration."""

import inspect
import math

from drama_trainer.config import EXIT_ENV, Failure, OptimizerConfig


class _Schedule:
    def lr_for_step(
        self, step: int, total_steps: int, config: OptimizerConfig
    ) -> float:
        # step counts completed updates, including those restored from disk.
        lr, warmup = config.learning_rate, config.warmup_steps
        if step < warmup:
            return lr * (step + 1) / warmup
        if config.scheduler == "constant":
            return lr
        progress = (step - warmup) / max(1, total_steps - warmup)
        minimum = config.min_lr_ratio
        return lr * (minimum + (1 - minimum) * 0.5 * (1 + math.cos(math.pi * progress)))


class AdamWFactory(_Schedule):
    def build_optimizer(self, parameters, config: OptimizerConfig):
        import torch

        params = list(parameters)
        options = {}
        if (
            config.fused
            and params
            and all(p.is_cuda and p.is_floating_point() for p in params)
            and "fused" in inspect.signature(torch.optim.AdamW).parameters
        ):
            options["fused"] = True
        return torch.optim.AdamW(
            params, lr=config.learning_rate, weight_decay=config.weight_decay, **options
        )


class MuonFactory(_Schedule):
    def build_optimizer(self, parameters, config: OptimizerConfig):
        import torch

        cls = getattr(torch.optim, "Muon", None)
        if cls is None:
            raise Failure(
                EXIT_ENV, "이 PyTorch에는 Muon이 없습니다.", component="optimizer"
            )
        options = {}
        if config.muon_adjust_lr_fn is not None:
            options["adjust_lr_fn"] = config.muon_adjust_lr_fn
        return cls(
            parameters,
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            **options,
        )


def load_optimizer_state(optimizer, state):
    import torch

    # Set the group flags BEFORE load_state_dict places AdamW step tensors.
    if isinstance(optimizer, torch.optim.AdamW):
        for group in state["param_groups"]:
            if optimizer.defaults.get("fused"):
                group.update(fused=True, foreach=None)
            elif group.get("fused"):
                group.update(fused=False, foreach=None)
    optimizer.load_state_dict(state)
