"""Compare teacher-forced predictions with the native engine, one head at a time."""

import math

import torch
from torch.nn import functional as F

from .runtime import Failure, numeric


def compare_scores(pred, ref, name: str, limits: dict) -> dict:
    semantic = name.endswith("semantic")
    if (
        pred.shape != ref.shape
        or pred.ndim != (2 if semantic else 3)
        or (not semantic and pred.shape[1] != 9)
        or not pred.numel()
    ):
        raise Failure(6, f"{name} 원본 엔진 출력 차원 오류")
    a, b = pred.detach().float().cpu(), ref.detach().float().cpu()
    delta = a - b
    if not torch.isfinite(delta).all():
        raise Failure(6, f"{name} 원본 엔진 출력의 차이가 유한하지 않습니다.")
    # Provisional regression limits, not perceptual quality targets.
    group = "semantic" if semantic else "codebook"
    max_l2 = numeric(
        limits.get(group + "_max_l2", 0.05 if semantic else 0.025), group + "_max_l2"
    )
    max_kl = numeric(
        limits.get(group + "_max_kl", 0.05 if semantic else 0.02), group + "_max_kl"
    )
    kl = F.kl_div(a.log_softmax(-1), b.softmax(-1), reduction="none").sum(-1)
    hits = (a.argmax(-1) == b.argmax(-1)).float()
    report = {
        "relative_l2": (delta.norm() / b.norm().clamp_min(1e-12)).item(),
        "kl": kl.mean().item(),
        "top1": hits.mean().item(),
        "max_abs": delta.abs().max().item(),
    }
    heads = (
        [report]
        if semantic
        else [
            {
                "relative_l2": (
                    delta[:, i].norm() / b[:, i].norm().clamp_min(1e-12)
                ).item(),
                "kl": kl[:, i].mean().item(),
                "top1": hits[:, i].mean().item(),
                "max_abs": delta[:, i].abs().max().item(),
            }
            for i in range(9)
        ]
    )
    for index, metrics in enumerate(heads, 1):
        l2, divergence = metrics["relative_l2"], metrics["kl"]
        if not (math.isfinite(divergence) and l2 <= max_l2 and divergence <= max_kl):
            head = "q0+EOS" if semantic else f"q{index}"
            raise Failure(
                6,
                f"{name} {head} 오차 초과 (relative L2 {l2:.6g}/{max_l2}, KL {divergence:.6g}/{max_kl})",
            )
    if not semantic:
        report["per_codebook"] = heads
    return report
