"""Backend-independent training interfaces."""

from . import registry
from .adapters import LoraAdapterMethod
from .benchmark import Profiler, benchmark_run, compare_updates, replay_run, span
from .hooks import BaseTrainHook, GradientCaptureHook, build_hooks
from .loop import Settings, train_run, update
from .optimizers import AdamWFactory, MuonFactory
from .pipeline import STAGE_ORDER, run_pipeline, stage_fingerprint


def register_builtins() -> None:
    if "lora" not in registry.list_adapters():
        registry.register_adapter("lora", LoraAdapterMethod())
    if "adamw" not in registry.list_optimizers():
        registry.register_optimizer("adamw", AdamWFactory())
    if "muon" not in registry.list_optimizers():
        registry.register_optimizer("muon", MuonFactory())
    if "gradient_capture" not in registry.list_hooks():
        registry.register_hook("gradient_capture", GradientCaptureHook())


register_builtins()

__all__ = [
    "STAGE_ORDER",
    "AdamWFactory",
    "BaseTrainHook",
    "GradientCaptureHook",
    "LoraAdapterMethod",
    "MuonFactory",
    "Profiler",
    "Settings",
    "benchmark_run",
    "build_hooks",
    "compare_updates",
    "register_builtins",
    "replay_run",
    "run_pipeline",
    "span",
    "stage_fingerprint",
    "train_run",
    "update",
]
