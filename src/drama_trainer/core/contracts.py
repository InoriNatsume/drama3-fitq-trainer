"""Contracts shared by the engine and model implementations."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from drama_trainer.config import AdapterConfig, AppConfig, OptimizerConfig


@dataclass
class BatchMetrics:
    # Leave tensors on their original device until the optimizer step.
    loss: Any
    frames: int = 0
    semantic_tokens: int = 0
    semantic_loss: Any = None
    codebook_loss: Any = None
    head_loss: Any = None
    batch_ids: tuple[str, ...] = ()


@dataclass
class StepMetrics:
    step: int
    loss: float
    lr: float
    gradient_norm: float
    frames: int = 0
    semantic_loss: float | None = None
    codebook_loss: float | None = None
    head_loss: list[float] = field(default_factory=list)
    batch_ids: tuple[str, ...] = ()
    micro_batch: int = 0
    max_length: int = 0
    padding_rows: int = 0
    clip_scale: float = 1.0


@dataclass
class CachedDataset:
    cache_id: str
    paths: list[Path]
    lengths: list[int] | None = None
    identity: str = ""


@dataclass
class StageResult:
    name: str
    inputs: dict[str, Any] = field(default_factory=dict)
    outputs: dict[str, Any] = field(default_factory=dict)
    device: str | None = None
    kernel: str | None = None
    elapsed_seconds: float = 0.0


class AdapterMethod(Protocol):
    """One adapter instance per training model."""

    def attach(self, model: Any, config: AdapterConfig) -> Any: ...
    def trainable_parameters(self) -> Iterable[Any]: ...
    def state_dict(self) -> dict[str, Any]: ...
    def load_state_dict(self, state: Mapping[str, Any]) -> None: ...
    def metadata(self) -> dict[str, str]: ...
    def merge_info(self) -> Mapping[str, Any]: ...
    def overlay_info(self) -> Mapping[str, Any]: ...


class OptimizerFactory(Protocol):
    def build_optimizer(
        self, parameters: Iterable[Any], config: OptimizerConfig
    ) -> Any: ...
    def lr_for_step(
        self, step: int, total_steps: int, config: OptimizerConfig
    ) -> float: ...


class TrainHook(Protocol):
    def on_train_start(self, context: Any) -> None: ...
    def on_step_start(self, context: Any, step: int) -> None: ...
    def modify_loss(self, context: Any, batch: BatchMetrics) -> Any: ...
    def on_before_step(self, context: Any, step: int) -> None: ...
    def on_step_end(self, context: Any, metrics: StepMetrics) -> None: ...
    def on_epoch_end(self, context: Any, epoch: int) -> None: ...
    def on_train_end(self, context: Any) -> None: ...


class ModelBackend(Protocol):
    name: str

    def doctor(self, config: AppConfig, **options: Any) -> StageResult: ...
    def validate_dataset(self, config: AppConfig, **options: Any) -> StageResult: ...
    def build_cache(self, config: AppConfig, **options: Any) -> StageResult: ...
    def verify(self, config: AppConfig, **options: Any) -> StageResult: ...
    def cached_dataset(self, config: AppConfig, **options: Any) -> CachedDataset: ...
    def build_training_model(
        self, config: AppConfig, adapter: AdapterMethod, **options: Any
    ) -> Any: ...
    def prepare_model(self, model: Any, config: AppConfig) -> Any: ...
    def collate_batch(
        self,
        records: Sequence[dict[str, Any]],
        model: Any,
        device: str,
        *,
        verify: bool = True,
    ) -> Any: ...
    def compute_batch_loss(
        self,
        model: Any,
        batch: Any,
        *,
        frames: int,
        semantic_tokens: int,
        profile: Any = None,
    ) -> BatchMetrics: ...
    def save_adapter(
        self, model: Any, path: Path, config: AppConfig, **options: Any
    ) -> None: ...
    def load_adapter(
        self, model: Any, path: Path, config: AppConfig, **options: Any
    ) -> None: ...
    def sample(self, config: AppConfig, **options: Any) -> StageResult: ...
    def export(self, config: AppConfig, **options: Any) -> StageResult: ...
    def benchmark_context(self, config: AppConfig, **options: Any) -> Any: ...
