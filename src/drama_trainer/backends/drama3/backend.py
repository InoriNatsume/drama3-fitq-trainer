"""Bind the Drama 3 runtime to the engine without importing GPU dependencies at startup."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from drama_trainer.config import (
    EXIT_ENV,
    EXIT_INPUT,
    AppConfig,
    Config,
    ConfigError,
    Dataset,
    Failure,
)
from drama_trainer.core import registry
from drama_trainer.core.contracts import (
    AdapterMethod,
    BatchMetrics,
    CachedDataset,
    ModelBackend,
    StageResult,
)

from .data.dataset import validate
from .say_a.doctor import diagnose


def to_legacy_config(config: AppConfig) -> Config:
    sections = config.model_dump(
        include={
            "model",
            "dataset",
            "cache",
            "verification",
            "logging",
            "checkpoint",
            "sampling",
            "gradient_capture",
        },
        exclude_none=True,
    )
    sections["lora"] = config.adapter.model_dump(exclude={"type"})
    sections["training"] = {
        **config.training.model_dump(),
        **config.kernel.model_dump(),
        **config.optimizer.model_dump(exclude={"type"}, exclude_none=True),
        "optimizer": config.optimizer.type,
    }
    data = config.dataset
    return Config(
        dataset=Dataset(
            audio_dir=Path(data.audio_dir),
            metadata=Path(data.metadata),
            audio_column=data.audio_column,
            text_column=data.text_column,
        ),
        model_dir=Path(config.model.cache_dir),
        cache_dir=Path(config.cache.dir),
        output_dir=Path(config.training.output_dir),
        sections=sections,
    )


def _open(config: AppConfig, options: dict):
    from .say_a.runtime import Run

    return Run.open(
        to_legacy_config(config), Path(options.get("bridge") or "build/drama_bridge")
    )


def _adapter_path(out: Path, options: dict) -> Path:
    adapter = options.get("adapter") or options.get("adapter_path")
    if options.get("step") is not None:
        adapter = out / f"adapter-{options['step']:09d}.safetensors"
    if adapter is None:
        # The step file commits its matching adapter. Ignore incomplete writes.
        checkpoint = max(out.glob("step-[0-9]*.pt"), default=None)
        if checkpoint:
            adapter = out / f"adapter-{checkpoint.stem[5:]}.safetensors"
        elif not (out / "run.json").exists():
            adapter = max(out.glob("adapter-*.safetensors"), default=None)
    if not adapter or not Path(adapter).is_file():
        raise ConfigError("저장된 어댑터가 없습니다.")
    return Path(adapter)


class Drama3Backend(ModelBackend):
    name = "drama3"
    _training_run = None

    def doctor(self, config: AppConfig, **options: Any) -> StageResult:
        report, resources, inputs = diagnose(to_legacy_config(config))
        if resources or inputs:
            raise Failure(
                EXIT_ENV if resources else EXIT_INPUT,
                ", ".join(resources + inputs),
                "doctor",
                "say_a.doctor",
            )
        report.update(resource_errors=resources, input_errors=inputs)
        return StageResult("doctor", outputs=report, device="cuda")

    def validate_dataset(self, config: AppConfig, **options: Any) -> StageResult:
        result = validate(to_legacy_config(config).dataset, limit=options.get("limit"))
        if result.issues:
            issue = result.issues[0]
            raise Failure(
                EXIT_INPUT,
                f"데이터 오류 {issue.get('line', '-')}행 {issue['reason']}",
                "validate",
                "dataset",
            )
        return StageResult(
            "validate",
            inputs={"metadata": config.dataset.metadata},
            outputs=result.report(),
        )

    def build_cache(self, config: AppConfig, **options: Any) -> StageResult:
        from .data.cache import cache, cache_device
        from .say_a.runtime import positive

        run = _open(config, options)
        limit = options.get("limit")
        source = options.get("codec_from_bridge")
        stats = cache(
            run,
            None if limit is None else positive(limit, "limit"),
            codec_from_bridge=Path(source) if source else None,
        )
        return StageResult(
            "cache",
            inputs={"metadata": config.dataset.metadata},
            outputs=stats,
            device=cache_device(run),
        )

    def verify(self, config: AppConfig, **options: Any) -> StageResult:
        from .say_a.joint_verify import verify_joint, verify_tower

        run = _open(config, options)
        verify = verify_joint if run.split_layer == 32 else verify_tower
        return StageResult(
            "verify",
            inputs={"cache": config.cache.dir},
            outputs=verify(run, backend=self),
            device="cuda",
            kernel=config.kernel.expert_mode,
        )

    def cached_dataset(self, config: AppConfig, **options: Any) -> CachedDataset:
        from .data.cache import cached_rows

        run = _open(config, options)
        paths, cache_id = cached_rows(run, options.get("limit"))
        lengths = None
        if config.training.length_bucketing or options.get("lengths"):
            from drama_trainer.core.loop import read

            lengths = [len(read(path)["frames"]) for path in paths]
        # Reuse the validated manifest and shard hashes for this training run.
        self._training_run = run
        return CachedDataset(cache_id, paths, lengths, run.identity)

    def adapter_metadata(self, config: AppConfig) -> dict[str, str]:
        run = self._training_run
        if run is None or run.config != to_legacy_config(config):
            run = _open(config, {})
        return run.adapter_metadata()

    def build_training_model(
        self, config: AppConfig, adapter: AdapterMethod, **options: Any
    ) -> Any:
        run = self._training_run
        if (
            run is None
            or run.config != to_legacy_config(config)
            or (
                options.get("bridge")
                and Path(options["bridge"]).resolve() != run.bridge
            )
        ):
            run = _open(config, options)
        model = run.model(options.get("device", "cuda"))
        model.adapter_metadata = run.adapter_metadata
        model._drama_run = run
        return adapter.attach(model, config.adapter)

    def prepare_model(self, model: Any, config: AppConfig) -> Any:
        import torch

        from .model.joint import JointModel

        audio = model.tower if isinstance(model, JointModel) else model
        audio.checkpointing = config.training.gradient_checkpointing
        if isinstance(model, JointModel):
            model.backbone.checkpointing = config.training.gradient_checkpointing
        if config.kernel.compile_model:
            if not callable(getattr(torch, "compile", None)):
                raise Failure(EXIT_ENV, "이 PyTorch에는 torch.compile이 없습니다.")
            for block in audio.blocks:
                block.forward = torch.compile(block.forward, dynamic=True)
            if isinstance(model, JointModel):
                for layer in model.backbone.layers.values():
                    if not layer.linear:
                        layer._full_attention = torch.compile(
                            layer._full_attention, dynamic=True
                        )
        return model.train()

    def collate_batch(
        self,
        records: Sequence[dict[str, Any]],
        model: Any,
        device: str,
        *,
        verify: bool = True,
    ) -> Any:
        from .data.cache import batch

        run = getattr(model, "_drama_run", None)
        return batch(
            records,
            model.cfg,
            run.limit if run else 65536,
            device,
            split_layer=getattr(model, "split_layer", 40),
            verify=verify,
        )

    def compute_batch_loss(
        self,
        model: Any,
        batch: Any,
        *,
        frames: int,
        semantic_tokens: int,
        profile: Any = None,
    ) -> BatchMetrics:
        from .model.joint import JointModel

        output = model(*batch) if profile is None else model(*batch, profile=profile)
        joint = isinstance(model, JointModel)
        semantic, losses = output if joint else (None, output)
        codebook = losses.sum() / (frames * (model.cfg.num_codebooks - 1))
        loss = semantic / semantic_tokens + codebook if joint else codebook
        return BatchMetrics(
            loss=loss,
            frames=frames,
            semantic_tokens=semantic_tokens,
            semantic_loss=semantic.detach() if joint else None,
            codebook_loss=codebook.detach(),
            head_loss=losses.detach(),
        )

    def save_adapter(
        self, model: Any, path: Path, config: AppConfig, **options: Any
    ) -> None:
        model._drama_run.save_adapter(model, path)

    def load_adapter(
        self, model: Any, path: Path, config: AppConfig, **options: Any
    ) -> None:
        model._drama_run.load_adapter(model, path)

    def sample(self, config: AppConfig, **options: Any) -> StageResult:
        from .say_a.sampling import synthesize

        run = _open(config, options)
        adapter = (
            None
            if options.get("base")
            else _adapter_path(run.config.output_dir, options)
        )
        result = synthesize(run, adapter, references=options.get("references", ()))
        return StageResult(
            "sample", inputs={"adapter": adapter}, outputs=result, device="cuda"
        )

    def export(self, config: AppConfig, **options: Any) -> StageResult:
        from .say_a.sampling import backbone_overlay, overlay

        run = _open(config, options)
        out = run.config.output_dir
        adapter = _adapter_path(out, options)
        if options.get("adapter_only"):
            if run.split_layer == 32:
                backbone_overlay(run, adapter)
            run.load_adapter(run.tower("cpu"), adapter)
            result = {"adapter": str(adapter)}
        else:
            target = out / "export" / (adapter.stem + "-bf16.safetensors")
            overlay(run, adapter, target)
            result = {"overlay": str(target)}
        return StageResult(
            "export", inputs={"adapter": adapter}, outputs=result, device="cpu"
        )

    def benchmark_context(self, config: AppConfig, **options: Any) -> Any:
        return _open(config, options)


def register_drama3_backend() -> ModelBackend:
    if Drama3Backend.name not in registry.list_backends():
        return registry.register_backend(Drama3Backend.name, Drama3Backend())
    return registry.get_backend(Drama3Backend.name)
