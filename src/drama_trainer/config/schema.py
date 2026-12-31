"""Validated run settings and v1 compatibility types."""

from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal, Self, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.functional_validators import AfterValidator


class ConfigError(ValueError):
    """Safe to display without exposing raw configuration values."""


ExpertMode = Literal["dense", "compact", "packed16", "packed32", "packed64"]
EXPERT_MODES = get_args(ExpertMode)


def training_flag(training: dict, key: str, default: bool = False) -> bool:
    value = training.get(key, default)
    if type(value) is not bool:
        raise ConfigError(f"training.{key}에는 true 또는 false가 필요합니다.")
    return value


def expert_mode(training: dict) -> str:
    mode = training.get("expert_mode", "dense")
    if mode not in EXPERT_MODES:
        raise ConfigError("training.expert_mode 설정 오류")
    return mode


@dataclass(frozen=True)
class Dataset:
    audio_dir: Path
    metadata: Path
    audio_column: str
    text_column: str


@dataclass(frozen=True)
class Config:
    dataset: Dataset
    model_dir: Path
    cache_dir: Path
    output_dir: Path
    sections: dict[str, Any] = field(default_factory=dict, repr=False)


def _text(value: str) -> str:
    if not value.strip() or "\0" in value:
        raise ValueError("empty or invalid text")
    return value


Text = Annotated[str, AfterValidator(_text)]
Location = Annotated[Text, AfterValidator(lambda s: s.replace("\\", "/"))]
Positive = Annotated[int, Field(gt=0)]
Count = Annotated[int, Field(ge=0)]
Ratio = Annotated[float, Field(ge=0, le=1)]
TOWER = ["tower_attn", "tower_mlp"]
JOINT = ["backbone_attn", "backbone_shared_mlp", *TOWER]


class Section(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, allow_inf_nan=False, hide_input_in_errors=True
    )


class PipelineConfig(Section):
    model_config = ConfigDict(serialize_by_alias=True)
    doctor: bool = True
    validate_: bool = Field(True, alias="validate")
    cache: bool = True
    verify: bool = False
    train: bool = True
    sample: bool = False
    export: bool = True

    @property
    def validate(self) -> bool:
        return self.validate_

    @validate.setter
    def validate(self, enabled: bool) -> None:
        self.validate_ = enabled


class ModelConfig(Section):
    repo_id: Text = "applepines/drama3-fitq2-4.00bpw"
    revision: str = ""
    cache_dir: Location = "./models"
    precision: Literal["bf16"] = "bf16"


class DatasetConfig(Section):
    audio_dir: Location = "./data/wav"
    metadata: Location = "./data/captions.csv"
    audio_column: Text = "audio_file"
    text_column: Text = "text"
    speaker: (
        Annotated[int, Field(ge=0, le=15)]
        | Annotated[str, Field(pattern=r"^([0-9]|1[0-5])$")]
    ) = "0"
    style_caption: bool = False
    deduplicate: bool = False
    validation_fraction: Ratio = 0.0
    max_seq_len: int = Field(1024, ge=3, le=65536)

    @model_validator(mode="after")
    def distinct_columns(self) -> Self:
        if self.audio_column == self.text_column:
            raise ValueError("audio_column and text_column must differ")
        return self


class CacheConfig(Section):
    backend: Literal["native", "say_a"] = "native"
    dir: Location = "./cache"
    reuse: bool = True
    hidden_dtype: Literal["bf16"] = "bf16"


class VerificationConfig(Section):
    semantic_max_l2: float = Field(0.05, ge=0)
    semantic_max_kl: float = Field(0.05, ge=0)
    codebook_max_l2: float = Field(0.025, ge=0)
    codebook_max_kl: float = Field(0.02, ge=0)


class AdapterConfig(Section):
    type: Text = "lora"
    target: Literal["joint", "audio_tower"] = "joint"
    backbone_suffix_layers: Literal[0, 8] = 8
    groups: list[Text] = Field(default_factory=JOINT.copy, min_length=1)
    rank: Positive = 16
    alpha: float = Field(32.0, gt=0)
    dropout: float = Field(0.05, ge=0, lt=1)
    precision: Literal["fp32"] = "fp32"

    @model_validator(mode="after")
    def validate_lora(self) -> Self:
        if self.type == "lora":
            joint = self.target == "joint"
            groups = set(self.groups)
            if (
                (self.backbone_suffix_layers == 8) != joint
                or not groups.intersection(TOWER)
                or not groups.issubset(JOINT)
                or bool(groups.difference(TOWER)) != joint
            ):
                raise ValueError("inconsistent target, suffix layers or groups")
        return self


class OptimizerConfig(Section):
    type: Text = "adamw"
    learning_rate: float = Field(4e-5, gt=0)
    weight_decay: float = Field(0.01, ge=0)
    fused: bool = True
    muon_adjust_lr_fn: Literal["match_rms_adamw", "original"] | None = None
    scheduler: Literal["cosine", "constant"] = "cosine"
    warmup_steps: Count = 50
    min_lr_ratio: Ratio = 0.0
    max_grad_norm: float = Field(1.0, gt=0)


class KernelConfig(Section):
    expert_mode: ExpertMode = "dense"
    compile_model: bool = False


class TrainingConfig(Section):
    output_dir: Location = "./runs/example"
    epochs: Positive = 3
    micro_batch_size: Positive = 1
    max_padded_tokens: Count = 1536
    gradient_accumulation: Positive = 1
    gradient_checkpointing: bool = True
    length_bucketing: bool = False
    seed: Count = 42


class LoggingConfig(Section):
    tensorboard: bool = True
    jsonl: bool = True
    every_steps: Positive = 10


class CheckpointConfig(Section):
    save_every_steps: Positive = 500
    save_every_epoch: bool = True
    save_optimizer: bool = True


class SamplingConfig(Section):
    enabled: bool = False
    every_steps: Positive = 500
    prompts: list[Text] = Field(default_factory=list)
    seed: int = Field(42, ge=0, le=2147483647)
    temperature: float = Field(0.8, gt=0)
    top_p: float = Field(0.8, gt=0, le=1)


class HuggingFaceConfig(Section):
    token_env: Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")] = "HF_TOKEN"
    repo_id: str = ""
    visibility: Literal["private", "public"] = "private"
    gated: Literal["off", "auto", "manual"] = "off"
    upload_checkpoint: bool = False
    upload_final: bool = False


class GradientCaptureConfig(Section):
    enabled: bool = False
    dir: Location = "./gradients"
    windows: list[list[Positive]] = Field(default_factory=list)
    stage: Literal["after_accumulation_before_clip"] = "after_accumulation_before_clip"
    dtype: Literal["fp32"] = "fp32"
    upload: bool = False

    @model_validator(mode="after")
    def validate_windows(self) -> Self:
        if any(len(pair) != 2 or pair[0] > pair[1] for pair in self.windows):
            raise ValueError("invalid gradient window")
        return self


class AppConfig(Section):
    schema_version: Literal[2] = 2
    extends: str | list[str] | None = None
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    verification: VerificationConfig = Field(default_factory=VerificationConfig)
    adapter: AdapterConfig = Field(default_factory=AdapterConfig)
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    kernel: KernelConfig = Field(default_factory=KernelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    checkpoint: CheckpointConfig = Field(default_factory=CheckpointConfig)
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)
    hooks: list[dict[str, Any]] | dict[str, Any] = Field(default_factory=list)
    gradient_capture: GradientCaptureConfig | None = None
    huggingface: HuggingFaceConfig = Field(default_factory=HuggingFaceConfig)

    @field_validator("hooks")
    @classmethod
    def validate_hook_options(
        cls, hooks: list[dict[str, Any]] | dict[str, Any]
    ) -> list[dict[str, Any]] | dict[str, Any]:
        # Extension options are open-ended, but are persisted in resolved TOML.
        def visit(value: Any) -> None:
            if isinstance(value, dict):
                for key, item in value.items():
                    if key.lower().replace("-", "_") in {
                        "token",
                        "hf_token",
                        "access_token",
                        "password",
                        "api_key",
                        "secret",
                        "access_key",
                    }:
                        raise ValueError(
                            "use an environment variable name for credentials"
                        )
                    visit(item)
            elif isinstance(value, list):
                for item in value:
                    visit(item)

        visit(hooks)
        return hooks


def _translate_v1(doc: dict) -> dict:
    """Move explicit fields before merging, without injecting preset defaults."""
    result = deepcopy(doc)
    version = result.get("schema_version", 1)
    if type(version) is not int or version != 1:
        return result
    for name in ("training", "lora", "adapter", "kernel", "optimizer", "cache"):
        if not isinstance(result.get(name, {}), dict):
            raise ConfigError(f"[config/loader] invalid {name} table")

    def move(source: dict, dest: dict, key: str, target: str) -> None:
        if key in source:
            if target in dest and dest[target] != source[key]:
                raise ConfigError("[config/loader] conflicting v1 and v2 settings")
            dest[target] = source.pop(key)

    adapter = result.setdefault("adapter", {})
    lora = result.pop("lora", {})
    for key in list(lora):
        move(lora, adapter, key, key)
    training = result.setdefault("training", {})
    optimizer = result.setdefault("optimizer", {})
    kernel = result.setdefault("kernel", {})
    for key in OptimizerConfig.model_fields:
        move(training, optimizer, "optimizer" if key == "type" else key, key)
    for key in KernelConfig.model_fields:
        move(training, kernel, key, key)
    return result


def migrate_v1_dict(doc: dict) -> dict:
    """Preserve v1 defaults for the tower-only runtime and training schedule."""
    result = _translate_v1(doc)
    version = result.get("schema_version", 1)
    if type(version) is not int or version != 1:
        return result
    result["schema_version"] = 2
    result.setdefault("cache", {}).setdefault("backend", "say_a")
    adapter = result["adapter"]
    suffix = adapter.setdefault(
        "backbone_suffix_layers", 8 if adapter.get("target") == "joint" else 0
    )
    if suffix == 0:
        adapter.setdefault("target", "audio_tower")
        adapter.setdefault("groups", TOWER.copy())
    result["training"].setdefault("max_padded_tokens", 0)
    result["optimizer"].setdefault("warmup_steps", 0)
    return result
