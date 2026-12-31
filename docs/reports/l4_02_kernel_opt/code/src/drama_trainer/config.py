"""TOML settings shared by preflight and training."""

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """Safe to display without exposing raw configuration values."""


EXPERT_MODES = ("dense", "compact", "packed16", "packed32", "packed64")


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


def _string(table: dict[str, Any], key: str, default: str) -> str:
    value = table.get(key, default)
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ConfigError(f"{key}에 비어 있지 않은 문자열이 필요합니다.")
    return value


def load_config(
    path: Path, *, audio_dir: str | None = None, metadata: str | None = None
) -> Config:
    try:
        with path.open("rb") as stream:
            document = tomllib.load(stream)
    except (OSError, ValueError, RecursionError):
        raise ConfigError("UTF-8 TOML 설정을 읽을 수 없습니다.") from None

    version = document.get("schema_version")
    if type(version) is not int or version != 1:
        raise ConfigError("schema_version은 정수 1이어야 합니다.")
    for name in ("dataset", "model", "cache", "training"):
        if not isinstance(document.get(name, {}), dict):
            raise ConfigError(f"[{name}] 테이블을 확인하세요.")
    for key in ("length_bucketing", "compile_model"):
        training_flag(document.get("training", {}), key)

    data = document.get("dataset", {})
    if audio_dir is not None:
        data["audio_dir"] = audio_dir
    if metadata is not None:
        data["metadata"] = metadata

    dataset = Dataset(
        audio_dir=Path(_string(data, "audio_dir", "./data/wav")),
        metadata=Path(_string(data, "metadata", "./data/captions.csv")),
        audio_column=_string(data, "audio_column", "audio_file"),
        text_column=_string(data, "text_column", "text"),
    )
    if dataset.audio_column == dataset.text_column:
        raise ConfigError(
            "audio_column과 text_column에 서로 다른 열 이름이 필요합니다."
        )
    return Config(
        dataset=dataset,
        sections={
            k: document[k]
            for k in (
                "model",
                "dataset",
                "cache",
                "lora",
                "training",
                "logging",
                "checkpoint",
                "sampling",
                "gradient_capture",
                "verification",
            )
            if k in document
        },
        model_dir=Path(_string(document.get("model", {}), "cache_dir", "./models")),
        cache_dir=Path(_string(document.get("cache", {}), "dir", "./cache")),
        output_dir=Path(
            _string(document.get("training", {}), "output_dir", "./runs/example")
        ),
    )
