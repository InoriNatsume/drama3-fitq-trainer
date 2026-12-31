"""Read presets relative to their files, leaving run paths relative to cwd."""

import json
import re
import tomllib
from datetime import date, time
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .reports import _atomic_write
from .schema import (
    AppConfig,
    Config,
    ConfigError,
    Dataset,
    Section,
    _translate_v1,
    migrate_v1_dict,
    training_flag,
)


def _merge(base: dict, overlay: dict) -> dict:
    merged = base.copy()
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            value = _merge(base[key], value)
        merged[key] = value
    return merged


def _resolve(path: Path, active: set[Path], cache: dict[Path, dict]) -> dict:
    path = path.resolve()
    if path in active:
        raise ConfigError("[config/loader] circular extends")
    if path in cache:
        return cache[path]
    with path.open("rb") as stream:
        doc = tomllib.load(stream)
    parents = doc.pop("extends", [])
    if isinstance(parents, str):
        parents = [parents]
    if not isinstance(parents, list) or not all(
        isinstance(p, str) and p.strip() for p in parents
    ):
        raise ConfigError("[config/loader] invalid extends")

    merged: dict = {}
    for parent in parents:
        merged = _merge(merged, _resolve(path.parent / parent, active | {path}, cache))
    version = doc.get("schema_version", merged.get("schema_version", 2))
    if type(version) is not int or version not in (1, 2):
        raise ConfigError("[config/loader] invalid schema_version")
    if version == 1:
        doc = _translate_v1(doc)
    else:
        if merged.get("schema_version") == 1:
            merged = migrate_v1_dict(merged)
        # Accept the spelling in the v2 CLI example, storing one canonical rate.
        training = doc.get("training")
        if isinstance(training, dict) and "learning_rate" in training:
            optimizer = doc.setdefault("optimizer", {})
            if not isinstance(optimizer, dict) or "learning_rate" in optimizer:
                raise ConfigError("[config/loader] conflicting learning_rate")
            optimizer["learning_rate"] = training.pop("learning_rate")
    cache[path] = _merge(merged, doc)
    return cache[path]


def load_app_config(
    path: Path,
    *,
    audio_dir: str | Path | None = None,
    metadata: str | Path | None = None,
    model_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    epochs: int | None = None,
    batch: int | None = None,
    rank: int | None = None,
) -> AppConfig:
    try:
        doc = _resolve(Path(path), set(), {})
    except ConfigError:
        raise
    except (OSError, ValueError, RuntimeError):
        raise ConfigError("[config/loader] cannot read UTF-8 TOML or extends") from None

    if doc.get("schema_version") == 1:
        doc = migrate_v1_dict(doc)
    for section, key, value in (
        ("dataset", "audio_dir", audio_dir),
        ("dataset", "metadata", metadata),
        ("model", "cache_dir", model_dir),
        ("cache", "dir", cache_dir),
        ("training", "output_dir", output_dir),
        ("training", "epochs", epochs),
        ("training", "micro_batch_size", batch),
        ("adapter", "rank", rank),
    ):
        if value is not None:
            table = doc.setdefault(section, {})
            if not isinstance(table, dict):
                raise ConfigError(f"[config/loader] invalid {section} table")
            table[key] = value.as_posix() if isinstance(value, Path) else value
    try:
        return AppConfig.model_validate(doc)
    except ValidationError as exc:
        # Locations of extra keys can themselves contain private input.
        error = exc.errors(
            include_input=False, include_context=False, include_url=False
        )[0]
        fields = {
            field.alias or name
            for model in Section.__subclasses__()
            for name, field in model.model_fields.items()
        }
        where = ".".join(str(key) for key in error["loc"] if key in fields) or "config"
        raise ConfigError(f"[config/loader] {where}: {error['type']}") from None


def _key(key: str) -> str:
    return key if re.fullmatch(r"[A-Za-z0-9_-]+", key) else _toml(key)


def _toml(value: Any) -> str:
    if isinstance(value, list):
        return "[" + ", ".join(map(_toml, value)) + "]"
    if isinstance(value, dict):
        return (
            "{ " + ", ".join(f"{_key(k)} = {_toml(v)}" for k, v in value.items()) + " }"
        )
    if isinstance(value, (date, time)):
        return value.isoformat()
    if isinstance(value, (str, int, float, bool)):
        return json.dumps(value, ensure_ascii=False, allow_nan=False).replace(
            "\x7f", "\\u007f"
        )
    raise ConfigError("[config/loader] unsupported TOML value")


def write_resolved_config(cfg: AppConfig, path: Path) -> None:
    doc = cfg.model_dump(by_alias=True, exclude={"extends"}, exclude_none=True)
    lines = [
        f"{_key(k)} = {_toml(v)}" for k, v in doc.items() if not isinstance(v, dict)
    ]
    for name, table in doc.items():
        if isinstance(table, dict):
            lines.extend(("", f"[{name}]"))
            lines.extend(f"{_key(k)} = {_toml(v)}" for k, v in table.items())
    _atomic_write(path, "\n".join(lines) + "\n")


# Legacy entry point keeps sparse sections, v1-only checks and Path attributes.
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
