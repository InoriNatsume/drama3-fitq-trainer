"""Failure conventions and resumable pipeline reports."""

import os
import tempfile
from pathlib import Path, PurePath
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

EXIT_OK = 0
EXIT_CONFIG = 2
EXIT_ENV = 3
EXIT_INPUT = 4
EXIT_RUNTIME = 5
EXIT_NUMERICAL = 6


class Failure(Exception):
    def __init__(
        self,
        code: int,
        message: str,
        stage: str | None = None,
        component: str | None = None,
        stderr_tail: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.stage = stage
        self.component = component
        self.stderr_tail = stderr_tail

    def __str__(self) -> str:
        label = "/".join(part for part in (self.stage, self.component) if part)
        line = f"[{label}] {self.message}" if label else self.message
        return f"{line}\n{self.stderr_tail.rstrip()}" if self.stderr_tail else line


def _artifact_paths(value: Any) -> Any:
    if isinstance(value, PurePath):
        return value.as_posix()
    if isinstance(value, str):
        return value.replace("\\", "/")
    if isinstance(value, dict):
        return {key: _artifact_paths(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_artifact_paths(item) for item in value]
    return value


class StageEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    fingerprint: str = Field(min_length=1)
    status: Literal[
        "pending", "running", "done", "ok", "completed", "failed", "skipped"
    ]
    inputs: dict[str, Any] = Field(default_factory=dict)
    outputs: dict[str, Any] = Field(default_factory=dict)
    device: str | None = None
    kernel: str | None = None
    elapsed_seconds: float = Field(0.0, ge=0)
    error: str | None = None

    @field_validator("inputs", "outputs")
    @classmethod
    def normalize_paths(cls, values: dict[str, Any]) -> dict[str, Any]:
        return _artifact_paths(values)


class StageReport(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal[1] = 1
    stages: dict[str, StageEntry] = Field(default_factory=dict)

    def is_stage_done(self, name: str, fingerprint: str) -> bool:
        entry = self.stages.get(name)
        return (
            entry is not None
            and entry.status in {"done", "ok", "completed"}
            and entry.fingerprint == fingerprint
        )


def is_stage_done(report: StageReport, name: str, fingerprint: str) -> bool:
    return report.is_stage_done(name, fingerprint)


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, mode="w", encoding="utf-8", newline="\n", delete=False
        ) as stream:
            tmp = Path(stream.name)
            stream.write(text)
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def load_stage_report(path: Path) -> StageReport:
    try:
        return StageReport.model_validate_json(path.read_bytes())
    except FileNotFoundError:
        return StageReport()
    except (ValidationError, OSError):
        raise Failure(
            EXIT_INPUT, "Cannot read stage-report.json", "config", "reports"
        ) from None


def save_stage_report(report: StageReport, path: Path) -> None:
    _atomic_write(path, report.model_dump_json(indent=2, exclude_none=True) + "\n")
