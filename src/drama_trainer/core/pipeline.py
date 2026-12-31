"""Resumable execution of the configured stages."""

import hashlib
import json
import time
from pathlib import Path

from drama_trainer.config import (
    EXIT_CONFIG,
    EXIT_RUNTIME,
    AppConfig,
    ConfigError,
    Failure,
    StageEntry,
    StageReport,
    is_stage_done,
    load_stage_report,
    save_stage_report,
    write_resolved_config,
)

from .contracts import ModelBackend, StageResult
from .loop import train_run

STAGE_ORDER = ("doctor", "validate", "cache", "verify", "train", "sample", "export")
_DATA = {"model", "dataset", "cache", "adapter"}
_TRAIN = _DATA | {
    "training",
    "kernel",
    "optimizer",
    "hooks",
    "gradient_capture",
    "checkpoint",
    "logging",
}
_SECTIONS = {
    "doctor": _DATA | {"kernel", "training", "optimizer"},
    "validate": {"dataset"},
    "cache": _DATA,
    "verify": _DATA | {"kernel", "verification", "optimizer", "training"},
    "train": _TRAIN,
    "sample": _TRAIN | {"sampling"},
    "export": _TRAIN | {"huggingface"},
}


def stage_fingerprint(name: str, config: AppConfig) -> str:
    settings = config.model_dump(
        mode="json", by_alias=True, include=_SECTIONS[name] | {"schema_version"}
    )
    if name == "train" and config.sampling.enabled:
        settings["sampling"] = config.sampling.model_dump()
    encoded = json.dumps([name, settings], sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _execute(stage, backend, config, options):
    if stage == "train":
        outputs = train_run(backend, config, **options)
        return StageResult(
            stage,
            inputs={"cache": config.cache.dir},
            outputs=outputs,
            device=options.get("device", "cuda"),
            kernel=config.kernel.expert_mode,
        )
    method = {"validate": "validate_dataset", "cache": "build_cache"}.get(stage, stage)
    return getattr(backend, method)(config, **options)


def run_pipeline(
    config: AppConfig, backend: ModelBackend, *, dry_run: bool = False, **options
) -> StageReport:
    out = Path(config.training.output_dir)
    path = out / "stage-report.json"
    report = load_stage_report(path)
    write_resolved_config(config, out / "resolved-config.toml")
    # A preview must never invalidate an existing resume point.
    plan = report.model_copy(deep=True) if dry_run else report
    for stage in STAGE_ORDER:
        fingerprint = stage_fingerprint(stage, config)
        if not getattr(config.pipeline, stage):
            previous = report.stages.get(stage)
            if previous is None or not is_stage_done(
                report, stage, previous.fingerprint
            ):
                plan.stages[stage] = StageEntry(
                    status="skipped", fingerprint=fingerprint
                )
            continue
        if is_stage_done(report, stage, fingerprint):
            continue
        if dry_run:
            plan.stages[stage] = StageEntry(status="pending", fingerprint=fingerprint)
            continue
        start = time.monotonic()
        try:
            result = _execute(stage, backend, config, options)
            report.stages[stage] = StageEntry(
                status="done",
                fingerprint=fingerprint,
                inputs=result.inputs,
                outputs=result.outputs,
                device=result.device,
                kernel=result.kernel,
                elapsed_seconds=time.monotonic() - start,
            )
            save_stage_report(report, path)
        except Exception as exc:
            report.stages[stage] = StageEntry(
                status="failed",
                fingerprint=fingerprint,
                error=str(exc),
                elapsed_seconds=time.monotonic() - start,
            )
            save_stage_report(report, path)
            if isinstance(exc, Failure):
                raise Failure(
                    exc.code,
                    exc.message,
                    stage,
                    exc.component or "pipeline",
                    exc.stderr_tail,
                ) from exc
            code = EXIT_CONFIG if isinstance(exc, ConfigError) else EXIT_RUNTIME
            raise Failure(code, str(exc), stage, "pipeline") from exc
    if not dry_run or not path.exists():
        save_stage_report(plan, path)
    return plan
