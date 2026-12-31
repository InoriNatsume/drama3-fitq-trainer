"""Exercise the real pipeline and CLI with no model weights or device probes."""

from unittest.mock import Mock, patch

import pytest

from drama_trainer.cli import _parser, main
from drama_trainer.config import (
    EXIT_RUNTIME,
    AppConfig,
    Failure,
    is_stage_done,
    load_app_config,
    load_stage_report,
    write_resolved_config,
)
from drama_trainer.core.contracts import ModelBackend, StageResult
from drama_trainer.core.pipeline import STAGE_ORDER, run_pipeline, stage_fingerprint


@pytest.fixture
def config(tmp_path):
    return AppConfig(
        pipeline={
            "doctor": False,
            "validate": True,
            "cache": True,
            "verify": False,
            "train": False,
            "sample": False,
            "export": True,
        },
        training={"output_dir": tmp_path.as_posix()},
    )


@pytest.fixture
def backend():
    fake = Mock(spec=ModelBackend)
    fake.name = "cpu"
    fake.validate_dataset.return_value = StageResult("validate", outputs={"rows": 2})
    fake.build_cache.return_value = StageResult(
        "cache", inputs={"rows": 2}, outputs={"files": 2}, device="cpu", kernel="toy"
    )
    fake.export.return_value = StageResult("export", device="cpu")
    return fake


def calls(backend):
    return [call[0] for call in backend.method_calls]


def test_selective_execution_and_artifacts(tmp_path, config, backend):
    report = run_pipeline(config, backend)
    assert tuple(STAGE_ORDER) == (
        "doctor",
        "validate",
        "cache",
        "verify",
        "train",
        "sample",
        "export",
    )
    assert calls(backend) == ["validate_dataset", "build_cache", "export"]
    assert load_app_config(tmp_path / "resolved-config.toml") == config
    assert load_stage_report(tmp_path / "stage-report.json") == report
    for stage in STAGE_ORDER:
        if getattr(config.pipeline, stage):
            assert is_stage_done(report, stage, stage_fingerprint(stage, config))
        else:
            assert report.stages[stage].status == "skipped"
    entry = report.stages["cache"]
    assert entry.inputs == {"rows": 2}
    assert entry.outputs == {"files": 2}
    assert (entry.device, entry.kernel) == ("cpu", "toy")


def test_complementary_stages_dispatch_training_in_order(config, backend):
    for stage in STAGE_ORDER:
        setattr(config.pipeline, stage, not getattr(config.pipeline, stage))
    for stage in ("doctor", "verify", "sample"):
        getattr(backend, stage).return_value = StageResult(stage, device="cpu")
    with patch(
        "drama_trainer.core.pipeline.train_run", return_value={"step": 1}
    ) as train:
        backend.attach_mock(train, "train")
        report = run_pipeline(config, backend, device="cpu")
        train.assert_called_once_with(backend, config, device="cpu")
    assert calls(backend) == ["doctor", "verify", "train", "sample"]
    assert report.stages["train"].outputs == {"step": 1}
    assert report.stages["train"].device == "cpu"


def test_resume_invalidates_only_affected_stages(tmp_path, config, backend):
    first = run_pipeline(config, backend)
    backend.reset_mock()
    resolved = load_app_config(tmp_path / "resolved-config.toml")
    assert run_pipeline(resolved, backend) == first
    assert not backend.method_calls

    resolved.cache.dir = "other-cache"
    changed = run_pipeline(resolved, backend)
    assert calls(backend) == ["build_cache", "export"]
    assert first.stages["validate"] == changed.stages["validate"]
    for stage in ("cache", "export"):
        assert changed.stages[stage].fingerprint != first.stages[stage].fingerprint
        assert is_stage_done(changed, stage, stage_fingerprint(stage, resolved))
    assert load_stage_report(tmp_path / "stage-report.json") == changed


def test_dry_run_preserves_completed_stages(tmp_path, config, backend):
    path = tmp_path / "stage-report.json"
    plan = run_pipeline(config, backend, dry_run=True)
    assert not backend.method_calls
    assert load_stage_report(path) == plan
    assert plan.stages["cache"].status == "pending"
    assert plan.stages["train"].status == "skipped"

    completed = run_pipeline(config, backend)
    assert calls(backend) == ["validate_dataset", "build_cache", "export"]
    backend.reset_mock()
    config.dataset.metadata = "new.csv"
    preview = run_pipeline(config, backend, dry_run=True)
    assert not backend.method_calls
    assert preview.stages["validate"].status == "pending"
    assert load_stage_report(path) == completed


def test_failure_is_recorded_and_retry_resumes_at_failed_stage(
    tmp_path, config, backend
):
    backend.build_cache.side_effect = Failure(
        EXIT_RUNTIME, "stopped", component="bridge", stderr_tail="child error"
    )
    with pytest.raises(Failure) as caught:
        run_pipeline(config, backend)
    error = caught.value
    assert (error.code, error.stage, error.component) == (
        EXIT_RUNTIME,
        "cache",
        "bridge",
    )
    assert error.stderr_tail == "child error"
    assert calls(backend) == ["validate_dataset", "build_cache"]
    saved = load_stage_report(tmp_path / "stage-report.json")
    assert is_stage_done(saved, "validate", stage_fingerprint("validate", config))
    assert saved.stages["cache"].status == "failed"
    assert "stopped" in saved.stages["cache"].error
    assert not is_stage_done(saved, "cache", stage_fingerprint("cache", config))

    backend.reset_mock()
    backend.build_cache.side_effect = None
    retried = run_pipeline(config, backend)
    assert calls(backend) == ["build_cache", "export"]
    assert is_stage_done(retried, "cache", stage_fingerprint("cache", config))


def test_cli_dry_run(tmp_path, config):
    path = tmp_path / "run.toml"
    write_resolved_config(config, path)
    assert main(["run", "--config", str(path), "--dry-run"]) == 0
    assert load_app_config(tmp_path / "resolved-config.toml") == config
    saved = load_stage_report(tmp_path / "stage-report.json")
    assert saved.stages["cache"].status == "pending"
    assert saved.stages["train"].status == "skipped"


@pytest.mark.parametrize(
    "command",
    [
        "run",
        "doctor",
        "dataset validate",
        "cache",
        "verify",
        "benchmark",
        "train",
        "resume",
        "status",
        "sample",
        "export",
        "replay",
    ],
)
def test_cli_help(command, capsys):
    with pytest.raises(SystemExit) as stopped:
        _parser().parse_args([*command.split(), "--help"])
    assert stopped.value.code == 0
    help_text = capsys.readouterr().out
    assert f"drama-trainer {command}" in help_text
    assert "--config" in help_text
    if command == "run":
        assert "--dry-run" in help_text
