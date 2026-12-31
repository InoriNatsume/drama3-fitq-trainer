"""Configuration and report contracts without training dependencies."""

import tomllib

import pytest

from drama_trainer.config import (
    EXIT_RUNTIME,
    AppConfig,
    ConfigError,
    Failure,
    StageEntry,
    StageReport,
    is_stage_done,
    load_app_config,
    load_stage_report,
    migrate_v1_dict,
    save_stage_report,
    write_resolved_config,
)


def test_pipeline_explicit_flags(tmp_path):
    path = tmp_path / "run.toml"
    path.write_text(
        """schema_version = 2
[pipeline]
doctor = false
validate = false
cache = false
verify = true
train = false
sample = true
export = false
""",
        encoding="utf-8",
    )
    cfg = load_app_config(path)
    assert cfg.schema_version == 2
    assert cfg.pipeline.validate is False
    expected = tomllib.loads(path.read_text(encoding="utf-8"))["pipeline"]
    assert cfg.pipeline.model_dump(by_alias=True) == expected


@pytest.mark.parametrize(
    "typo", ["pipline = true", "[pipeline]\ntrian = true", "[training]\nepochs_ = 2"]
)
def test_unknown_keys_are_rejected(tmp_path, typo):
    path = tmp_path / "bad.toml"
    path.write_text(f"schema_version = 2\n{typo}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="extra_forbidden"):
        load_app_config(path)


def test_single_extends_is_relative_to_each_file(tmp_path):
    presets = tmp_path / "presets"
    presets.mkdir()
    (presets / "base.toml").write_text(
        "schema_version = 2\n[training]\nepochs = 9\nseed = 13\n", encoding="utf-8"
    )
    (presets / "parent.toml").write_text(
        'extends = "base.toml"\n[training]\nepochs = 7\n', encoding="utf-8"
    )
    path = tmp_path / "child.toml"
    path.write_text(
        'extends = "presets/parent.toml"\n[training]\nmicro_batch_size = 4\n',
        encoding="utf-8",
    )
    training = load_app_config(path).training
    assert (training.seed, training.epochs, training.micro_batch_size) == (13, 7, 4)


def test_list_extends_merges_tables_in_order(tmp_path):
    (tmp_path / "a.toml").write_text(
        "[training]\nseed = 10\nepochs = 1\nmicro_batch_size = 2\n", encoding="utf-8"
    )
    (tmp_path / "b.toml").write_text(
        "[training]\nseed = 20\nepochs = 2\n", encoding="utf-8"
    )
    path = tmp_path / "child.toml"
    path.write_text(
        'extends = ["a.toml", "b.toml"]\n[training]\nepochs = 5\n', encoding="utf-8"
    )
    training = load_app_config(path).training
    assert (training.seed, training.epochs, training.micro_batch_size) == (20, 5, 2)


def test_circular_extends(tmp_path):
    a, b = tmp_path / "a.toml", tmp_path / "b.toml"
    a.write_text('extends = "b.toml"', encoding="utf-8")
    b.write_text('extends = ["./a.toml"]', encoding="utf-8")
    with pytest.raises(ConfigError, match="circular extends"):
        load_app_config(a)


@pytest.mark.parametrize(
    ("options", "target", "depth"),
    [
        ("", "audio_tower", 0),
        ('target = "audio_tower"', "audio_tower", 0),
        ('target = "joint"', "joint", 8),
        ("backbone_suffix_layers = 8", "joint", 8),
    ],
)
def test_v1_auto_migration(tmp_path, options, target, depth):
    path = tmp_path / "legacy.toml"
    source = f"""schema_version = 1
[lora]
rank = 4
alpha = 12
{options}
[training]
optimizer = "muon"
learning_rate = 0.002
expert_mode = "packed64"
compile_model = true
"""
    path.write_text(source, encoding="utf-8")
    cfg = load_app_config(path)
    assert cfg == AppConfig.model_validate(migrate_v1_dict(tomllib.loads(source)))
    assert cfg.schema_version == 2
    assert (cfg.adapter.type, cfg.adapter.rank, cfg.adapter.alpha) == ("lora", 4, 12)
    assert (cfg.adapter.target, cfg.adapter.backbone_suffix_layers) == (target, depth)
    groups = ["tower_attn", "tower_mlp"]
    if target == "joint":
        groups = ["backbone_attn", "backbone_shared_mlp", *groups]
    assert cfg.adapter.groups == groups
    assert (cfg.optimizer.type, cfg.optimizer.learning_rate) == ("muon", 0.002)
    assert (cfg.kernel.expert_mode, cfg.kernel.compile_model) == ("packed64", True)
    assert cfg.training.max_padded_tokens == cfg.optimizer.warmup_steps == 0


def test_resolved_config_is_self_contained(tmp_path):
    (tmp_path / "base.toml").write_text(
        "[pipeline]\nvalidate = false\n[adapter]\nrank = 8\n", encoding="utf-8"
    )
    path = tmp_path / "run.toml"
    path.write_text(
        'schema_version = 2\nextends = "base.toml"\n'
        'hooks = [{type = "custom", "key.with.dots" = [1, 2]}]\n'
        '[sampling]\nprompts = ["안녕", "hello"]\n',
        encoding="utf-8",
    )
    cfg = load_app_config(path, output_dir=tmp_path / "out")
    resolved = tmp_path / "out" / "resolved-config.toml"
    write_resolved_config(cfg, resolved)
    assert "extends" not in tomllib.loads(resolved.read_text(encoding="utf-8"))
    assert load_app_config(resolved) == cfg


def test_stage_report_round_trip_and_completion(tmp_path):
    path = tmp_path / "out" / "stage-report.json"
    assert load_stage_report(path) == StageReport()
    report = StageReport(
        stages={
            "cache": StageEntry(
                fingerprint="abc",
                status="done",
                inputs={"files": [r"data\one.wav"]},
                outputs={"dir": tmp_path / "cache"},
                device="cpu",
                elapsed_seconds=0.25,
            ),
            "verify": StageEntry(fingerprint="def", status="failed", error="mismatch"),
        }
    )
    save_stage_report(report, path)
    restored = load_stage_report(path)
    assert restored == report
    assert restored.stages["cache"].inputs == {"files": ["data/one.wav"]}
    assert restored.stages["cache"].outputs == {"dir": (tmp_path / "cache").as_posix()}
    assert is_stage_done(restored, "cache", "abc")
    assert not is_stage_done(restored, "cache", "changed")
    assert not is_stage_done(restored, "verify", "def")
    assert not is_stage_done(restored, "train", "abc")


@pytest.mark.parametrize(
    ("tail", "suffix"), [(None, ""), ("line 1\nline 2\n", "\nline 1\nline 2")]
)
def test_failure_format(tail, suffix):
    error = Failure(EXIT_RUNTIME, "stopped", "cache", "bridge", stderr_tail=tail)
    assert str(error) == "[cache/bridge] stopped" + suffix
