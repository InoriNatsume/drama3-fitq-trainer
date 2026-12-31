"""CPU checks for the four extension points."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from drama_trainer.backends.drama3 import (
    Drama3Backend,
    register_drama3_backend,
    to_legacy_config,
)
from drama_trainer.backends.drama3.say_a.bridge import bridge
from drama_trainer.config import (
    EXIT_CONFIG,
    EXIT_RUNTIME,
    AppConfig,
    ConfigError,
    Failure,
)
from drama_trainer.core import register_builtins, registry
from drama_trainer.core.adapters import LoraAdapterMethod
from drama_trainer.core.contracts import BatchMetrics, StepMetrics
from drama_trainer.core.hooks import BaseTrainHook, GradientCaptureHook, build_hooks
from drama_trainer.core.optimizers import AdamWFactory, MuonFactory


def test_builtin_registration_is_idempotent():
    register_builtins()
    entries = (
        (registry.get_adapter, "lora", LoraAdapterMethod),
        (registry.get_optimizer, "adamw", AdamWFactory),
        (registry.get_optimizer, "muon", MuonFactory),
        (registry.get_hook, "gradient_capture", GradientCaptureHook),
    )
    initial = [get(name) for get, name, _ in entries]
    register_builtins()
    for (get, name, cls), original in zip(entries, initial, strict=True):
        assert isinstance(original, cls)
        assert get(name) is original


@pytest.mark.parametrize(
    ("register", "get", "names", "name"),
    [
        (
            registry.register_adapter,
            registry.get_adapter,
            registry.list_adapters,
            "lora",
        ),
        (
            registry.register_optimizer,
            registry.get_optimizer,
            registry.list_optimizers,
            "adamw",
        ),
        (
            registry.register_hook,
            registry.get_hook,
            registry.list_hooks,
            "gradient_capture",
        ),
        (
            registry.register_backend,
            registry.get_backend,
            registry.list_backends,
            "drama3",
        ),
    ],
)
def test_registry_rejects_duplicates_and_unknown_names(register, get, names, name):
    register_builtins()
    register_drama3_backend()
    assert name in names()
    original = get(name)
    with pytest.raises(Failure) as duplicate:
        register(name, original)
    with pytest.raises(Failure) as unknown:
        get("missing-test-entry")
    for error in (duplicate.value, unknown.value):
        assert error.code == EXIT_CONFIG
        assert (error.stage, error.component) == ("config", "registry")
    assert get(name) is original


def test_lora_only_restores_trainable_factors():
    torch = pytest.importorskip("torch")
    model = torch.nn.Module()
    model.base = torch.nn.Parameter(torch.eye(3), requires_grad=False)
    model.a = torch.nn.Parameter(torch.ones(2, 3))
    model.b = torch.nn.Parameter(torch.zeros(3, 2))
    adapter = LoraAdapterMethod()
    assert adapter.attach(model, AppConfig(adapter={"rank": 2}).adapter) is model
    assert list(adapter.trainable_parameters()) == [model.a, model.b]
    saved = {key: value.clone() for key, value in adapter.state_dict().items()}
    assert set(saved) == {"a", "b"}
    with torch.no_grad():
        model.a.zero_()
        model.b.fill_(5)
        model.base.fill_(3)
    adapter.load_state_dict(saved)
    torch.testing.assert_close(model.a, saved["a"])
    torch.testing.assert_close(model.b, saved["b"])
    torch.testing.assert_close(model.base, torch.full((3, 3), 3.0))
    for invalid in ({"a": saved["a"]}, dict(saved, b=saved["b"].double())):
        with pytest.raises(Failure) as caught:
            adapter.load_state_dict(invalid)
        assert caught.value.code == EXIT_RUNTIME


def test_adamw_cpu_update():
    torch = pytest.importorskip("torch")
    param = torch.nn.Parameter(torch.ones(2))
    cfg = AppConfig(optimizer={"learning_rate": 0.01, "weight_decay": 0.05}).optimizer
    opt = AdamWFactory().build_optimizer(iter([param]), cfg)
    assert isinstance(opt, torch.optim.AdamW)
    group = opt.param_groups[0]
    assert (group["lr"], group["weight_decay"]) == (0.01, 0.05)
    assert not group.get("fused")
    param.sum().backward()
    opt.step()
    assert torch.all(param < 1)


@pytest.mark.parametrize(
    ("schedule", "expected"),
    [
        ("cosine", [0.05, 0.1, 0.1, 0.06, 0.02]),
        ("constant", [0.05, 0.1, 0.1, 0.1, 0.1]),
    ],
)
def test_learning_rate_warmup_and_decay(schedule, expected):
    config = AppConfig(
        optimizer={
            "learning_rate": 0.1,
            "warmup_steps": 2,
            "scheduler": schedule,
            "min_lr_ratio": 0.2,
        }
    )
    factory = AdamWFactory()
    rates = [
        factory.lr_for_step(step, 10, config.optimizer) for step in (0, 1, 2, 6, 10)
    ]
    assert rates == pytest.approx(expected)


def test_base_hook_preserves_loss():
    hook = BaseTrainHook()
    context = object()
    batch = BatchMetrics(loss=object())
    hook.on_train_start(context)
    hook.on_step_start(context, 1)
    assert hook.modify_loss(context, batch) is batch.loss
    hook.on_before_step(context, 1)
    hook.on_step_end(context, StepMetrics(step=1, loss=1.0, lr=0.01, gradient_norm=0.1))
    hook.on_epoch_end(context, 1)
    hook.on_train_end(context)


def test_capture_configuration_validation():
    register_builtins()
    assert not build_hooks(AppConfig(gradient_capture={"enabled": False}))
    with pytest.raises(ConfigError):
        build_hooks(AppConfig(gradient_capture={"enabled": True, "upload": True}))
    with pytest.raises(ConfigError):
        build_hooks(
            AppConfig(
                gradient_capture={"enabled": True}, hooks={"gradient_capture": True}
            )
        )
    with pytest.raises(ValueError, match="invalid gradient window"):
        AppConfig(gradient_capture={"enabled": True, "windows": [[4, 3]]})


def test_capture_windows_save_initial_state_and_each_gradient(tmp_path):
    torch = pytest.importorskip("torch")
    register_builtins()
    config = AppConfig(
        gradient_capture={
            "enabled": True,
            "dir": tmp_path.as_posix(),
            "windows": [[2, 3], [5, 5]],
        }
    )
    (hook,) = build_hooks(config)
    assert isinstance(hook, GradientCaptureHook)
    model = torch.nn.Linear(2, 1, bias=False)
    adapter = LoraAdapterMethod()
    adapter.attach(model, config.adapter)
    context = SimpleNamespace(
        model=model,
        adapter=adapter,
        optimizer=torch.optim.AdamW(model.parameters()),
        settings=SimpleNamespace(clip=0.5),
        identity="toy",
        capture_id="one",
    )
    for step in range(1, 7):
        model.weight.grad = torch.full_like(model.weight, float(step))
        hook.on_before_step(context, step)
        path = tmp_path / f"grad-{step:09d}.pt"
        if step not in (2, 3, 5):
            assert not path.exists()
            continue
        data = torch.load(path, weights_only=True, map_location="cpu")
        assert (data["step"], data["capture_id"]) == (step, "one")
        torch.testing.assert_close(data["gradients"]["weight"], model.weight.grad)
        assert ("adapter" in data) == (step in (2, 5))
        assert ("optimizer" in data) == (step in (2, 5))


def test_drama3_registration_and_legacy_conversion():
    register_drama3_backend()
    backend = registry.get_backend("drama3")
    assert isinstance(backend, Drama3Backend)
    register_drama3_backend()
    assert registry.get_backend("drama3") is backend
    cfg = AppConfig(
        dataset={"audio_dir": "wav", "metadata": "in.csv", "audio_column": "file"},
        model={"cache_dir": "model"},
        cache={"dir": "cached"},
        training={"output_dir": "out", "epochs": 7},
        adapter={"rank": 8},
        kernel={"expert_mode": "packed32", "compile_model": True},
        optimizer={"type": "muon", "learning_rate": 0.001},
    )
    legacy = to_legacy_config(cfg)
    assert legacy.dataset.audio_dir == Path("wav")
    assert legacy.dataset.metadata == Path("in.csv")
    assert legacy.dataset.audio_column == "file"
    assert (legacy.model_dir, legacy.cache_dir, legacy.output_dir) == (
        Path("model"),
        Path("cached"),
        Path("out"),
    )
    assert legacy.sections["lora"] == cfg.adapter.model_dump(exclude={"type"})
    train = legacy.sections["training"]
    assert (train["epochs"], train["optimizer"], train["learning_rate"]) == (
        7,
        "muon",
        0.001,
    )
    assert (train["expert_mode"], train["compile_model"]) == ("packed32", True)


def test_bridge_failure_includes_child_stderr():
    run = SimpleNamespace(
        bridge=Path("fake-bridge"),
        config=to_legacy_config(AppConfig()),
        limit=12,
        speaker=0,
    )

    def start(command, *, stdin, stdout, stderr):
        stderr.write(b"decoder failed\n")
        child = MagicMock()
        child.wait.return_value = 1
        return child

    with (
        patch("subprocess.Popen", side_effect=start),
        pytest.raises(Failure) as caught,
        bridge(run, "prefix32"),
    ):
        pass
    error = caught.value
    assert (error.code, error.stage, error.component) == (
        EXIT_RUNTIME,
        "cache",
        "say_a.bridge",
    )
    assert error.stderr_tail == "decoder failed"
    assert str(error).endswith("\ndecoder failed")
