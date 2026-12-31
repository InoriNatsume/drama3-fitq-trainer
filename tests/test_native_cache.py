"""Exercise cache keys, phase boundaries and parity metrics without model weights."""

import json
import wave
import weakref
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from pydantic import ValidationError

from drama_trainer.backends.drama3 import codec, prefix
from drama_trainer.backends.drama3.backend import Drama3Backend, to_legacy_config
from drama_trainer.backends.drama3.data import cache as data
from drama_trainer.backends.drama3.say_a.runtime import Run, digest, signature
from drama_trainer.config import (
    AppConfig,
    CacheConfig,
    ConfigError,
    Failure,
    load_app_config,
)


def test_cache_config(tmp_path):
    assert CacheConfig().backend == "native"
    assert to_legacy_config(AppConfig()).sections["cache"]["backend"] == "native"
    path = tmp_path / "legacy.toml"
    path.write_text("schema_version = 1\n", encoding="utf-8")
    assert load_app_config(path).cache.backend == "say_a"
    path.write_text('schema_version = 1\n[cache]\nbackend = "native"', encoding="utf-8")
    assert load_app_config(path).cache.backend == "native"
    with pytest.raises(ValidationError):
        CacheConfig(backend="unknown")


@pytest.fixture
def app(tmp_path):
    for i in (1, 2):
        with wave.open(str(tmp_path / f"{i}.wav"), "wb") as out:
            out.setparams((1, 2, 44100, 0, "NONE", ""))
            out.writeframes(bytes([i, 0]) * 64)
    csv = tmp_path / "data.csv"
    csv.write_text("audio_file,text\n1.wav,가\n2.wav,나\n", encoding="utf-8")
    (tmp_path / "config.json").write_bytes(b'{"audio_decoder_config":{}}')
    (tmp_path / "fitq_manifest.json").write_bytes(
        b'{"format":"FITQ","version":2,"meta":{"shards":[]}}'
    )
    for name in ("tokenizer.json", "drama3_codec.safetensors"):
        (tmp_path / name).touch()
    return AppConfig(
        dataset={"audio_dir": str(tmp_path), "metadata": str(csv), "speaker": 3},
        cache={"dir": str(tmp_path / "cache")},
        model={"cache_dir": str(tmp_path)},
        kernel={"expert_mode": "packed64"},
    )


@pytest.fixture
def run(app, tmp_path):
    return Run.open(to_legacy_config(app), tmp_path / "build" / "drama_bridge")


@pytest.fixture
def fakes(monkeypatch):
    events = []
    live = []

    class Codec:
        cfg = SimpleNamespace(hop_length=2)

        @classmethod
        def from_model_dir(cls, root, *, device, dtype):
            assert device == "cpu" and dtype == torch.float32
            obj = cls()
            live.append(weakref.ref(obj))
            events.append("codec")
            return obj

        def encode_wav(self, path):
            events.append(path.name)
            return torch.arange(int(path.stem) * 10).view(-1, 10)

    class Tokenizer:
        def __init__(self, root):
            events.append("tokenizer")

        def encode(self, text):
            if "speaker" in text:
                assert text.startswith("<|speaker:3|> ")
            return [1]

    class Extractor:
        def __init__(self, root, *, device, split_layer, expert_mode):
            assert all(ref() is None for ref in live)
            assert (device, split_layer, expert_mode) == ("cpu", 32, "dense")
            events.append("prefix")

        def extract_many(self, frames_list, *, chunk_size):
            assert chunk_size == 16
            events.append(len(frames_list))
            return [torch.ones(len(f) - 1, 2048) for f in frames_list]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(codec, "Drama3Codec", Codec)
    monkeypatch.setattr(prefix, "Drama3Tokenizer", Tokenizer)
    monkeypatch.setattr(prefix, "PrefixExtractor", Extractor)
    return events


def test_native_cache_without_bridge(run, app, fakes):
    assert not run.bridge.exists()
    assert data.cache(run) == {
        "rows": 2,
        "created": 2,
        "reused": 0,
        "backend": "native",
    }
    assert fakes == ["codec", "tokenizer", "1.wav", "2.wav", "prefix", 2]
    root = run.config.cache_dir
    paths, fingerprint = data.cached_rows(run)
    base = signature(["codec-v2", run.identity, run.limit, run.speaker])
    records = []
    for path, (_, wav, text, key) in zip(paths, data.build_rows(run), strict=True):
        assert key == signature([base, digest(wav), text])
        code = root / "codec-v2" / f"{key}.pt"
        assert path == root / "prefix32" / (signature(["prefix32-v2", key]) + ".pt")
        for file in (code, path):
            assert json.loads(file.with_suffix(".sha256.json").read_bytes()) == digest(
                file
            )
        assert not path.with_suffix(".reference.pt").exists()
        record = torch.load(path, weights_only=True)
        assert set(record) == {"prompt", "frames", "hidden", "split_layer"}
        assert torch.equal(
            record["frames"], torch.load(code, weights_only=True)["frames"]
        )
        records.append(record)
    hidden, frames, mask = data.batch(
        records, run.shape, run.limit, "cpu", split_layer=32
    )
    assert hidden.dtype == torch.bfloat16 and hidden.shape == (2, 9, 2048)
    assert frames.shape == (2, 10, 11) and mask.sum(1).tolist() == [1, 2]
    fakes.clear()
    assert data.cache(run) == {
        "rows": 2,
        "created": 0,
        "reused": 2,
        "backend": "native",
    }
    stage = Drama3Backend().build_cache(app, bridge=run.bridge)
    assert stage.device == "cpu" and stage.outputs["reused"] == 2
    assert data.cached_rows(run)[1] == fingerprint
    assert not fakes

    paths[0].write_bytes(b"corrupt")
    assert data.cache(run)["created"] == 1
    assert fakes == ["prefix", 1]
    assert data.intact(paths[0])


@pytest.mark.parametrize("backend", ["say_a", None])
def test_bridge_required(run, backend):
    settings = run.config.sections["cache"]
    if backend is None:
        del settings["backend"]
    else:
        settings["backend"] = backend
    with pytest.raises(Failure) as exc:
        data.cache(run)
    assert exc.value.code == 3


def test_native_requires_split32(run):
    run.config.sections["lora"] = {"backbone_suffix_layers": 0}
    with pytest.raises(ConfigError, match="32"):
        data.cache(run)


def test_import_legacy_codes(run, fakes):
    old = run.config.model_dir / "old_bridge"
    old.write_bytes(b"legacy")
    _, path, text, key = data.build_rows(run, 1)[0]
    base = signature(["cache-v1", run.identity, digest(old), run.limit, run.speaker])
    legacy = signature([base, digest(path), text])
    frames, p = prefix.build_training_frames(
        prefix.Drama3Tokenizer(run.config.model_dir),
        run.shape,
        text,
        torch.zeros(1, 10, dtype=torch.long),
        speaker=run.speaker,
    )
    data.save_record(
        run.config.cache_dir / "codes" / f"{legacy}.pt", {"frames": frames, "prompt": p}
    )
    fakes.clear()
    assert data.cache(run, 1, codec_from_bridge=old)["imported_codes"] == 1
    assert data.intact(run.config.cache_dir / "codec-v2" / f"{key}.pt")
    assert fakes == ["prefix", 1]


def test_native_verify_uses_temporary_say_a_reference(run, fakes, monkeypatch):
    data.cache(run, 1)
    before = data.cached_rows(run, 1)
    run.bridge.parent.mkdir()
    run.bridge.touch()
    monkeypatch.setattr(data, "bridge", lambda run, mode: nullcontext(mode))

    def extract(run, stream, p, frames, compare):
        assert stream == "prefix32" and compare and p == 7
        return {"hidden": torch.zeros(len(frames) - 1, run.shape.dim)}

    monkeypatch.setattr(data, "extract", extract)
    assert not data.comparison_record(run)["hidden"].any()
    assert data.cached_rows(run, 1) == before


def test_nonfinite_prefix_is_not_cached(run, fakes, monkeypatch):
    def invalid(self, frames_list, *, chunk_size):
        return [torch.full((len(f) - 1, run.shape.dim), torch.nan) for f in frames_list]

    monkeypatch.setattr(prefix.PrefixExtractor, "extract_many", invalid)
    with pytest.raises(Failure) as exc:
        data.cache(run, 1)
    assert exc.value.code == 6
    key = data.build_rows(run, 1)[0][3]
    assert not data.state_path(run, key).exists()
    assert data.intact(run.config.cache_dir / "codec-v2" / f"{key}.pt")


@pytest.fixture
def parity(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts" / "guards")
    )
    import check_b_parity

    return check_b_parity


def test_parity_inputs(run, monkeypatch, parity):
    tokenizer = prefix.Drama3Tokenizer(encode_fn=lambda text: [1])
    codes = torch.ones(2, 10, dtype=torch.long)
    ref, p = prefix.build_training_frames(tokenizer, run.shape, "가", codes)
    native = codes.clone()
    native[0, :2] += 1
    fake = SimpleNamespace(
        cfg=SimpleNamespace(hop_length=2),
        encode_wav=lambda path: native,
        decode_codes=lambda codes: torch.full((4,), 0.25),
    )

    def hidden(frames):
        return frames[:-1, 1:].float()

    class Extractor:
        def __init__(self, root, **kwargs):
            assert kwargs == {
                "device": "cuda",
                "expert_mode": "packed64",
                "split_layer": 32,
            }

        def extract_many(self, frames_list, *, chunk_size):
            return [hidden(f) for f in frames_list]

    monkeypatch.setattr(parity, "bridge", lambda run, mode: nullcontext(mode))
    monkeypatch.setattr(parity, "encode", lambda *args: (p, ref))
    monkeypatch.setattr(parity, "extract_hidden", lambda *args: hidden(ref))
    monkeypatch.setattr(
        parity.Drama3Codec, "from_model_dir", lambda root, **kwargs: fake
    )
    monkeypatch.setattr(parity, "Drama3Tokenizer", lambda root: tokenizer)
    monkeypatch.setattr(parity, "PrefixExtractor", Extractor)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    (row,) = parity.compare(run, data.build_rows(run, 1), "packed64")
    assert row["prompt_exact"] == 1 and row["q0_exact"] == 0.5
    assert row["q1_q9_exact"] == 17 / 18 and row["waveform"]["sane"]
    assert row["isolated"]["relative_l2"] == 0
    assert row["end_to_end"]["relative_l2"] > 0.05
    assert parity.passed(row)


def test_parity_gate(parity, capsys):

    x = torch.tensor([[3.0, 4.0]])
    assert parity.exact(x, x.repeat(2, 1)) == 0.5
    assert parity.similarity(x, x)["relative_l2"] == 0
    assert parity.similarity(x, -x)["cosine"] == pytest.approx(-1)
    row = {
        "line": 2,
        "prompt_exact": 1.0,
        "q0_exact": 0.5,
        "q1_q9_exact": 0.2,
        "waveform": {"sane": True, "samples": 10},
        "isolated": {"relative_l2": 0.05, "cosine": 0.995},
        "end_to_end": parity.similarity(x, -x),
    }
    assert parity.report([row], "-") == 0
    assert json.loads(capsys.readouterr().out)["passed"]
    for metric, value in (("relative_l2", 0.051), ("cosine", 0.994)):
        bad = {**row, "isolated": {**row["isolated"], metric: value}}
        assert parity.report([bad], None) == 1
    assert parity.report([{**row, "prompt_exact": 0.99}], None) == 1
