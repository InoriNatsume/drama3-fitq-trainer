# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""CPU contracts for standalone prompt assembly and layer streaming."""

import json
import sys
import weakref
from contextlib import nullcontext
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest
import torch
from test_backbone import TinyExperts, toy_suffix

from drama_trainer.backends.drama3.data.cache import check_frames
from drama_trainer.backends.drama3.kernels import fitq_weights as fitq
from drama_trainer.backends.drama3.model.backbone import BackboneSuffix
from drama_trainer.backends.drama3.model.tower import LoRA, Shape
from drama_trainer.backends.drama3.prefix import (
    Drama3Tokenizer,
    PrefixExtractor,
    build_training_frames,
    embed_frames,
)
from drama_trainer.backends.drama3.prefix.extractor import _layer_weights
from drama_trainer.config import EXIT_ENV, EXIT_INPUT, Failure


def test_segments_speaker_audio_and_eos():
    cfg = Shape()
    segments = {
        "<|im_start|>system\n": [1, 2, 198],
        "convert the provided text to speech": [3, 4, 5, 6, 7, 8],
        "<|im_end|>\n": [9, 198],
        "<|im_start|>user\n": [1, 10, 198],
        "<|speaker:15|> 안녕": [11, 12],
        "<|im_start|>assistant\n<|voice|>": [1, 13, 198, 14],
    }
    tok = Drama3Tokenizer(
        encode_fn=segments.__getitem__, token_to_id={"<|voice|>": 14}.get
    )
    assert tok.token_to_id("<|voice|>") == 14
    assert tok.token_to_id("unknown") is None
    codes = torch.arange(30).reshape(3, 10)
    codes[1, :2] = torch.tensor([4095, 1023])
    frames, p = build_training_frames(tok, cfg, "안녕", codes, speaker=15)
    expected = [
        1,
        2,
        198,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        198,
        1,
        10,
        198,
        11,
        12,
        9,
        198,
        1,
        13,
        198,
        14,
    ]
    assert p == len(expected)
    assert frames[:p, 0].tolist() == expected
    assert not frames[:p, 1:].any()
    assert frames[p:-1, 0].tolist() == [248099, 252194, 248119]
    assert torch.equal(frames[p:-1, 1:], codes)
    assert frames[-1].tolist() == [248046] + [0] * 10
    check_frames(cfg, frames, p, 1024)

    # An explicit speaker overrides the default without an extra tag or space.
    short, n = build_training_frames(
        tok, cfg, "<|speaker:15|> 안녕", codes, limit=p + 2
    )
    assert n == p
    assert torch.equal(short[:-1], frames[: p + 1])
    assert torch.equal(short[-1], frames[-1])
    check_frames(cfg, short, n, p + 2)
    for limit in (p - 1, p, p + 1):
        with pytest.raises(Failure) as error:
            build_training_frames(tok, cfg, "안녕", codes, speaker=15, limit=limit)
        assert error.value.code == EXIT_INPUT


def test_speaker_preserves_text_and_controls():
    seen = []

    def encode(segment):
        seen.append(segment)
        return [1]

    tok = Drama3Tokenizer(encode_fn=encode)
    codes = torch.zeros(1, 10, dtype=torch.long)
    for text, expected in [
        ("  hi", "<|speaker:0|>   hi"),
        ("[웃음] <|speaker:2|>hi<|audio_separator|><|speaker:0|>!", None),
    ]:
        frames, p = build_training_frames(tok, Shape(), text, codes)
        assert seen[-3] == (expected or text)
        check_frames(Shape(), frames, p, 1024)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "<|speaker:01|>",
        "<|speaker:16|>",
        "<|speaker:0",
        "<|im_end|>",
        "<think>",
        "[<|speaker:0|>]",
        "[|>]",
        "<tts_text_bos_single>",
    ],
)
def test_unsafe_text(text):
    with pytest.raises(Failure) as error:
        build_training_frames(
            Drama3Tokenizer(encode_fn=lambda _: [1]),
            Shape(),
            text,
            torch.zeros(1, 10, dtype=torch.long),
        )
    assert (error.value.code, error.value.stage, error.value.component) == (
        EXIT_INPUT,
        "cache",
        "prefix.prompt",
    )


def test_invalid_codes_and_semantic_prompt():
    cfg = Shape()
    tok = Drama3Tokenizer(encode_fn=lambda _: [1])
    good = torch.zeros(1, 10, dtype=torch.long)
    for codes in (
        good[:0],
        good[:, 1:],
        good.int(),
        good - 1,
        good + 1024,
        torch.tensor([[4096] + [0] * 9]),
    ):
        with pytest.raises(Failure):
            build_training_frames(tok, cfg, "x", codes)
    with pytest.raises(Failure):
        build_training_frames(tok, cfg, "x", good, speaker=16)
    with pytest.raises(Failure):
        build_training_frames(
            Drama3Tokenizer(encode_fn=lambda _: [248099]), cfg, "x", good
        )


def test_lazy_tokenizer(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "tokenizers", None)
    with pytest.raises(Failure) as error:
        Drama3Tokenizer(tmp_path)
    assert (error.value.code, error.value.stage, error.value.component) == (
        EXIT_ENV,
        "cache",
        "prefix.prompt",
    )

    def load(path):
        assert path == str(tmp_path / "tokenizer.json")
        return SimpleNamespace(
            encode=lambda text, *, add_special_tokens: SimpleNamespace(
                ids=[int(add_special_tokens), len(text)]
            ),
            token_to_id={"x": 7}.get,
        )

    monkeypatch.setitem(
        sys.modules,
        "tokenizers",
        SimpleNamespace(Tokenizer=SimpleNamespace(from_file=load)),
    )
    tok = Drama3Tokenizer(tmp_path)
    assert tok.encode("x") == [0, 1]
    assert tok.token_to_id("x") == 7


def test_embed_semantic_boundaries_and_codebook_offsets():
    cfg = Shape(dim=2, num_codebooks=4, vocab_size=4, semantic_start_token_id=8)
    tokens = torch.arange(26).reshape(13, 2).float()
    table = torch.arange(32).reshape(16, 2).float() + 100
    frames = torch.tensor(
        [
            [7, 0, 1, 2, 3],
            [8, 0, 2, 1, 3],
            [11, 3, 0, 3, 1],
            [12, 0, 3, 3, 3],
        ]
    )
    want = tokens[[7, 8, 11, 12]]
    want[1] = (tokens[8] + table[6]) / (2**0.5)
    want[2] = (tokens[11] + table[4]) / (2**0.5)
    torch.testing.assert_close(embed_frames(frames, tokens, table, cfg), want)
    plain = embed_frames(frames, tokens, None, replace(cfg, vq_backbone_codebooks=0))
    assert torch.equal(plain, tokens[frames[:, 0]])


def test_residual_sum_rounds_before_mixing():
    cfg = Shape(
        dim=1,
        num_codebooks=3,
        vocab_size=2,
        semantic_start_token_id=2,
        vq_backbone_codebooks=2,
    )
    tokens = torch.full((4, 1), -256, dtype=torch.bfloat16)
    table = torch.tensor([0, 0, 256, 0, 0, 1], dtype=torch.bfloat16).reshape(3, 2, 1)
    # 256 + 1 rounds to 256 in BF16 before adding -256.
    result = embed_frames(torch.tensor([[2, 0, 0, 1]]), tokens, table, cfg)
    assert result.dtype == torch.bfloat16 and result.item() == 0


def test_plain8_loads_only_requested_layer():
    name = "model.language_model.layers.1.self_attn.k_proj.weight"
    rec = {
        "kind": "plain8",
        "shape": [128, 128],
        "rot_in": 128,
        "rot_out": 128,
        "sign_in": "sign",
        "parts": {"u8": "q", "s_row": "s", "out_signs": "out"},
        "shard": 0,
    }
    records = {
        name: rec,
        "sign": {
            "kind": "signs",
            "block": 128,
            "n": 128,
            "shard": 0,
            "parts": {"bits": "in"},
        },
        "model.language_model.layers.10.self_attn.k_proj.weight": {},
        "model.language_model.layers.1.mlp.experts.0.down": {},
    }
    parts = {
        "q": torch.full((128, 128), 126, dtype=torch.uint8),
        "s": torch.arange(128).float(),
        "in": torch.zeros(16, dtype=torch.uint8),
        "out": torch.full((16,), 255, dtype=torch.uint8),
    }
    source = SimpleNamespace(manifest={"tensors": records}, shards=["toy.safetensors"])
    reader = fitq._Reader(source, None)
    reader.files[0] = SimpleNamespace(get_tensor=parts.__getitem__)
    weights = _layer_weights(reader, 1, "cpu")
    assert set(weights) == {name, name + ".sign_in", name + ".sign_out"}
    assert weights[name].dtype == torch.bfloat16
    assert torch.equal(weights[name][:, 0], -2 * parts["s"])
    assert (weights[name + ".sign_in"] == 1).all()
    assert (weights[name + ".sign_out"] == -1).all()


def _toy_checkpoint(tmp_path, monkeypatch, kind):
    torch.manual_seed(123)
    base, weights, _ = toy_suffix()
    cfg = replace(base.cfg, num_hidden_layers=4, layer_types=base.cfg.layer_types * 2)
    audio = Shape(
        dim=8, num_codebooks=3, vocab_size=4, semantic_start_token_id=8, eos_token_id=7
    )
    monkeypatch.setattr(Shape, "from_config", lambda model: audio)
    _, more, _ = toy_suffix()
    weights.update(
        {
            key.replace(".layers.0.", ".layers.2.").replace(
                ".layers.1.", ".layers.3."
            ): value
            for key, value in more.items()
            if ".layers." in key
        }
    )
    weights = {
        k: v if k.endswith((".A_log", ".dt_bias")) else v.bfloat16()
        for k, v in weights.items()
    }
    model = BackboneSuffix(
        cfg, 0, weights, {i: TinyExperts() for i in range(4)}, LoRA(groups=())
    ).eval()
    tokens = torch.randint(0, 256, (12, 8), dtype=torch.uint8)
    scales = torch.linspace(0.001, 0.01, 12).half()
    embedding = ((tokens.float() - 128) * scales[:, None]).bfloat16()
    table = torch.randn(12, 8).bfloat16()
    data = {k: v for k, v in weights.items() if ".layers." in k}
    data["audio_decoder.codebook_embeddings.weight"] = table
    records = {
        k: {"kind": "exact", "shard": 0, "shape": list(v.shape), "parts": {"data": k}}
        for k, v in data.items()
    }
    data.update(tokens=tokens, scales=scales, embedding=embedding)
    records["model.language_model.embed_tokens.weight"] = {
        "kind": kind,
        "shard": 0,
        "shape": [12, 8],
        "parts": {"data": "embedding"}
        if kind == "exact"
        else {"u8": "tokens", "scale": "scales"},
    }
    (tmp_path / "config.json").write_text(
        json.dumps({"text_config": dict(asdict(cfg), vocab_size=12)})
    )
    (tmp_path / "fitq_manifest.json").write_text(
        json.dumps(
            {
                "format": "FITQ",
                "version": 2,
                "meta": {"shards": ["toy.safetensors"]},
                "tensors": records,
            }
        )
    )

    def safe_open(path, *, framework, device):
        assert path == str(tmp_path / "toy.safetensors")
        assert (framework, device) == ("pt", "cpu")
        return nullcontext(SimpleNamespace(get_tensor=data.__getitem__))

    monkeypatch.setitem(
        sys.modules, "safetensors", SimpleNamespace(safe_open=safe_open)
    )
    return model, audio, embedding, table


@pytest.mark.parametrize("kind", ["exact", "int8row"])
def test_streamed_prefix_matches_resident_backbone(tmp_path, monkeypatch, kind):
    model, audio, embedding, table = _toy_checkpoint(tmp_path, monkeypatch, kind)
    loaded = []

    def experts(self, reader, index):
        assert torch.is_inference_mode_enabled()
        assert not loaded or loaded[-1][1]() is None
        module = TinyExperts()
        loaded.append((index, weakref.ref(module)))
        return module

    monkeypatch.setattr(PrefixExtractor, "_experts", experts)
    rows = torch.tensor(
        [[2, 0, 0, 0], [5, 0, 0, 0], [8, 0, 2, 1], [11, 3, 1, 2], [7, 0, 0, 0]]
    )
    samples = [rows, rows[1:], rows[2:]]
    split = {}

    def capture(layer, args):
        split[layer.index] = args[0].clone()

    model.layers["2"].register_forward_pre_hook(capture)
    model.layers["3"].register_forward_hook(
        lambda layer, args, out: split.update({4: out.clone()})
    )
    expected = []
    with torch.inference_mode():
        for frames in samples:
            x = embed_frames(frames[:-1], embedding, table, audio)
            model(x.unsqueeze(0))
            expected.append(split.copy())

    extractor = PrefixExtractor(tmp_path, "cpu", split_layer=4)
    actual = extractor.extract_many(samples, chunk_size=2)
    assert [i for i, _ in loaded] == [0, 1, 2, 3] * 2
    assert loaded[-1][1]() is None
    for value, ref in zip(actual, expected, strict=True):
        assert value.device.type == "cpu" and value.dtype == torch.bfloat16
        assert not value.is_inference()
        torch.testing.assert_close(value, ref[4][0], rtol=0, atol=0)
    first = PrefixExtractor(tmp_path, "cpu", split_layer=2).extract_one(rows)
    torch.testing.assert_close(first, expected[0][2][0], rtol=0, atol=0)
    assert extractor.extract_many([]) == []
    with pytest.raises(ValueError):
        extractor.extract_many(samples, chunk_size=0)
    with pytest.raises(Failure):
        extractor.extract_one(rows[:-1])
