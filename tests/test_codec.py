# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""CPU checks for the standalone Drama 3 codec."""

import math
import os
import struct
import wave
from dataclasses import replace

import pytest
import torch

from drama_trainer.backends.drama3.codec import (
    SAMPLE_RATE,
    CodecConfig,
    Drama3Codec,
    load_wav,
    save_wav,
)
from drama_trainer.backends.drama3.codec.dac import (
    CausalConv1d,
    CausalConvTranspose1d,
    CausalTransformer,
    ConvNeXt,
    ResidualVectorQuantizer,
    Snake1d,
    _rope_table,
    _rotate,
    _window_attention,
)

TINY = CodecConfig(
    enc_strides=(2, 2),
    dec_strides=(2, 2),
    enc_channels=(2, 4, 8),
    dec_channels=(12, 6, 3),
    latent_dim=8,
    num_heads=2,
    head_dim=4,
    ffn_dim=12,
    enc_layers=1,
    quantizer_layers=1,
    enc_window=8,
    quantizer_window=4,
    rvq_dim=2,
    sem_vocab=13,
    res_vocab=7,
)


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    # Thread pool dispatch dominates the tiny convolutions.
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(274)
            yield
    finally:
        torch.set_num_threads(threads)


def test_save_roundtrip_clipping_and_replace(tmp_path):
    path = tmp_path / "sub" / "녹음.wav"
    save_wav(path, torch.zeros(5))
    pcm = torch.tensor([-2, -0.5, 0, 0.5, 2, math.nan, math.inf])
    save_wav(path, pcm)
    expected = [-32767, -16384, 0, 16384, 32767, 0, 0]
    with wave.open(str(path), "rb") as f:
        assert f.getparams()[:4] == (1, 2, 44100, len(expected))
        assert f.readframes(7) == struct.pack("<7h", *expected)
    actual = load_wav(path)
    assert actual.dtype == torch.float32
    assert torch.equal(actual, torch.tensor(expected) / 32768)
    assert list(path.parent.iterdir()) == [path]


def test_atomic_replace_failure_keeps_original(tmp_path, monkeypatch):
    path = tmp_path / "audio.wav"
    save_wav(path, torch.zeros(2))
    original = path.read_bytes()

    def fail(src, dst):
        assert dst == path
        # Reopening the complete temporary file must work before replacement.
        with wave.open(str(src), "rb") as f:
            assert f.readframes(1) == struct.pack("<h", 32767)
        raise PermissionError("locked")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(PermissionError, match="locked"):
        save_wav(path, torch.ones(1))
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("bits", [16, 24, 32])
def test_stereo_pcm_average(tmp_path, bits):
    path = tmp_path / "stereo.wav"
    scale = 1 << (bits - 1)
    samples = [-scale, scale - 1, scale // 2, 0, -scale, -scale]
    with wave.open(str(path), "wb") as wav:
        wav.setparams((2, bits // 8, SAMPLE_RATE, 0, "NONE", ""))
        wav.writeframes(
            b"".join(n.to_bytes(bits // 8, "little", signed=True) for n in samples)
        )
    assert torch.equal(load_wav(path), torch.tensor([-0.5 / scale, 0.25, -1.0]))


@pytest.mark.parametrize("bits, code", [(32, "f"), (64, "d")])
def test_float_wav_with_odd_chunk(tmp_path, bits, code):
    width = bits // 8
    fmt = struct.pack("<HHIIHH", 3, 1, SAMPLE_RATE, SAMPLE_RATE * width, width, bits)
    data = struct.pack("<4" + code, -1.5, 0.25, 1.5, math.nan)
    body = (
        b"WAVEJUNK"
        + struct.pack("<I", 1)
        + b"x\0fmt "
        + struct.pack("<I", len(fmt))
        + fmt
        + b"data"
        + struct.pack("<I", len(data))
        + data
    )
    path = tmp_path / "float.wav"
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    assert torch.equal(load_wav(path), torch.tensor([-1.0, 0.25, 1.0, 0.0]))


@pytest.mark.parametrize("rate", [22050, 48000])
def test_resample_hann_sinc(tmp_path, rate):
    path = tmp_path / "pulse.wav"
    pcm = torch.zeros(43)
    pcm[19] = 0.5
    save_wav(path, pcm, rate)
    result = load_wav(path)
    ratio = SAMPLE_RATE / rate
    assert len(result) == math.floor(len(pcm) * ratio + 0.5)
    cutoff = min(1, ratio)
    expected = []
    for t in range(len(result)):
        weights = []
        for i in range(len(pcm)):
            x = (t / ratio - i) * cutoff
            sinc = math.sin(math.pi * x) / (math.pi * x) if x else 1.0
            weights.append(
                sinc * (1 + math.cos(math.pi * x / 16)) if abs(x) < 16 else 0
            )
        expected.append(0.5 * weights[19] / sum(weights))
    torch.testing.assert_close(result, torch.tensor(expected), atol=1e-7, rtol=0)


@torch.no_grad()
def test_causal_stride_alignment_and_transpose_overlap():
    conv = CausalConv1d(1, 1, 4, 2)
    conv.conv.weight.fill_(1)
    conv.conv.bias.zero_()
    x = torch.arange(1, 6, dtype=torch.float32).view(1, 1, -1)
    assert conv(x).flatten().tolist() == [3, 10, 12]
    up = CausalConvTranspose1d(1, 1, 4, 2)
    up.conv.weight.copy_(torch.tensor([1, 2, 3, 4]))
    up.conv.bias.fill_(1)
    assert up(x[..., :2]).flatten().tolist() == [2, 3, 6, 9]
    history = {}
    streamed = torch.cat([up(t, history) for t in x.split(1, -1)], -1)
    assert torch.equal(streamed, up(x))


@torch.no_grad()
def test_snake_epsilon():
    layer = Snake1d(3)
    layer.alpha.copy_(torch.tensor([0.0, 1e-9, -2.0]).view(1, 3, 1))
    x = torch.tensor([2.0, 1e9, 0.5]).view(1, 3, 1)
    expected = [2.0, 1e9 + math.sin(1) ** 2 / 2e-9, 0.5 - math.sin(1) ** 2 / 2]
    torch.testing.assert_close(layer(x).flatten(), torch.tensor(expected))


@torch.no_grad()
def test_causality():
    x = torch.randn(1, 8, 17)
    changed = x.clone()
    changed[..., 9:] += 7
    for layer in (
        CausalConv1d(8, 8, 7, dilation=3),
        Snake1d(8),
        ConvNeXt(8),
        CausalTransformer(TINY, 2, 4),
    ):
        a, b = layer(x), layer(changed)
        assert torch.equal(a[..., :9], b[..., :9])
        assert not torch.equal(a[..., 9:], b[..., 9:])


def test_pairwise_rope_and_sliding_window():
    cos, sin = _rope_table(7, 4, torch.device("cpu"))
    angles = torch.arange(7)[:, None] * torch.tensor([1.0, 0.01])
    assert torch.equal(cos, angles.cos().bfloat16().float())
    assert torch.equal(sin, angles.sin().bfloat16().float())
    x = torch.tensor([1.0, 0.0, 0.0, 1.0]).expand(1, 1, 7, -1)
    rotated = _rotate(x, cos, sin)
    assert torch.equal(
        rotated[0, 0], torch.stack((cos[:, 0], sin[:, 0], -sin[:, 1], cos[:, 1]), -1)
    )
    q, k, v = torch.randn(3, 1, 2, 13, 4)
    expected = []
    for i in range(13):
        window = slice(max(0, i - 3), i + 1)
        scores = (q[:, :, i : i + 1] @ k[:, :, window].transpose(-1, -2)) / 2
        expected.append(scores.softmax(-1) @ v[:, :, window])
    torch.testing.assert_close(
        _window_attention(q, k, v, 4), torch.cat(expected, dim=2)
    )


@torch.no_grad()
def test_rvq_normalizes_only_for_search_and_subtracts_projections():
    cfg = replace(TINY, sem_vocab=3, res_vocab=3, num_res_codebooks=2)
    rvq = ResidualVectorQuantizer(cfg)
    for book in rvq.books:
        book.in_proj.weight.zero_()
        book.in_proj.weight[:, :2, 0].copy_(torch.eye(2))
        book.in_proj.bias.zero_()
        book.out_proj.weight.zero_()
        book.out_proj.weight[:2, :, 0].copy_(torch.eye(2))
        book.out_proj.bias.zero_()
    semantic, first, second = rvq.books
    semantic.codebook.weight.copy_(torch.tensor([[2.0, 0.0], [0.0, 100.0], [2.0, 0.0]]))
    semantic.out_proj.weight[0, 0, 0] = 2
    semantic.out_proj.bias[1] = 1
    first.codebook.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 3.0], [0.0, -1.0]]))
    second.codebook.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]))
    x = torch.zeros(1, 8, 1)
    x[0, :2, 0] = torch.tensor([4.0, 3.0])
    # [4,3] - [4,1] = [0,2], then [0,2] - [0,3] = [0,-1].
    ids = rvq.quantize(x)
    assert ids.tolist() == [[[0, 1, 2]]]
    assert torch.equal(rvq.dequantize(ids), x)
    assert torch.equal(rvq.dequantize(torch.tensor([[[-1, 1, 99]]])), x)


def test_default_checkpoint_schema():
    cfg = CodecConfig()
    assert cfg.hop_length == 2048
    specs = Drama3Codec.expected_tensor_specs(cfg)
    assert len(specs) == 455
    assert sum(math.prod(s) for s in specs.values()) == 391398385
    anchors = {
        "encoder.block.0.conv.weight": (64, 1, 7),
        "encoder.block.4.block.4.conv.weight": (1024, 512, 16),
        "encoder.block.4.block.5.layers.3.attention.wqkv.weight": (3072, 1024),
        "quantizer.downsample.1.1.dwconv.conv.weight": (1024, 1, 7),
        "quantizer.pre_module.layers.7.feed_forward.w3.weight": (3072, 1024),
        "quantizer.semantic_quantizer.quantizers.0.codebook.weight": (4096, 8),
        "quantizer.quantizer.quantizers.8.in_proj.weight": (8, 1024, 1),
        "quantizer.quantizer.quantizers.8.codebook.weight": (1024, 8),
        "quantizer.quantizer.quantizers.8.out_proj.weight": (1024, 8, 1),
        "quantizer.post_module.layers.7.ffn_layer_scale.gamma": (1024,),
        "quantizer.upsample.0.0.conv.weight": (1024, 1024, 2),
        "decoder.model.1.block.1.conv.weight": (1536, 768, 16),
        "decoder.model.4.block.4.block.2.alpha": (1, 96, 1),
        "decoder.model.6.conv.weight": (1, 96, 7),
    }
    assert anchors.items() <= specs.items()


@torch.no_grad()
def test_tiny_roundtrip_and_decoder_chunk_boundary(tmp_path):
    model = Drama3Codec(TINY)
    hop = TINY.hop_length
    pcm = torch.rand(17 * hop + 1) * 2 - 1
    codes = model.encode_pcm(pcm)
    assert codes.shape == (18, 10)
    assert codes.dtype == torch.int64
    assert (codes >= 0).all()
    assert (codes[:, 0] < TINY.sem_vocab).all()
    assert (codes[:, 1:] < TINY.res_vocab).all()
    padded = torch.cat([pcm, torch.zeros(hop - 1)])
    assert torch.equal(model.encode_pcm(padded), codes)
    path = tmp_path / "ref.wav"
    save_wav(path, pcm)
    assert torch.equal(model.encode_wav(path), model.encode_pcm(load_wav(path)))
    audio = model.decode_codes(codes)
    assert audio.dtype == torch.float32 and audio.shape == (18 * hop,)
    assert (audio.abs() <= 1).all()
    assert torch.equal(model.decode_codes(codes.T.contiguous()), audio)
    full = model.decoder.model(model.quantizer.decode(codes[None])).flatten().tanh()
    torch.testing.assert_close(audio, full)
    assert model.encode_pcm(torch.empty(0)).shape == (0, 10)
    assert model.decode_codes(codes[:0]).shape == (0,)
    with pytest.raises(ValueError, match="int64"):
        model.decode_codes(codes.float())
    with pytest.raises(ValueError, match="1D"):
        model.encode_pcm(pcm[None])


@pytest.mark.parametrize(
    "source_dtype, dtype",
    [
        (torch.float32, torch.float32),
        (torch.float32, torch.bfloat16),
        (torch.bfloat16, torch.float32),
    ],
)
def test_load_every_tensor(tmp_path, source_dtype, dtype):
    pytest.importorskip("safetensors")
    from safetensors.torch import save_file

    # Keep all production paths and the true hop, shrinking only tensor widths.
    cfg = CodecConfig(
        enc_channels=(2, 4, 4, 8, 8),
        dec_channels=(12, 8, 6, 4, 3),
        latent_dim=8,
        num_heads=2,
        head_dim=4,
        ffn_dim=12,
    )
    original = Drama3Codec(cfg).to(source_dtype).eval().requires_grad_(False)
    state = original.state_dict()
    specs = Drama3Codec.expected_tensor_specs(cfg)
    assert specs.keys() == Drama3Codec.expected_tensor_specs().keys()
    assert {k: tuple(t.shape) for k, t in state.items()} == specs
    save_file(state, str(tmp_path / "drama3_codec.safetensors"))
    model = Drama3Codec.from_model_dir(tmp_path, device="cpu", dtype=dtype, cfg=cfg)
    loaded = model.state_dict()
    assert loaded.keys() == specs.keys()
    for name, t in loaded.items():
        assert t.dtype == dtype and torch.equal(t, state[name].to(dtype)), name
    pcm = torch.randn(2049)
    codes = model.encode_pcm(pcm)
    assert codes.shape == (2, 10)
    samples = model.decode_codes(codes)
    assert samples.shape == (4096,) and torch.isfinite(samples).all()
    if dtype == source_dtype:
        assert torch.equal(codes, original.encode_pcm(pcm))
        assert torch.equal(samples, original.decode_codes(codes))


@pytest.mark.parametrize("error", ["missing", "unexpected", "shape", "dtype"])
def test_reject_invalid_checkpoint(tmp_path, error):
    pytest.importorskip("safetensors")
    from safetensors.torch import save_file

    state = Drama3Codec(TINY).state_dict()
    key = "encoder.block.0.conv.weight"
    if error == "missing":
        del state[key]
    elif error == "unexpected":
        state["unknown"] = torch.ones(1)
    elif error == "shape":
        state[key] = state[key].flatten()
    else:
        state[key] = state[key].int()
    save_file(state, str(tmp_path / "drama3_codec.safetensors"))
    with pytest.raises(ValueError, match=error):
        Drama3Codec.from_model_dir(tmp_path, device="cpu", cfg=TINY)
