# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright 2026 Say-A Contributors
"""PyTorch adaptation of Say-A wav.cpp. See native/NOTICE."""

import math
import os
import struct
import tempfile
import wave
from pathlib import Path

import torch
from torch import Tensor

SAMPLE_RATE = 44100


def _resample(pcm: Tensor, rate: int) -> Tensor:
    if rate == SAMPLE_RATE or not pcm.numel():
        return pcm
    ratio = SAMPLE_RATE / rate
    cutoff = min(1.0, ratio)
    radius = 16 / cutoff
    taps = torch.arange(-math.ceil(radius), math.ceil(radius) + 1)
    output = pcm.new_empty(max(1, math.floor(len(pcm) * ratio + 0.5)))
    # Bound the tap matrix independently of the duration of the recording.
    for start in range(0, len(output), 8192):
        chunk = output[start : start + 8192]
        pos = (
            torch.arange(start, start + len(chunk), dtype=torch.float64)[:, None]
            / ratio
        )
        index = pos.long() + taps
        dx = pos - index
        valid = (index >= 0) & (index < len(pcm)) & (dx.abs() < radius)
        window = 0.5 * (1 + torch.cos(math.pi * dx / radius))
        weights = torch.sinc(dx * cutoff) * window * cutoff
        weights.masked_fill_(~valid, 0)
        total = weights.sum(dim=1)
        values = (pcm[index.clamp_(0, len(pcm) - 1)] * weights).sum(dim=1)
        chunk.copy_(torch.where(total > 1e-12, values / total, 0).clamp(-1, 1))
    return output


def load_wav(path: Path) -> Tensor:
    """Read up to 180 seconds of mono/stereo PCM or IEEE float, as in Say-A."""
    # wave on Python 3.11 cannot open IEEE float or WAVE_FORMAT_EXTENSIBLE.
    with path.open("rb") as f:
        header = f.read(12)
        if header[:4] != b"RIFF" or header[8:] != b"WAVE":
            raise ValueError("Invalid RIFF/WAVE header")
        fmt = b""
        data = None
        while len(chunk := f.read(8)) == 8:
            tag, size = struct.unpack("<4sI", chunk)
            start = f.tell()
            if tag == b"fmt ":
                fmt = f.read(min(size, 40))
            elif tag == b"data":
                data = (start, size)
            f.seek(start + size + (size & 1))
        if len(fmt) < 16 or data is None:
            raise ValueError("Missing WAV format or data")
        tag, channels, rate, _, align, bits = struct.unpack_from("<HHIIHH", fmt)
        if tag == 0xFFFE:
            if len(fmt) < 40:
                raise ValueError("Truncated extensible WAV format")
            tag = struct.unpack_from("<H", fmt, 24)[0]
        if channels not in (1, 2) or not 8000 <= rate <= 192000:
            raise ValueError("Expected mono/stereo WAV at 8000–192000 Hz")
        if not ((tag == 1 and bits in (16, 24, 32)) or (tag == 3 and bits in (32, 64))):
            raise ValueError(f"Unsupported WAV format {tag} with {bits} bits")
        width = channels * (bits // 8)
        offset, size = data
        if align != width or size % width:
            raise ValueError("Invalid WAV frame alignment")
        f.seek(offset)
        length = min(size, rate * 180 * width)
        raw = bytearray(f.read(length))
        if len(raw) != length:
            raise ValueError("Truncated WAV data")
    if not raw:
        return torch.empty(0, dtype=torch.float32)
    if bits == 24:
        octets = torch.frombuffer(raw, dtype=torch.uint8).view(-1, 3).int()
        # Shift the sign bit to bit 31 before the arithmetic right shift.
        samples = (octets[:, 0] | (octets[:, 1] << 8) | (octets[:, 2] << 16)) << 8 >> 8
    else:
        if tag == 3:
            dtype = torch.float32 if bits == 32 else torch.float64
        else:
            dtype = torch.int16 if bits == 16 else torch.int32
        samples = torch.frombuffer(raw, dtype=dtype)
    mono = samples.view(-1, channels).mean(dim=1, dtype=torch.float64)
    if tag == 1:
        mono.div_(1 << (bits - 1))
    pcm = mono.float().nan_to_num_(posinf=0, neginf=0).clamp_(-1, 1)
    return _resample(pcm, rate)


def save_wav(path: Path, pcm: Tensor, sample_rate: int = SAMPLE_RATE) -> None:
    """Atomically replace a mono PCM16 WAV, closing both handles before rename."""
    if pcm.ndim != 1 or sample_rate <= 0:
        raise ValueError("Expected mono samples and a positive sample rate")
    samples = pcm.detach().cpu().float().nan_to_num(posinf=0, neginf=0).clamp_(-1, 1)
    # std::lround rounds half-way cases away from zero.
    magnitude = (samples.double().abs() * 32767 + 0.5).floor()
    data = (samples.sign() * magnitude).short().numpy().astype("<i2", copy=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            pending = Path(tmp.name)
            with wave.open(tmp, "wb") as wav:
                wav.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
                wav.writeframes(data.tobytes())
        os.replace(pending, path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)
