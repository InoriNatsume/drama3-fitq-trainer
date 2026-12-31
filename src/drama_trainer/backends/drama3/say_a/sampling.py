"""Merge tower projections and pass suffix factors to the native FITQ engine."""

import base64
import json
import struct
import wave
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from typing import TextIO

import torch

from drama_trainer.config import ConfigError

from .bridge import bridge, packet
from .runtime import Failure, Run, atomic, numeric, positive


def backbone_overlay(run: Run, adapter: Path) -> dict[str, torch.Tensor]:
    return _backbone_factors(run, run.adapter_state(adapter))


def _backbone_factors(
    run: Run, state: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    from ..model.backbone import delta_weights

    tuning = run.tuning()
    pairs = delta_weights(state, tuning)
    first_layer = run.split_layer
    expected = set()
    for name, rec in run.manifest["tensors"].items():
        if rec.get("kind") != "plain8" or not name.startswith(
            "model.language_model.layers."
        ):
            continue
        if not first_layer <= int(name.split(".")[3]) < 40:
            continue
        group = (
            "backbone_shared_mlp" if ".mlp.shared_expert." in name else "backbone_attn"
        )
        if group in tuning.groups:
            expected.add(name)
    if not pairs or set(pairs) != expected:
        raise Failure(5, "Backbone LoRA 대상이 원본 모델과 다릅니다.")
    result = {}
    for name, (a, b) in pairs.items():
        if [b.shape[0], a.shape[1]] != run.manifest["tensors"][name]["shape"]:
            raise Failure(5, "Backbone LoRA 행렬 차원이 잘못되었습니다.")
        result[name + ".lora_A"] = a.bfloat16()
        result[name + ".lora_B"] = b.bfloat16()
    return result


def _tower_weights(run: Run, state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if run.split_layer == 32:
        state = {
            k.removeprefix("tower."): v
            for k, v in state.items()
            if k.startswith("tower.")
        }
    tower = run.tower("cpu")
    # This temporary tower has no optimizer. Bind the validated CPU factors
    # directly and release the base buffers before serializing the result.
    tower.load_state_dict(state, strict=True, assign=True)
    weights = {}
    for block in tower.blocks:
        weights.update(block.merged_weights())
    groups = run.tuning().groups
    per_block = 2 * ("tower_attn" in groups) + 4 * ("tower_mlp" in groups)
    if not weights or len(weights) != tower.cfg.depth * per_block:
        raise Failure(5, "병합된 Audio Tower 가중치 개수가 설정과 다릅니다.")
    return weights


@torch.no_grad()
def overlay(run: Run, adapter: Path, path: Path) -> int:
    from safetensors.torch import save_file

    state = run.adapter_state(adapter)
    factors = _backbone_factors(run, state) if run.split_layer == 32 else {}
    weights = _tower_weights(run, state)
    del state
    weights.update(factors)
    with atomic(path) as tmp:
        save_file(weights, str(tmp), metadata=run.adapter_metadata())
    return len(factors) // 2


@contextmanager
def _session(run: Run, adapter: Path | None, mode: str):
    section = run.config.sections.get("sampling", {})
    seed = positive(section.get("seed", 42), "sampling.seed", 0)
    temp = numeric(section.get("temperature", 0.8), "sampling.temperature")
    prob = numeric(section.get("top_p", 0.8), "sampling.top_p")
    if not 0 < prob <= 1 or temp <= 0 or seed > 2147483647:
        raise ConfigError("샘플링 설정 오류")
    folder = "clones" if mode == "clone" else "samples"
    out = run.config.output_dir / folder / (adapter.stem if adapter else "base")
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        source = "-"
        extra = []
        if adapter:
            source = str(Path(tmp) / "tower.safetensors")
            count = overlay(run, adapter, Path(source))
            if count:
                extra = [str(count)]
        with bridge(
            run, mode, source, str(seed), str(temp), str(prob), *extra
        ) as stream:
            yield stream, out


def synthesize(
    run: Run, adapter: Path | None, *, references: tuple[tuple[Path, str], ...] = ()
) -> dict:
    prompts = run.config.sections.get("sampling", {}).get("prompts", [])
    if (
        not isinstance(prompts, list)
        or not prompts
        or any(not isinstance(s, str) or not s.strip() for s in prompts)
    ):
        raise ConfigError("sampling.prompts에 대본이 필요합니다.")
    paths = []
    reference_frames = []
    mode = "clone" if references else "sample"
    with _session(run, adapter, mode) as (stream, out):
        if references:
            stream.send(struct.pack("<I", len(references)))
        for wav, transcript in references:
            if not transcript.strip() or not 0 < wav.stat().st_size <= 64 << 20:
                raise ConfigError("참조 녹음과 대본을 확인하세요.")
            stream.send(packet(transcript.encode()), packet(wav.read_bytes()))
            frames = struct.unpack("<I", stream.read(4))[0]
            if not frames:
                raise Failure(5, "참조 녹음을 처리하지 못했습니다.")
            reference_frames.append(frames)
        for i, prompt in enumerate(prompts):
            path = out / f"{i + 1:03d}.wav"
            stream.send(packet(prompt.encode()), packet(str(path.resolve()).encode()))
            if not struct.unpack("<I", stream.read(4))[0] or not path.is_file():
                raise Failure(5, "샘플 생성 실패")
            paths.append(str(path))
    result = {"samples": paths}
    if references:
        return {**result, "reference_frames": reference_frames}
    return result


def _request(line: str) -> tuple[bytes, bool]:
    obj = json.loads(line)
    if not isinstance(obj, dict) or set(obj) - {"prompt", "stream"}:
        raise ValueError
    prompt = obj.get("prompt")
    live = obj.get("stream", False)
    if not isinstance(prompt, str) or not prompt.strip() or not isinstance(live, bool):
        raise ValueError
    data = prompt.encode()
    if len(data) > 1 << 20 or b"\x00" in data:
        raise ValueError
    return data, live


def sample_jsonl(run: Run, adapter: Path | None, source: TextIO, sink: TextIO) -> dict:
    """One CUDA session until EOF. Each input line is {"prompt": ..., "stream": bool}."""

    def emit(event, **fields):
        print(json.dumps(dict(event=event, **fields)), file=sink, flush=True)

    done = failed = 0
    with _session(run, adapter, "serve") as (stream, out):
        if stream.read(4) != b"GPU1":
            raise Failure(5, "CUDA 디코더 시작 응답을 확인하세요.")
        session = Path(mkdtemp(dir=out, prefix="session-"))
        emit("ready", decoder="cuda", sample_rate=44100, channels=1, format="s16le")
        for i, line in enumerate(source, 1):
            try:
                prompt, live = _request(line)
            except ValueError:
                failed += 1
                emit("error", line=i, reason="invalid_request")
                continue
            stream.send(packet(prompt))
            count = struct.unpack("<I", stream.read(4))[0]
            if not count:
                failed += 1
                emit("error", line=i, reason="empty_or_invalid_prompt")
                continue
            path = session / f"{i:03d}.wav"
            total = 0
            with atomic(path) as tmp, wave.open(str(tmp), "wb") as wav:
                wav.setparams((1, 2, 44100, 0, "NONE", ""))
                while count:
                    total += count
                    if count > 8 * 2048 or total > run.limit * 2048:
                        raise Failure(5, "디코더가 잘못된 길이의 PCM을 반환했습니다.")
                    data = stream.read(2 * count)
                    wav.writeframesraw(data)
                    if live:
                        emit("pcm", line=i, data=base64.b64encode(data).decode("ascii"))
                    count = struct.unpack("<I", stream.read(4))[0]
            done += 1
            emit("done", line=i, sample=str(path), frames=total)
    return {"completed": done, "failed": failed}
