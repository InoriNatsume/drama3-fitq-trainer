"""Merge tower projections and pass suffix factors to the native FITQ engine."""

import struct
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

from .cache import bridge, packet
from .config import ConfigError
from .runtime import Failure, Run, atomic, numeric, positive


def backbone_overlay(run: Run, adapter: Path) -> dict[str, torch.Tensor]:
    from .backbone import delta_weights

    tuning = run.tuning()
    pairs = delta_weights(run.adapter_state(adapter), tuning)
    expected = set()
    for name, rec in run.manifest["tensors"].items():
        if rec.get("kind") != "plain8" or not name.startswith(
            "model.language_model.layers."
        ):
            continue
        if not run.split_layer <= int(name.split(".")[3]) < 40:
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


@torch.no_grad()
def overlay(run: Run, adapter: Path, path: Path) -> int:
    tower = run.tower("cpu")
    run.load_adapter(tower, adapter)
    weights = {}
    for block in tower.blocks:
        weights.update(block.merged_weights())
    if not weights:
        raise Failure(5, "병합할 가중치가 없습니다.")
    factors = backbone_overlay(run, adapter) if run.split_layer == 32 else {}
    weights.update(factors)
    with atomic(path) as tmp:
        save_file(weights, str(tmp), metadata=run.adapter_metadata())
    return len(factors) // 2


def synthesize(
    run: Run, adapter: Path | None, *, references: tuple[tuple[Path, str], ...] = ()
) -> dict:
    section = run.config.sections.get("sampling", {})
    prompts = section.get("prompts", [])
    if (
        not isinstance(prompts, list)
        or not prompts
        or any(not isinstance(s, str) or not s.strip() for s in prompts)
    ):
        raise ConfigError("sampling.prompts에 대본이 필요합니다.")
    seed = positive(section.get("seed", 42), "sampling.seed", 0)
    temp = numeric(section.get("temperature", 0.8), "sampling.temperature")
    prob = numeric(section.get("top_p", 0.8), "sampling.top_p")
    if not 0 < prob <= 1 or temp <= 0 or seed > 2147483647:
        raise ConfigError("샘플링 설정 오류")
    mode = "clone" if references else "sample"
    folder = "clones" if references else "samples"
    out = run.config.output_dir / folder / (adapter.stem if adapter else "base")
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    reference_frames = []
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
                stream.send(
                    packet(prompt.encode()), packet(str(path.resolve()).encode())
                )
                if not struct.unpack("<I", stream.read(4))[0] or not path.is_file():
                    raise Failure(5, "샘플 생성 실패")
                paths.append(str(path))
    result = {"samples": paths}
    if references:
        return {**result, "reference_frames": reference_frames}
    return result
