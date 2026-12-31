"""Model identity, training settings and atomic files for a Colab run."""

import hashlib
import json
import math
import os
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .config import Config, ConfigError
from .tower import AudioTower, LoRA, Shape


class Failure(Exception):
    def __init__(self, code: int, reason: str):
        super().__init__(reason)
        self.code = code


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def signature(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


@contextmanager
def atomic(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        part = Path(f.name)
    try:
        yield part
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)


def write_json(path: Path, data: object) -> None:
    with atomic(path) as tmp:
        tmp.write_text(
            json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )


def positive(n: object, name: str, minimum: int = 1) -> int:
    if type(n) is not int or n < minimum:
        raise ConfigError(f"{name} 설정을 확인하세요.")
    return n


def numeric(n: object, name: str, minimum: float = 0) -> float:
    if (
        isinstance(n, bool)
        or not isinstance(n, (int, float))
        or not math.isfinite(n)
        or n < minimum
    ):
        raise ConfigError(f"{name} 설정을 확인하세요.")
    return float(n)


@dataclass
class Run:
    config: Config
    bridge: Path
    limit: int
    speaker: int
    shape: Shape
    manifest: dict
    shards: list[Path]
    identity: str
    revision: str

    @classmethod
    def open(cls, config: Config, bridge: Path) -> "Run":
        sec = config.sections
        if any(not isinstance(v, dict) for v in sec.values()):
            raise ConfigError("설정 테이블 형식 오류")
        ds, model, cache = (sec.get(k, {}) for k in ("dataset", "model", "cache"))
        if (
            ds.get("style_caption")
            or ds.get("deduplicate")
            or ds.get("validation_fraction", 0) != 0
        ):
            raise ConfigError("현재 학습은 원문과 전체 행을 사용합니다.")
        if (
            model.get("precision", "bf16") != "bf16"
            or cache.get("hidden_dtype", "bf16") != "bf16"
        ):
            raise ConfigError("BF16 설정이 필요합니다.")
        limit = positive(ds.get("max_seq_len", 1024), "max_seq_len", 3)
        if limit > 65536 or str(ds.get("speaker", "0")) not in {
            str(i) for i in range(16)
        }:
            raise ConfigError("max_seq_len 또는 speaker 설정 오류")
        speaker = int(ds.get("speaker", 0))
        root = config.model_dir
        revision = model.get("revision", "")
        try:
            cfg = root / "config.json"
            shape = Shape.from_config(json.loads(cfg.read_bytes()))
            index = root / "fitq_manifest.json"
            manifest = json.loads(index.read_bytes())
            if manifest["format"] != "FITQ" or manifest["version"] != 2:
                raise ValueError
            shards = []
            for item in manifest["meta"]["shards"]:
                name = item if isinstance(item, str) else item["file"]
                if Path(name).name != name or not name.endswith(".safetensors"):
                    raise ValueError
                shards.append(root / name)
            base = [
                cfg,
                index,
                root / "tokenizer.json",
                root / "drama3_codec.safetensors",
                *shards,
            ]
            identity = signature([revision, [(p.name, digest(p)) for p in base]])
        except (KeyError, OSError, ValueError, TypeError, ZeroDivisionError) as exc:
            raise Failure(
                5, "model.cache_dir의 FITQ 2.0 파일 구성을 확인하세요."
            ) from exc
        return cls(
            config,
            bridge.resolve(),
            limit,
            speaker,
            shape,
            manifest,
            shards,
            identity,
            revision,
        )

    @property
    def split_layer(self) -> int:
        section = self.config.sections.get("lora", {})
        suffix = positive(
            section.get("backbone_suffix_layers", 0), "lora.backbone_suffix_layers", 0
        )
        if suffix not in (0, 8):
            raise ConfigError("lora.backbone_suffix_layers는 0 또는 8이어야 합니다.")
        expected = "joint" if suffix else "audio_tower"
        if section.get("target", expected) != expected:
            raise ConfigError(
                f'현재 층 수에는 lora.target = "{expected}"가 필요합니다.'
            )
        return 40 - suffix

    def tuning(self) -> LoRA:
        section = self.config.sections.get("lora", {})
        tower = ["tower_attn", "tower_mlp"]
        backbone = ["backbone_attn", "backbone_shared_mlp"]
        joint = self.split_layer == 32
        allowed = backbone + tower if joint else tower
        groups = section.get("groups", allowed)
        if (
            not isinstance(groups, list)
            or not groups
            or any(k not in allowed for k in groups)
            or not any(k in tower for k in groups)
            or (joint and not any(k in backbone for k in groups))
        ):
            raise ConfigError("lora.groups 설정 오류")
        if section.get("precision", "fp32") != "fp32":
            raise ConfigError("현재 학습은 FP32 LoRA를 지원합니다.")
        rank = positive(section.get("rank", 16), "rank")
        alpha = numeric(section.get("alpha", 32), "alpha")
        drop = numeric(section.get("dropout", 0.05), "dropout")
        if drop >= 1 or alpha <= 0:
            raise ConfigError("LoRA alpha 또는 dropout 설정 오류")
        return LoRA(rank, alpha, drop, tuple(groups))

    def tower(self, device: str) -> AudioTower:
        tuning = self.tuning()
        groups = defaultdict(list)
        weights = {}
        try:
            for name, record in self.manifest["tensors"].items():
                if name.startswith("audio_decoder"):
                    if record["kind"] != "exact" or not 0 <= record["shard"] < len(
                        self.shards
                    ):
                        raise ValueError
                    groups[record["shard"]].append((name, record))
            for shard, entries in groups.items():
                with safe_open(
                    str(self.shards[shard]), framework="pt", device="cpu"
                ) as f:
                    for name, record in entries:
                        tensor = f.get_tensor(record["parts"]["data"])
                        if tensor.dtype != torch.bfloat16:
                            raise ValueError
                        weights[name] = tensor.reshape(record["shape"]).to(device)
            return AudioTower(
                self.shape,
                weights,
                tuning,
                self.config.sections.get("training", {}).get(
                    "gradient_checkpointing", True
                ),
            )
        except (KeyError, ValueError, IndexError, TypeError) as exc:
            raise Failure(
                5, "FITQ Audio Tower 가중치 구조가 일치하지 않습니다."
            ) from exc

    def model(self, device: str) -> torch.nn.Module:
        if self.split_layer == 40:
            return self.tower(device)
        from .backbone import BackboneSuffix
        from .joint import JointModel

        tower = self.tower(device)
        backbone = BackboneSuffix.from_run(self, device, self.split_layer)
        return JointModel(backbone, tower)

    def adapter_metadata(self) -> dict[str, str]:
        q = self.shape.n_head * self.shape.head_dim
        kv = self.shape.n_local_heads * self.shape.head_dim
        metadata = {
            "format": "drama3-lora-v1",
            "base": self.identity,
            "revision": self.revision,
            "tuning": json.dumps(asdict(self.tuning()), sort_keys=True),
            "shape": json.dumps(asdict(self.shape), sort_keys=True),
            "qkv_order": "q,gate,k,v",
            "qkv_offsets": json.dumps([0, q, 2 * q, 2 * q + kv, 2 * q + 2 * kv]),
        }
        if self.split_layer == 32:
            metadata.update(
                format="drama3-joint-lora-v1",
                split_layer=str(self.split_layer),
                semantic_order="eos,q0",
            )
        return metadata

    def save_adapter(self, tower: torch.nn.Module, path: Path) -> None:
        state = {k: v.detach().cpu().contiguous() for k, v in tower.named_parameters()}
        self._check_adapter(state)
        with atomic(path) as tmp:
            save_file(
                state,
                str(tmp),
                metadata=self.adapter_metadata(),
            )

    def _check_adapter(self, state: dict[str, torch.Tensor]) -> None:
        roots = {"backbone", "tower"} if self.split_layer == 32 else {"blocks"}
        if {key.partition(".")[0] for key in state} != roots:
            raise Failure(5, "학습 대상과 어댑터 구성이 다릅니다.")
        rank = self.tuning().rank
        for key, value in state.items():
            prefix, _, factor = key.rpartition(".")
            if (
                factor not in ("a", "b")
                or value.dtype != torch.float32
                or value.ndim != 2
                or value.size(0 if factor == "a" else 1) != rank
                or f"{prefix}.a" not in state
                or f"{prefix}.b" not in state
                or not torch.isfinite(value).all()
            ):
                raise Failure(5, "유효한 FP32 LoRA 파라미터가 필요합니다.")

    def adapter_state(self, path: Path) -> dict[str, torch.Tensor]:
        with safe_open(str(path), framework="pt", device="cpu") as f:
            if f.metadata() != self.adapter_metadata():
                raise Failure(5, "어댑터와 원본 모델 또는 LoRA 설정이 다릅니다.")
            keys = f.keys()
            state = {k: f.get_tensor(k) for k in keys}
        self._check_adapter(state)
        return state

    def load_adapter(self, tower: torch.nn.Module, path: Path) -> None:
        state = self.adapter_state(path)
        if self.split_layer == 32 and isinstance(tower, AudioTower):
            # The native sampler applies backbone deltas separately.
            state = {
                k.removeprefix("tower."): v
                for k, v in state.items()
                if k.startswith("tower.")
            }
        tower.load_state_dict(state, strict=True)
