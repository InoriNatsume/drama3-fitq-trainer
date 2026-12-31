"""Cache training frames and frozen states in two independent phases."""

import gc
import json
import struct
import sys
from contextlib import ExitStack
from pathlib import Path

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from drama_trainer.config import ConfigError, Failure, expert_mode

from ..model.tower import Shape
from ..say_a.bridge import Stream, bridge, packet
from ..say_a.runtime import Run, atomic, digest, signature, write_json
from .dataset import validate


def _backend(run: Run) -> str:
    return run.config.sections.get("cache", {}).get("backend", "say_a")


def cache_device(run: Run) -> str:
    return "cuda" if _backend(run) == "say_a" or torch.cuda.is_available() else "cpu"


def build_rows(run: Run, limit: int | None = None):
    entries = []
    result = validate(run.config.dataset, entries, limit)
    if result.issues:
        issue = result.issues[0]
        raise Failure(4, f"데이터 오류 {issue.get('line', '-')}행 {issue['reason']}")
    if (_backend(run) == "say_a" or run.split_layer != 32) and not run.bridge.is_file():
        raise Failure(3, "build/drama_bridge가 필요합니다.")
    # Codec protocol v2 is independent of the implementation of suffix training.
    # Bump when tokenization, audio preprocessing or frame layout changes.
    base = signature(
        ["codec-v2", run.identity, run.limit, run.speaker]
        if run.split_layer == 32
        else ["cache-v1", run.identity, digest(run.bridge), run.limit, run.speaker]
    )
    return [
        (line, path, text, signature([base, digest(path), text]))
        for line, path, text in entries
    ]


def check_frames(cfg: Shape, frames: Tensor, p: int, limit: int) -> None:
    if (
        frames.ndim != 2
        or frames.size(1) != cfg.num_codebooks + 1
        or frames.dtype != torch.long
    ):
        raise Failure(4, "입력 행렬 형식 오류")
    if not (
        0 < p < len(frames) - 1
        and len(frames) <= limit
        and frames[-1, 0].item() == cfg.eos_token_id
    ):
        raise Failure(4, "Prompt 또는 EOS 경계 오류")
    audio = frames[p:-1]
    if (
        cfg.semantic(frames[:p]).any()
        or (audio[:, 1:] < 0).any()
        or (audio[:, 1:] >= cfg.vocab_size).any()
        or (audio[:, 0] != audio[:, 1] + cfg.semantic_start_token_id).any()
    ):
        raise Failure(4, "정답 코드 범위 또는 프레임 정렬 오류")


def save_record(path: Path, record: dict) -> None:
    with atomic(path) as tmp, tmp.open("wb") as file:
        torch.save(record, file)
    write_json(path.with_suffix(".sha256.json"), digest(path))


def intact(path: Path) -> bool:
    try:
        return json.loads(path.with_suffix(".sha256.json").read_bytes()) == digest(path)
    except (ValueError, OSError):
        return False


def state_path(run: Run, key: str) -> Path:
    if run.split_layer == 32:
        return (
            run.config.cache_dir
            / "prefix32"
            / (signature(["prefix32-v2", key]) + ".pt")
        )
    return run.config.cache_dir / (key + ".pt")


def cached_rows(run: Run, limit: int | None = None) -> tuple[list[Path], str]:
    rows = build_rows(run, limit)
    paths = [state_path(run, key) for _, _, _, key in rows]
    fingerprint = []
    for (line, _, _, key), path in zip(rows, paths, strict=True):
        if not intact(path):
            raise Failure(4, f"CSV {line}행의 캐시가 없거나 손상되었습니다.")
        fingerprint.append(
            (key, json.loads(path.with_suffix(".sha256.json").read_bytes()))
        )
    return paths, signature(fingerprint)


def _comparison(path: Path, state: dict) -> dict | None:
    # Keep inline references in existing archives, including their exact hashes.
    keys = ["reference"]
    if state.get("split_layer") == 32:
        keys.extend(("native_hidden", "semantic_reference"))
    if all(k in state for k in keys):
        return state
    sidecar = path.with_suffix(".reference.pt")
    if intact(sidecar):
        data = torch.load(sidecar, weights_only=True, map_location="cpu")
        if data.get("state_sha256") == digest(path) and all(k in data for k in keys):
            return {**state, **{k: data[k] for k in keys}}
    return None


def comparison_record(run: Run) -> dict:
    paths, _ = cached_rows(run, 1)
    path = paths[0]
    state = torch.load(path, weights_only=True, map_location="cpu")
    result = _comparison(path, state)
    if result is None and _backend(run) == "native" and run.split_layer == 32:
        # Verify the suffix against Say-A's own prefix, without replacing the
        # training state or tying a reference sidecar to a different prefix.
        if not run.bridge.is_file():
            raise Failure(3, "verify에 build/drama_bridge가 필요합니다.")
        p, frames = state["prompt"], state["frames"]
        check_frames(run.shape, frames, p, run.limit)
        with bridge(run, "prefix32") as stream:
            return extract(run, stream, p, frames, True)
    if result is None:
        raise Failure(
            4, "첫 발화 비교용 캐시가 필요합니다. cache --limit 1을 실행하세요."
        )
    return result


def encode(run: Run, stream: Stream, path: Path, text: str) -> tuple[int, Tensor]:
    audio = path.read_bytes()
    stream.send(packet(text.encode("utf-8")), packet(audio))
    p, total = struct.unpack("<II", stream.read(8))
    if not 0 < p < total <= run.limit:
        raise Failure(4, "입력 길이 오류")
    frames = stream.tensor(torch.long, total, 11)
    check_frames(run.shape, frames, p, run.limit)
    return p, frames


def extract_hidden(
    run: Run, stream: Stream, p: int, frames: Tensor, compare: bool
) -> Tensor:
    n = len(frames)
    values = frames.contiguous().to(torch.int64).numpy()
    data = values.astype("<i8", copy=False).tobytes()
    stream.send(struct.pack("<III", p, n, compare), data)
    hidden = stream.tensor(torch.float32, n - 1, run.shape.dim)
    if not torch.isfinite(hidden).all():
        raise Failure(6, "Backbone 출력에 비정상값이 있습니다.")
    return hidden


def extract(run: Run, stream: Stream, p: int, frames: Tensor, compare: bool) -> dict:
    n = len(frames)
    hidden = extract_hidden(run, stream, p, frames, compare)
    record = {"prompt": p, "frames": frames, "hidden": hidden.bfloat16()}
    if run.split_layer == 32:
        record["split_layer"] = 32
    if compare:
        reference = stream.tensor(torch.float32, n - p, run.shape.dim)
        if run.split_layer == 32:
            record["native_hidden"] = reference
            record["semantic_reference"] = stream.tensor(
                torch.float32, n - p, run.shape.vocab_size + 1
            )
        logits = stream.tensor(torch.float32, n - p, 9, run.shape.vocab_size)
        if run.split_layer == 40 and not torch.equal(hidden[p - 1 :], reference):
            raise Failure(6, "Say-A 생성 구간과 전체 상태가 다릅니다.")
        record["reference"] = logits[:-1].clone()
    return record


def _import_codes(run: Run, base: str, path: Path, text: str, encoded: Path) -> bool:
    legacy = signature([base, digest(path), text])
    source = run.config.cache_dir / "codes" / (legacy + ".pt")
    if not intact(source):
        return False
    old = torch.load(source, map_location="cpu", weights_only=True)
    check_frames(run.shape, old["frames"], old["prompt"], run.limit)
    save_record(encoded, {"frames": old["frames"], "prompt": old["prompt"]})
    return True


def _native_cache(run: Run, todo: dict, reuse: bool, legacy_base: str | None) -> int:
    from ..codec import Drama3Codec
    from ..prefix import Drama3Tokenizer, PrefixExtractor, build_training_frames

    device = cache_device(run)
    root = run.config.cache_dir
    codes = root / "codec-v2"
    imported = 0
    codec = None
    for key, (line, path, text) in todo.items():
        encoded = codes / (key + ".pt")
        if reuse and intact(encoded):
            continue
        if legacy_base and _import_codes(run, legacy_base, path, text, encoded):
            imported += 1
            continue
        if codec is None:
            codec = Drama3Codec.from_model_dir(
                run.config.model_dir, device=device, dtype=torch.float32
            )
            tokenizer = Drama3Tokenizer(run.config.model_dir)
        try:
            frames, p = build_training_frames(
                tokenizer,
                run.shape,
                text,
                codec.encode_wav(path).cpu(),
                speaker=run.speaker,
                limit=run.limit,
            )
            check_frames(run.shape, frames, p, run.limit)
        except Failure as exc:
            raise Failure(exc.code, f"CSV {line}행 인코딩 실패. {exc.message}") from exc
        save_record(encoded, {"prompt": p, "frames": frames})

    del codec
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    mode = (
        expert_mode(run.config.sections.get("training", {}))
        if device == "cuda"
        else "dense"
    )
    extractor = PrefixExtractor(
        run.config.model_dir, device=device, split_layer=32, expert_mode=mode
    )
    # Persist each chunk before loading more rows to bound host memory and
    # allow interrupted prefix extraction to resume.
    chunk_size = 128 if device == "cuda" else 16
    keys = list(todo)
    if device == "cuda" and len(keys) > chunk_size:
        keys.sort(key=lambda k: todo[k][1].stat().st_size)
    for start in range(0, len(keys), chunk_size):
        chunk = keys[start : start + chunk_size]
        records = []
        for key in chunk:
            coded = torch.load(
                codes / (key + ".pt"), map_location="cpu", weights_only=True
            )
            check_frames(run.shape, coded["frames"], coded["prompt"], run.limit)
            records.append(coded)
        states = extractor.extract_many(
            [r["frames"] for r in records], chunk_size=chunk_size
        )
        for key, record, hidden in zip(chunk, records, states, strict=True):
            if not torch.isfinite(hidden).all():
                raise Failure(
                    6, f"CSV {todo[key][0]}행 Backbone 출력에 비정상값이 있습니다."
                )
            save_record(
                state_path(run, key),
                {
                    "prompt": record["prompt"],
                    "frames": record["frames"],
                    "hidden": hidden.bfloat16(),
                    "split_layer": 32,
                },
            )
        done = min(start + len(chunk), len(keys))
        if done == len(keys) or done % chunk_size == 0:
            print(f"prefix32 {done}/{len(keys)}", file=sys.stderr, flush=True)
    return imported


def cache(
    run: Run, limit: int | None = None, *, codec_from_bridge: Path | None = None
) -> dict:
    backend = _backend(run)
    if backend == "native" and run.split_layer != 32:
        raise ConfigError('cache.backend = "native"에는 32층 분할이 필요합니다.')
    rows = build_rows(run, limit)
    root = run.config.cache_dir
    reuse = run.config.sections.get("cache", {}).get("reuse", True)
    legacy_base = None
    if codec_from_bridge is not None:
        if run.split_layer != 32 or not reuse or not codec_from_bridge.is_file():
            raise Failure(4, "기존 실행 파일과 32층 캐시 재사용 설정을 확인하세요.")
        legacy_base = signature(
            [
                "cache-v1",
                run.identity,
                digest(codec_from_bridge),
                run.limit,
                run.speaker,
            ]
        )
    imported = 0
    todo = {}
    first = rows[0][3]
    reference_only = None
    for line, path, text, key in rows:
        output = state_path(run, key)
        if key in todo:
            continue
        if reuse and intact(output):
            if backend == "native" or key != first:
                continue
            state = torch.load(output, weights_only=True, map_location="cpu")
            if _comparison(output, state) is not None:
                continue
            reference_only = state
        todo[key] = (line, path, text)
    if todo and backend == "native":
        imported = _native_cache(run, todo, reuse, legacy_base)
    elif todo:
        # Keep completed encodings when either GPU phase is interrupted.
        codes = root / ("codec-v2" if run.split_layer == 32 else "codes")
        with ExitStack() as stack:
            encoder = None
            for i, (key, (line, path, text)) in enumerate(todo.items(), 1):
                if key == first and reference_only is not None:
                    continue
                encoded = codes / (key + ".pt")
                if reuse and intact(encoded):
                    continue
                if legacy_base and _import_codes(run, legacy_base, path, text, encoded):
                    imported += 1
                    continue
                if encoder is None:
                    encoder = stack.enter_context(bridge(run, "encode"))
                try:
                    p, frames = encode(run, encoder, path, text)
                    save_record(encoded, {"prompt": p, "frames": frames})
                    if i % 25 == 0 or i == len(todo):
                        print(f"codec {i}/{len(todo)}", file=sys.stderr, flush=True)
                except Failure as exc:
                    if exc.component == "say_a.bridge":
                        raise
                    raise Failure(
                        4, f"CSV {line}행 인코딩 실패. 대본과 최대 길이를 확인하세요."
                    ) from exc
        with bridge(run, "prefix32" if run.split_layer == 32 else "hidden") as stream:
            for i, key in enumerate(todo, 1):
                coded = (
                    reference_only
                    if key == first and reference_only is not None
                    else torch.load(
                        codes / (key + ".pt"), map_location="cpu", weights_only=True
                    )
                )
                p, frames = coded["prompt"], coded["frames"]
                check_frames(run.shape, frames, p, run.limit)
                try:
                    record = extract(run, stream, p, frames, key == first)
                except Failure as exc:
                    if exc.component == "say_a.bridge":
                        raise
                    raise Failure(
                        getattr(exc, "code", 5), f"CSV {todo[key][0]}행 상태 추출 실패"
                    ) from exc
                path = state_path(run, key)
                if key == first:
                    extra = {
                        k: record.pop(k)
                        for k in ("reference", "native_hidden", "semantic_reference")
                        if k in record
                    }
                    if reference_only is None:
                        save_record(path, record)
                    elif not torch.equal(record["hidden"], reference_only["hidden"]):
                        raise Failure(
                            6, "비교용 출력과 기존 캐시의 Backbone 상태가 다릅니다."
                        )
                    extra["state_sha256"] = digest(path)
                    save_record(path.with_suffix(".reference.pt"), extra)
                else:
                    save_record(path, record)
                if i % 25 == 0 or i == len(todo):
                    print(f"cache {i}/{len(todo)}", file=sys.stderr, flush=True)
    created = len(todo) - int(reference_only is not None)
    stats = {"rows": len(rows), "created": created, "reused": len(rows) - created}
    if backend == "native":
        stats["backend"] = backend
    if codec_from_bridge is not None:
        stats["imported_codes"] = imported
    return stats


def batch(
    records: list[dict],
    cfg: Shape,
    limit: int,
    device: str,
    *,
    split_layer: int = 40,
    verify: bool = True,
) -> tuple[Tensor, Tensor, Tensor]:
    masks = []
    for record in records:
        if record.get("split_layer", 40) != split_layer:
            raise Failure(4, "학습 시작 층과 캐시 출력 위치가 다릅니다.")
        frames, p, hidden = record["frames"], record["prompt"], record["hidden"]
        if verify:
            check_frames(cfg, frames, p, limit)
        if hidden.shape != (len(frames) - 1, cfg.dim) or hidden.dtype != torch.bfloat16:
            raise Failure(4, "캐시 상태 형식 오류")
        mask = torch.zeros(len(frames) - 1, dtype=torch.bool)
        mask[p - 1 : -1] = True
        masks.append(mask)
    h = pad_sequence([r["hidden"] for r in records], batch_first=True)
    f = pad_sequence([r["frames"] for r in records], batch_first=True)
    m = pad_sequence(masks, batch_first=True)
    if torch.device(device).type == "cuda":
        return (
            h.pin_memory().to(device, non_blocking=True),
            f.pin_memory().to(device, non_blocking=True),
            m.pin_memory().to(device, non_blocking=True),
        )
    return h.to(device), f.to(device), m.to(device)
