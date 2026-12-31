"""Stream recordings through separate Codec and Backbone processes on Colab."""

import json
import struct
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from .dataset import validate
from .runtime import Failure, Run, atomic, digest, signature, write_json
from .tower import Shape


class Stream:
    def __init__(self, proc):
        self.proc = proc

    def send(self, *chunks: bytes):
        for data in chunks:
            self.proc.stdin.write(data)
        self.proc.stdin.flush()

    def read(self, n: int) -> bytearray:
        data = self.proc.stdout.read(n)
        if len(data) != n:
            raise Failure(5, "Say-A가 응답을 완료하지 못했습니다.")
        return bytearray(data)

    def tensor(self, dtype, *shape: int) -> Tensor:
        count = 1
        for size in shape:
            count *= size
        return torch.frombuffer(self.read(count * dtype.itemsize), dtype=dtype).reshape(
            shape
        )


def packet(content: bytes) -> bytes:
    return struct.pack("<I", len(content)) + content


@contextmanager
def bridge(run: Run, mode: str, *args: str):
    command = [
        str(run.bridge),
        mode,
        str(run.config.model_dir),
        str(run.limit),
        str(run.speaker),
        *args,
    ]
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as proc:
        try:
            yield Stream(proc)
            assert proc.stdin is not None
            proc.stdin.close()
            if proc.wait():
                raise Failure(5, "Say-A 실행이 실패했습니다.")
        finally:
            if proc.poll() is None:
                proc.terminate()


def build_rows(run: Run, limit: int | None = None):
    entries = []
    result = validate(run.config.dataset, entries, limit)
    if result.issues:
        issue = result.issues[0]
        raise Failure(4, f"데이터 오류 {issue.get('line', '-')}행 {issue['reason']}")
    if not run.bridge.is_file():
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


def extract(run: Run, stream: Stream, p: int, frames: Tensor, compare: bool) -> dict:
    n = len(frames)
    values = frames.contiguous().to(torch.int64).numpy()
    data = values.astype("<i8", copy=False).tobytes()
    stream.send(struct.pack("<III", p, n, compare), data)
    hidden = stream.tensor(torch.float32, n - 1, run.shape.dim)
    if not torch.isfinite(hidden).all():
        raise Failure(6, "Backbone 출력에 비정상값이 있습니다.")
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


def cache(
    run: Run, limit: int | None = None, *, codec_from_bridge: Path | None = None
) -> dict:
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
            if key != first:
                continue
            state = torch.load(output, weights_only=True, map_location="cpu")
            if _comparison(output, state) is not None:
                continue
            reference_only = state
        todo[key] = (line, path, text)
    if todo:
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
                if legacy_base:
                    legacy = signature([legacy_base, digest(path), text])
                    source = root / "codes" / (legacy + ".pt")
                    if intact(source):
                        old = torch.load(source, map_location="cpu", weights_only=True)
                        check_frames(run.shape, old["frames"], old["prompt"], run.limit)
                        save_record(
                            encoded, {"frames": old["frames"], "prompt": old["prompt"]}
                        )
                        imported += 1
                        continue
                if encoder is None:
                    encoder = stack.enter_context(bridge(run, "encode"))
                try:
                    p, frames = encode(run, encoder, path, text)
                    save_record(encoded, {"prompt": p, "frames": frames})
                    if i % 25 == 0 or i == len(todo):
                        print(f"codec {i}/{len(todo)}", file=sys.stderr, flush=True)
                except (Failure, BrokenPipeError) as exc:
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
                except (Failure, BrokenPipeError) as exc:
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
