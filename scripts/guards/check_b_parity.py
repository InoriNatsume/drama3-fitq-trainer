"""Compare fresh Say-A and standalone outputs on Colab L4 without writing caches."""

import argparse
import gc
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from drama_trainer.backends.drama3.backend import to_legacy_config
from drama_trainer.backends.drama3.codec import Drama3Codec
from drama_trainer.backends.drama3.data.cache import (
    build_rows,
    check_frames,
    encode,
    extract_hidden,
)
from drama_trainer.backends.drama3.prefix import (
    Drama3Tokenizer,
    PrefixExtractor,
    build_training_frames,
)
from drama_trainer.backends.drama3.say_a.bridge import bridge
from drama_trainer.backends.drama3.say_a.runtime import Run
from drama_trainer.config import Failure, load_app_config

MAX_L2 = 0.05
MIN_COSINE = 0.995


def exact(a, b):
    """Count missing positions as mismatches."""
    n = min(len(a), len(b))
    return (a[:n] == b[:n]).sum().item() / max(a.numel(), b.numel())


def similarity(ref, actual):
    ref, actual = ref.float().flatten(), actual.float().flatten()
    if not torch.isfinite(actual).all():
        raise ValueError("prefix32 출력에 비정상값이 있습니다.")
    # Preserve unmatched tail energy if the end-to-end frame counts differ.
    n = max(len(ref), len(actual))
    ref = F.pad(ref, (0, n - len(ref)))
    actual = F.pad(actual, (0, n - len(actual)))
    return {
        "relative_l2": ((actual - ref).norm() / ref.norm().clamp_min(1e-12)).item(),
        "cosine": F.cosine_similarity(ref, actual, dim=0).item(),
    }


def waveform(codec, codes):
    pcm = codec.decode_codes(codes)
    finite = bool(torch.isfinite(pcm).all())
    peak = pcm.abs().max().item() if finite and pcm.numel() else None
    return {
        "samples": pcm.numel(),
        "peak": peak,
        "sane": pcm.shape == (len(codes) * codec.cfg.hop_length,)
        and peak is not None
        and 0 < peak <= 1,
    }


def compare(run, rows, mode):
    with bridge(run, "encode") as stream:
        reference = [encode(run, stream, path, text) for _, path, text, _ in rows]
    with bridge(run, "prefix32") as stream:
        hidden = [extract_hidden(run, stream, p, f, False) for p, f in reference]

    root = run.config.model_dir
    codec = Drama3Codec.from_model_dir(root, device="cuda", dtype=torch.float32)
    tokenizer = Drama3Tokenizer(root)
    results, native = [], []
    for (line, path, text, _), (p, ref) in zip(rows, reference, strict=True):
        codes = codec.encode_wav(path)
        frames, q = build_training_frames(
            tokenizer,
            run.shape,
            text,
            codes.cpu(),
            speaker=run.speaker,
            limit=run.limit,
        )
        check_frames(run.shape, frames, q, run.limit)
        native.append(frames)
        results.append(
            {
                "line": line,
                "prompt_exact": exact(ref[:p, 0], frames[:q, 0]),
                "q0_exact": exact(ref[p:-1, 1], frames[q:-1, 1]),
                "q1_q9_exact": exact(ref[p:-1, 2:], frames[q:-1, 2:]),
                "waveform": waveform(codec, codes),
                "say_a_frames": len(ref),
                "native_frames": len(frames),
            }
        )
        del codes
    del codec
    gc.collect()
    torch.cuda.empty_cache()

    extractor = PrefixExtractor(root, device="cuda", split_layer=32, expert_mode=mode)
    for name, inputs in (
        ("isolated", [f for _, f in reference]),
        ("end_to_end", native),
    ):
        states = extractor.extract_many(inputs, chunk_size=16)
        for row, ref, state in zip(results, hidden, states, strict=True):
            if name == "isolated" and state.shape != ref.shape:
                raise ValueError("동일 프레임의 prefix32 출력 크기가 다릅니다.")
            row[name] = similarity(ref, state)
    return results


def passed(row):
    return (
        row["prompt_exact"] == 1
        and row["isolated"]["relative_l2"] <= MAX_L2
        and row["isolated"]["cosine"] >= MIN_COSINE
    )


def report(rows, destination):
    ok = all(passed(row) for row in rows)
    output = sys.stderr if destination == "-" else sys.stdout
    print(
        " CSV |  prompt |      q0 |  q1..q9 | WAV samples | isolated L2 / cosine | end-to-end L2 / cosine | gate",
        file=output,
    )
    for row in rows:
        wav, iso, full = row["waveform"], row["isolated"], row["end_to_end"]
        print(
            f"{row['line']:4} | {row['prompt_exact']:7.2%} | {row['q0_exact']:7.2%} | "
            f"{row['q1_q9_exact']:7.2%} | {wav['samples']:7} {'OK' if wav['sane'] else 'BAD':>3} | "
            f"{iso['relative_l2']:9.6f} / {iso['cosine']:8.6f} | "
            f"{full['relative_l2']:11.6f} / {full['cosine']:8.6f} | "
            f"{'PASS' if passed(row) else 'FAIL'}",
            file=output,
        )
    if destination:
        data = json.dumps({"passed": ok, "rows": rows}, allow_nan=False, indent=2)
        if destination == "-":
            print(data)
        else:
            Path(destination).write_text(data + "\n", encoding="utf-8")
    return 0 if ok else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--bridge", type=Path, default=Path("build/drama_bridge"))
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument(
        "--json",
        nargs="?",
        const="-",
        metavar="PATH",
        help="JSON path (default stdout)",
    )
    args = parser.parse_args()
    try:
        config = load_app_config(args.config)
        if args.limit < 1 or config.adapter.backbone_suffix_layers != 8:
            raise ValueError("양수 --limit과 32층 분할 설정이 필요합니다.")
        if not args.bridge.is_file() or not torch.cuda.is_available():
            raise ValueError("Say-A 브리지와 CUDA GPU가 필요합니다.")
        run = Run.open(to_legacy_config(config), args.bridge)
        rows = build_rows(run, args.limit)
        return report(compare(run, rows, config.kernel.expert_mode), args.json)
    except (Failure, OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"FAIL {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
