"""Colab training, checkpoint recovery and Say-A sampling."""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import NoReturn

from .config import ConfigError, load_config
from .dataset import validate
from .doctor import diagnose


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        # argparse may include raw argument values in the original message.
        raise ConfigError(
            "명령 또는 옵션을 확인하세요. 도움말은 drama-trainer --help 입니다."
        )


def _parser() -> Parser:
    common = Parser(add_help=False, allow_abbrev=False)
    common.add_argument("--config", type=Path, required=True, help="TOML 설정 경로")
    common.add_argument("--audio-dir", help="WAV 디렉터리")
    common.add_argument("--metadata", help="CSV 경로")
    common.add_argument("--json", action="store_true", help="결과를 JSON으로 출력")

    parser = Parser(prog="drama-trainer", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "doctor", parents=[common], allow_abbrev=False, help="실행 환경 검사"
    )
    dataset = commands.add_parser("dataset", help="데이터 검사")
    dataset.add_subparsers(required=True).add_parser(
        "validate", parents=[common], allow_abbrev=False, help="CSV와 WAV 검사"
    )
    for name in (
        "cache",
        "verify",
        "train",
        "resume",
        "sample",
        "export",
        "status",
        "benchmark",
        "replay",
    ):
        cmd = commands.add_parser(name, parents=[common], allow_abbrev=False)
        cmd.add_argument("--model-dir", type=Path)
        cmd.add_argument("--bridge", type=Path, default=Path("build/drama_bridge"))
        if name == "cache":
            cmd.add_argument("--limit", type=int)
            cmd.add_argument(
                "--codec-from-bridge",
                type=Path,
                help="Codec 캐시를 생성한 기존 실행 파일 경로 (32층 캐시 생성 시)",
            )
        if name == "benchmark":
            cmd.add_argument("--steps", type=int, default=3)
            cmd.add_argument("--batch", type=int)
            cmd.add_argument("--rank", type=int)
            lengths = cmd.add_mutually_exclusive_group()
            lengths.add_argument("--longest", action="store_true")
            lengths.add_argument(
                "--mixed",
                action="store_true",
                help="첫 epoch에서 분할 후 패딩이 가장 많은 배치",
            )
            cmd.add_argument(
                "--profile", action="store_true", help="GPU 구간과 전문가 배정 기록"
            )
        if name == "replay":
            cmd.add_argument("--first", type=int, required=True)
            cmd.add_argument("--last", type=int, required=True)
            cmd.add_argument("--lr-scale", type=float, default=1.0)
        if name in ("train", "resume"):
            cmd.add_argument("--epochs", type=int)
            cmd.add_argument("--max-steps", type=int)
            cmd.add_argument("--dry-run", action="store_true")
            cmd.add_argument("--non-interactive", action="store_true")
        if name == "resume":
            source = cmd.add_mutually_exclusive_group(required=True)
            source.add_argument("--latest", action="store_true")
            source.add_argument("--checkpoint", type=Path)
        if name in ("sample", "export"):
            source = cmd.add_mutually_exclusive_group()
            source.add_argument("--adapter", type=Path)
            source.add_argument("--step", type=int)
            if name == "sample":
                source.add_argument("--base", action="store_true")
            else:
                cmd.add_argument("--adapter-only", action="store_true")
    return parser


def _latest_checkpoint(out: Path) -> Path | None:
    return max(out.glob("step-[0-9]*.pt"), default=None)


def _latest_adapter(out: Path) -> Path | None:
    checkpoint = _latest_checkpoint(out)
    if checkpoint:
        return out / f"adapter-{checkpoint.stem[5:]}.safetensors"
    if (out / "run.json").exists():
        return None  # The first checkpoint did not commit yet.
    return max(out.glob("adapter-*.safetensors"), default=None)


def _status(out: Path) -> dict:
    path = out / "status.json"
    checkpoint = _latest_checkpoint(out)
    status = json.loads(path.read_bytes()) if path.is_file() else {}
    if checkpoint and status.get("step") != int(checkpoint.stem[5:]):
        # Colab may have stopped between committing the step and writing status.json.
        from .training import read

        status = read(checkpoint).get("status")
        if not status or status.get("step") != int(checkpoint.stem[5:]):
            raise ConfigError("최신 체크포인트의 상태 기록을 확인하세요.")
    if not status:
        raise ConfigError("저장된 학습 상태가 없습니다.")
    return status


def _dispatch(options, config) -> dict:
    cmd = options.command
    out = config.output_dir
    if cmd == "status":
        return _status(out)
    from .cache import cache
    from .experiments import benchmark, replay
    from .runtime import Run, positive
    from .sampling import overlay, synthesize
    from .training import train, verify

    if cmd == "replay":
        return replay(config, options.first, options.last, options.lr_scale)
    if options.model_dir:
        config = replace(config, model_dir=options.model_dir)
    run = Run.open(config, options.bridge)
    if cmd == "benchmark":
        return benchmark(
            run,
            options.steps,
            options.batch,
            options.rank,
            options.longest,
            mixed=options.mixed,
            profile=options.profile,
        )
    if cmd == "cache":
        limit = None if options.limit is None else positive(options.limit, "limit")
        return cache(run, limit, codec_from_bridge=options.codec_from_bridge)
    if cmd == "verify":
        return verify(run)
    if cmd in ("train", "resume"):
        start = None
        if cmd == "resume":
            start = options.checkpoint
            if options.latest:
                start = _latest_checkpoint(out)
                if start is None:
                    raise ConfigError("저장된 체크포인트가 없습니다.")
        return train(
            run,
            epochs=options.epochs,
            max_steps=options.max_steps,
            dry_run=options.dry_run,
            resume=start,
        )
    if cmd == "sample" and options.base:
        return synthesize(run, None)
    adapter = options.adapter
    if options.step is not None:
        adapter = out / f"adapter-{options.step:09d}.safetensors"
    if adapter is None:
        adapter = _latest_adapter(out)
    if not adapter or not adapter.is_file():
        raise ConfigError("저장된 어댑터가 없습니다.")
    if cmd == "sample":
        return synthesize(run, adapter)
    if options.adapter_only:
        if run.split_layer == 32:
            from .sampling import backbone_overlay

            backbone_overlay(run, adapter)
        run.load_adapter(run.tower("cpu"), adapter)
        return {"adapter": str(adapter)}
    target = out / "export" / (adapter.stem + "-bf16.safetensors")
    overlay(run, adapter, target)
    return {"overlay": str(target)}


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    command = "dataset validate" if args[:2] == ["dataset", "validate"] else None
    if args and args[0] in (
        "doctor",
        "cache",
        "verify",
        "benchmark",
        "replay",
        "train",
        "resume",
        "sample",
        "export",
        "status",
    ):
        command = args[0]

    code = 0
    message = None
    report: dict[str, object] = {}
    try:
        options = _parser().parse_args(args)
        config = load_config(
            options.config, audio_dir=options.audio_dir, metadata=options.metadata
        )
        if options.command == "doctor":
            report, resources, inputs = diagnose(config)
            report["resource_errors"] = resources
            report["input_errors"] = inputs
            if resources:
                code, message = 3, "실행 환경을 확인하세요."
            elif inputs:
                code, message = 4, "입력 경로를 확인하세요."
        elif options.command == "dataset":
            result = validate(config.dataset)
            report = result.report()
            if result.issues:
                code, message = 4, "입력 데이터 검사에 실패했습니다."
        else:
            try:
                report = _dispatch(options, config)
            except ImportError:
                code, message = 3, "Colab의 train 의존성을 확인하세요."
            except ConfigError:
                raise
            except (KeyError, ValueError, TypeError):
                code, message = 2, "학습 설정 또는 저장 파일 형식을 확인하세요."
            except Exception as error:
                from .runtime import Failure

                if isinstance(error, Failure):
                    code, message = error.code, str(error)
                elif isinstance(error, OSError):
                    raise
                else:
                    code = 3 if type(error).__name__ == "OutOfMemoryError" else 5
                    message = f"{options.command} 실행 실패 ({type(error).__name__})"
    except ConfigError as error:
        code, message = 2, str(error)
    except OSError:
        code, message = 4, "입력 경로에 접근할 수 없습니다."

    artifacts = [report[k] for k in ("checkpoint", "adapter", "overlay") if k in report]
    samples = report.get("samples")
    if isinstance(samples, list):
        artifacts.extend(samples)
    payload = {
        "schema_version": 1,
        "command": command,
        "run_id": report.get("run_id"),
        "state": "failed" if code else "ok",
        "step": report.get("step"),
        "total_steps": report.get("total_steps"),
        "artifacts": artifacts,
        "error": {"code": code, "message": message} if code else None,
        "report": report,
    }
    if "--json" in args:
        print(json.dumps(payload, ensure_ascii=False))
    else:
        if message:
            print(message, file=sys.stderr)
        if report:
            print(json.dumps(report, ensure_ascii=False, indent=2))
    return code
