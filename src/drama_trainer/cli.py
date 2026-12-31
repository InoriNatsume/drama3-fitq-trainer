"""Colab training, checkpoint recovery and Say-A sampling."""

import argparse
import json
import sys
from pathlib import Path
from typing import NoReturn

from .backends.drama3 import register_drama3_backend, to_legacy_config
from .backends.drama3.data.dataset import validate
from .backends.drama3.say_a.doctor import diagnose
from .config import (
    EXIT_CONFIG,
    EXIT_ENV,
    EXIT_INPUT,
    EXIT_OK,
    EXIT_RUNTIME,
    AppConfig,
    ConfigError,
    Failure,
    load_app_config,
    load_stage_report,
)
from .core.registry import get_backend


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
        "run",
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
        if name in ("run", "train", "resume"):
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
        from .core.loop import read

        status = read(checkpoint).get("status")
        if not status or status.get("step") != int(checkpoint.stem[5:]):
            raise ConfigError("최신 체크포인트의 상태 기록을 확인하세요.")
    if not status:
        raise ConfigError("저장된 학습 상태가 없습니다.")
    return status


def _pipeline_summary(config: AppConfig, stages, dry_run: bool) -> dict:
    out = Path(config.training.output_dir)
    return {
        "dry_run": dry_run,
        "stages": {name: entry.status for name, entry in stages.items()},
        "resolved_config": (out / "resolved-config.toml").as_posix(),
        "stage_report": (out / "stage-report.json").as_posix(),
    }


def _dispatch(options, config: AppConfig) -> dict:
    cmd = options.command
    out = Path(config.training.output_dir)
    if cmd == "status":
        return _status(out)

    from .core import register_builtins

    register_builtins()
    register_drama3_backend()
    backend = get_backend("drama3")
    if cmd == "run":
        from .core.pipeline import run_pipeline

        plan = run_pipeline(
            config,
            backend,
            dry_run=options.dry_run,
            bridge=options.bridge,
            non_interactive=options.non_interactive,
        )
        return _pipeline_summary(config, plan.stages, options.dry_run)

    if cmd == "replay":
        from .core.benchmark import replay_run

        return replay_run(
            backend,
            config,
            first=options.first,
            last=options.last,
            lr_scale=options.lr_scale,
        )
    if cmd == "benchmark":
        from .core.benchmark import benchmark_run

        return benchmark_run(
            backend,
            config,
            bridge=options.bridge,
            steps=options.steps,
            batch=options.batch,
            rank=options.rank,
            longest=options.longest,
            mixed=options.mixed,
            profile=options.profile,
        )
    if cmd == "cache":
        if options.limit is not None and options.limit < 1:
            raise ConfigError("limit 설정을 확인하세요.")
        return backend.build_cache(
            config,
            bridge=options.bridge,
            limit=options.limit,
            codec_from_bridge=options.codec_from_bridge,
        ).outputs
    if cmd == "verify":
        return backend.verify(config, bridge=options.bridge).outputs
    if cmd in ("train", "resume"):
        from .core.loop import train_run

        start = None
        if cmd == "resume":
            start = options.checkpoint
            if options.latest:
                start = _latest_checkpoint(out)
                if start is None:
                    raise ConfigError("저장된 체크포인트가 없습니다.")
        return train_run(
            backend,
            config,
            bridge=options.bridge,
            max_steps=options.max_steps,
            dry_run=options.dry_run,
            non_interactive=options.non_interactive,
            resume_checkpoint=start,
        )
    if cmd == "sample" and options.base:
        return backend.sample(config, bridge=options.bridge, base=True).outputs
    adapter = options.adapter
    if options.step is not None:
        adapter = out / f"adapter-{options.step:09d}.safetensors"
    if adapter is None:
        adapter = _latest_adapter(out)
    if not adapter or not adapter.is_file():
        raise ConfigError("저장된 어댑터가 없습니다.")
    if cmd == "sample":
        return backend.sample(config, bridge=options.bridge, adapter=adapter).outputs
    return backend.export(
        config,
        bridge=options.bridge,
        adapter=adapter,
        adapter_only=options.adapter_only,
    ).outputs


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    command = "dataset validate" if args[:2] == ["dataset", "validate"] else None
    if args and args[0] in (
        "run",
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

    code = EXIT_OK
    message = None
    config = None
    report: dict[str, object] = {}
    try:
        options = _parser().parse_args(args)
        config = load_app_config(
            options.config,
            audio_dir=options.audio_dir,
            metadata=options.metadata,
            model_dir=getattr(options, "model_dir", None),
            epochs=getattr(options, "epochs", None),
        )
        if options.command == "doctor":
            report, resources, inputs = diagnose(to_legacy_config(config))
            report["resource_errors"] = resources
            report["input_errors"] = inputs
            if resources:
                code, message = EXIT_ENV, "실행 환경을 확인하세요."
            elif inputs:
                code, message = EXIT_INPUT, "입력 경로를 확인하세요."
        elif options.command == "dataset":
            result = validate(to_legacy_config(config).dataset)
            report = result.report()
            if result.issues:
                code, message = EXIT_INPUT, "입력 데이터 검사에 실패했습니다."
        else:
            report = _dispatch(options, config)
    except Failure as error:
        code, message = error.code, str(error)
        if command == "run" and config is not None:
            path = Path(config.training.output_dir) / "stage-report.json"
            try:
                saved = load_stage_report(path)
            except Failure:
                pass  # Preserve the original failure if the report is unreadable.
            else:
                report = _pipeline_summary(config, saved.stages, options.dry_run)
    except ConfigError as error:
        code, message = EXIT_CONFIG, str(error)
    except ImportError:
        code, message = EXIT_ENV, "Colab의 train 의존성을 확인하세요."
    except (KeyError, ValueError, TypeError):
        code, message = EXIT_CONFIG, "학습 설정 또는 저장 파일 형식을 확인하세요."
    except OSError:
        code, message = EXIT_INPUT, "입력 경로에 접근할 수 없습니다."
    except Exception as error:  # noqa: BLE001 - keep private values out of CLI errors
        code = EXIT_ENV if type(error).__name__ == "OutOfMemoryError" else EXIT_RUNTIME
        message = f"{command} 실행 실패 ({type(error).__name__})"

    keys = ("checkpoint", "adapter", "overlay", "resolved_config", "stage_report")
    artifacts = [report[k] for k in keys if k in report]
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
        if command == "run" and report:
            print("run --dry-run" if report["dry_run"] else "run")
            for name, status in report["stages"].items():
                print(f"  {name}: {status}")
            print(report["resolved_config"])
            print(report["stage_report"])
        elif report:
            print(json.dumps(report, ensure_ascii=False, indent=2))
    return code
