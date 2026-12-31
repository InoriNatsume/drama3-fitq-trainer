"""Binary Say-A sessions shared by cache generation, verification and sampling."""

from __future__ import annotations

import struct
import subprocess
from collections import deque
from contextlib import contextmanager, suppress
from tempfile import TemporaryFile
from typing import TYPE_CHECKING

from drama_trainer.config import EXIT_RUNTIME, Failure

if TYPE_CHECKING:
    from torch import Tensor

    from .runtime import Run


class Stream:
    def __init__(self, proc):
        self.proc = proc

    def send(self, *chunks: bytes):
        try:
            for data in chunks:
                self.proc.stdin.write(data)
            self.proc.stdin.flush()
        except OSError as exc:
            raise BrokenPipeError from exc

    def read(self, n: int) -> bytearray:
        try:
            data = self.proc.stdout.read(n)
        except OSError as exc:
            raise BrokenPipeError from exc
        if len(data) != n:
            raise EOFError("Say-A가 응답을 완료하지 못했습니다.")
        return bytearray(data)

    def tensor(self, dtype, *shape: int) -> Tensor:
        import torch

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
    stage = {
        "sample": "sample",
        "clone": "sample",
        "serve": "sample",
        "joint_eval": "verify",
    }.get(mode, "cache")
    # A third pipe can fill while Python blocks on a binary response.
    with TemporaryFile() as errors:

        def failure(message):
            errors.seek(0)
            tail = b"".join(deque(errors, maxlen=20)).decode("utf-8", errors="replace")
            return Failure(
                EXIT_RUNTIME,
                message,
                stage=stage,
                component="say_a.bridge",
                stderr_tail=tail.rstrip("\r\n"),
            )

        try:
            proc = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors
            )
        except OSError as exc:
            raise failure("Say-A를 시작하지 못했습니다.") from exc

        with proc:
            try:
                yield Stream(proc)
                try:
                    proc.stdin.close()
                except OSError as exc:
                    raise BrokenPipeError from exc
            except (EOFError, BrokenPipeError, Failure) as exc:
                # Reap the child before reading its final diagnostics.
                with suppress(OSError):
                    proc.stdin.close()
                proc.stdout.close()
                try:
                    code = proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    code = proc.wait()
                if isinstance(exc, Failure):
                    if not code:
                        raise
                    raise failure(exc.message) from exc
                raise failure("Say-A가 응답을 완료하지 못했습니다.") from exc
            else:
                if proc.wait():
                    raise failure("Say-A 실행이 실패했습니다.")
            finally:
                if proc.poll() is None:
                    proc.terminate()
