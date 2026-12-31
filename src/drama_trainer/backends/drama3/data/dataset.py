"""Read-only CSV and PCM checks. Keep every valid row, including duplicates."""

import csv
import hashlib
import struct
import wave
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath

from drama_trainer.config import Dataset


class InputError(ValueError):
    """A stable error identifier, independent of the input contents."""


@dataclass(frozen=True)
class Recording:
    frames: int
    channels: int
    digest: bytes


@dataclass
class Validation:
    rows: int = 0
    valid: int = 0
    frames: int = 0
    longest_frames: int = 0
    stereo: int = 0
    issues: list[dict[str, int | str]] = field(default_factory=list)
    files: set[Path] = field(default_factory=set)
    recordings: set[bytes] = field(default_factory=set)

    def report(self) -> dict[str, object]:
        return {
            "rows": self.rows,
            "valid": self.valid,
            "invalid": self.rows - self.valid,
            "unique_wavs": len(self.files),
            "duplicate_pcm_rows": self.valid - len(self.recordings),
            "mono_rows": self.valid - self.stereo,
            "stereo_rows": self.stereo,
            "seconds": round(self.frames / 44100, 6),
            "longest_seconds": round(self.longest_frames / 44100, 6),
            "issues": self.issues,
        }


def _audio_path(root: Path, value: str) -> Path:
    if not value.strip():
        raise InputError("empty_audio")
    relative = Path(value.replace("\\", "/"))
    if "\0" in value or PureWindowsPath(value).anchor or ".." in relative.parts:
        raise InputError("unsafe_path")
    if relative.suffix.lower() != ".wav":
        raise InputError("expected_wav")
    try:
        path = (root / relative).resolve(strict=True)
    except FileNotFoundError:
        raise InputError("missing_wav") from None
    except (OSError, RuntimeError, ValueError):
        raise InputError("unreadable_path") from None
    if not path.is_relative_to(root):
        raise InputError("unsafe_path")
    if not path.is_file():
        raise InputError("expected_file")
    return path


def _read_audio(path: Path) -> Recording:
    try:
        with wave.open(str(path), "rb") as audio:
            channels = audio.getnchannels()
            frames = audio.getnframes()
            if (
                channels not in (1, 2)
                or audio.getsampwidth() != 2
                or audio.getframerate() != 44100
            ):
                raise InputError("expected_pcm16_44100_mono_or_stereo")
            if not frames:
                raise InputError("empty_wav")

            digest = hashlib.sha256(bytes([channels]))
            remaining = frames
            while remaining:
                count = min(remaining, 65536)
                block = audio.readframes(count)
                if len(block) != count * channels * 2:
                    raise InputError("truncated_wav")
                digest.update(block)
                remaining -= count
            if audio.readframes(1):
                raise InputError("partial_frame")
            return Recording(frames, channels, digest.digest())
    except (OSError, wave.Error, EOFError, struct.error, RuntimeError, OverflowError):
        raise InputError("unreadable_wav") from None


def _check_rows(
    config: Dataset,
    root: Path,
    result: Validation,
    entries: list[tuple[int, Path, str]] | None = None,
    limit: int | None = None,
) -> None:
    with config.metadata.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        if not header or any(
            not name.strip() or n != 1 for name, n in Counter(header).items()
        ):
            raise InputError("invalid_header")
        if config.audio_column not in header or config.text_column not in header:
            raise InputError("missing_column")
        audio_index = header.index(config.audio_column)
        text_index = header.index(config.text_column)

        while limit is None or result.rows < limit:
            line = reader.line_num + 1
            try:
                row = next(reader)
            except StopIteration:
                break
            except csv.Error:
                result.rows += 1
                result.issues.append({"line": line, "reason": "malformed_csv"})
                return
            result.rows += 1
            try:
                if len(row) != len(header):
                    raise InputError("column_count")
                if not row[text_index].strip():
                    raise InputError("empty_text")
                path = _audio_path(root, row[audio_index])
                audio = _read_audio(path)
            except InputError as error:
                result.issues.append({"line": line, "reason": str(error)})
                continue
            result.valid += 1
            if entries is not None:
                entries.append((line, path, row[text_index]))
            result.files.add(path)
            result.recordings.add(audio.digest)
            result.frames += audio.frames
            result.longest_frames = max(result.longest_frames, audio.frames)
            result.stereo += int(audio.channels == 2)
        if result.rows == 0:
            raise InputError("empty_dataset")


def validate(
    config: Dataset,
    entries: list[tuple[int, Path, str]] | None = None,
    limit: int | None = None,
) -> Validation:
    result = Validation()
    try:
        if not config.audio_dir.is_dir():
            raise InputError("missing_audio_dir")
        if not config.metadata.is_file():
            raise InputError("missing_metadata")
        _check_rows(
            config, config.audio_dir.resolve(strict=True), result, entries, limit
        )
    except InputError as error:
        result.issues.append({"reason": str(error)})
    except (OSError, UnicodeError, csv.Error, RuntimeError):
        result.issues.append({"reason": "unreadable_dataset"})
    return result
