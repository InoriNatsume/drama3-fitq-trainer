# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Adapted from Say-A prompt.cpp, copyright 2026 Say-A Contributors.
"""Segment-exact training prompts without reference audio or history."""

import re
from collections.abc import Callable
from pathlib import Path

import torch
from torch import Tensor

from drama_trainer.config import EXIT_ENV, EXIT_INPUT, Failure

from ..model.tower import Shape


def _invalid(message: str) -> Failure:
    return Failure(EXIT_INPUT, message, stage="cache", component="prefix.prompt")


class Drama3Tokenizer:
    """Encode individual prompt segments without automatic BOS/EOS insertion."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        encode_fn: Callable[[str], list[int]] | None = None,
        token_to_id: Callable[[str], int | None] | None = None,
    ):
        if encode_fn is not None:
            self._encode = encode_fn
            self._lookup = token_to_id
            return
        if model_dir is None:
            raise ValueError("model_dir 또는 encode_fn이 필요합니다.")
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise Failure(
                EXIT_ENV,
                "tokenizers 패키지가 필요합니다.",
                stage="cache",
                component="prefix.prompt",
            ) from exc

        tok = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
        # The native tokenizer reads the vocabulary and merges only. Segment
        # boundaries must not be affected by saved batch padding/truncation.
        if getattr(tok, "padding", None) is not None:
            tok.no_padding()
        if getattr(tok, "truncation", None) is not None:
            tok.no_truncation()
        if hasattr(tok, "compile"):
            tok = tok.compile()
        self._encode = lambda text: tok.encode(text, add_special_tokens=False).ids
        self._lookup = tok.token_to_id

    def encode(self, text: str) -> list[int]:
        return self._encode(text)

    def token_to_id(self, tok: str) -> int | None:
        return self._lookup(tok) if self._lookup is not None else None


_RESERVED = re.compile(
    r"<(?:tts_(?:pad|text_bos|text_eod|text_bos_single)|/?(?:tool_call|tool_response|think))>"
)
_SPEAKER = re.compile(r"<\|speaker:(?:[0-9]|1[0-5])\|>")


def _speaker_line(text: str, speaker: int) -> str:
    if not 0 <= speaker <= 15 or not 0 < len(text.encode("utf-8")) <= 1 << 20:
        raise _invalid("대본 길이 또는 화자 번호 오류")
    if _RESERVED.search(text):
        raise _invalid("대본에 예약 토큰이 있습니다.")
    for span in re.finditer(r"\[[^\]\n]*\]", text):
        if "<|" in span[0] or "|>" in span[0]:
            raise _invalid("대괄호 안에는 제어 토큰을 넣을 수 없습니다.")
    # Preserve explicit speakers anywhere in the line, including multiple turns.
    has_speaker = False
    for control in re.finditer(r"<\|", text):
        if _SPEAKER.match(text, control.start()):
            has_speaker = True
        elif not text.startswith("<|audio_separator|>", control.start()):
            raise _invalid("허용되지 않은 제어 토큰 또는 화자 번호입니다.")
    return text if has_speaker else f"<|speaker:{speaker}|> {text}"


def build_training_frames(
    tokenizer: Drama3Tokenizer,
    cfg: Shape,
    text: str,
    codes: Tensor,
    *,
    speaker: int = 0,
    limit: int = 1024,
) -> tuple[Tensor, int]:
    """Reserve one EOS row and truncate only the tail of the recording."""
    if (
        codes.ndim != 2
        or codes.size(1) != cfg.num_codebooks
        or codes.dtype != torch.long
        or not len(codes)
    ):
        raise _invalid("코드 행렬 형식 오류")
    if (
        (codes < 0).any()
        or (codes[:, 0] >= cfg.vocab_size).any()
        or (codes[:, 1:] >= min(1024, cfg.vocab_size)).any()
    ):
        raise _invalid("음성 코드 범위 오류")

    segments = (
        "<|im_start|>system\n",
        "convert the provided text to speech",
        "<|im_end|>\n",
        "<|im_start|>user\n",
        _speaker_line(text, speaker),
        "<|im_end|>\n",
        "<|im_start|>assistant\n<|voice|>",
    )
    ids = [token for segment in segments for token in tokenizer.encode(segment)]
    p = len(ids)
    if not p or p + 2 > limit:
        raise _invalid("Prompt, 음성 한 행과 EOS를 담을 공간이 부족합니다.")
    codes = codes[: limit - p - 1]
    frames = codes.new_zeros((p + len(codes) + 1, cfg.num_codebooks + 1))
    frames[:p, 0] = codes.new_tensor(ids)
    if (frames[:p, 0] < 0).any() or cfg.semantic(frames[:p]).any():
        raise _invalid("Prompt 토큰 범위 오류")
    frames[p:-1, 0] = cfg.semantic_start_token_id + codes[:, 0]
    frames[p:-1, 1:] = codes
    frames[-1, 0] = cfg.eos_token_id
    return frames, p
