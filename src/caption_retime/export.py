"""Group word captions and serialize them as SRT or WebVTT."""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from html import escape
from math import isfinite
from textwrap import wrap
from typing import Protocol
from unicodedata import category


class WordCaption(Protocol):
    """An aligned fragment with source whitespace and millisecond bounds."""

    @property
    def text(self) -> str: ...

    @property
    def startMs(self) -> float: ...

    @property
    def endMs(self) -> float: ...


@dataclass(frozen=True)
class _Cue:
    start: float
    end: float
    text: str


_MAX_PAUSE_MS = 650
_MAX_CUE_MS = 4_500
_LINE_LENGTH = 42
_ASCII_SPACE = re.compile(r"[\t\n\v\f\r ]+")
_SENTENCE_PUNCTUATION = (".", "!", "?", "…")
_FULL_WIDTH_PUNCTUATION = ("。", "！", "？")
_TIME_EPSILON = 1e-6


def _clean(text: str) -> str:
    return _ASCII_SPACE.sub(" ", text).strip(" ")


def _lines(text: str) -> list[str]:
    return wrap(
        _clean(text),
        width=_LINE_LENGTH,
        break_long_words=False,
        break_on_hyphens=False,
    )


def _has_display_text(text: str) -> bool:
    return any(category(character)[0] in "LMNPS" for character in text)


def _sentence_boundary(left: str, right: str) -> bool:
    end = left.rstrip().rstrip("\"'”’»)]}")
    return end.endswith(_FULL_WIDTH_PUNCTUATION) or (
        right[0].isspace() and end.endswith(_SENTENCE_PUNCTUATION)
    )


def _group(captions: Sequence[WordCaption]) -> list[_Cue]:
    cues: list[_Cue] = []
    active: _Cue | None = None
    previous_end = 0.0
    for caption in captions:
        start, end = caption.startMs, caption.endMs
        if (
            not isfinite(start)
            or not isfinite(end)
            or start < 0
            or end < start
            or start + _TIME_EPSILON < previous_end
        ):
            raise ValueError(
                "Caption intervals must be finite, ordered, and non-overlapping."
            )
        # Match the tolerance of the alignment model for floating-point noise.
        start = max(start, previous_end)
        end = max(start, end)
        previous_end = end

        fragment = caption.text
        if not fragment:
            continue
        if "\x00" in fragment:
            raise ValueError(
                "SRT and WebVTT subtitle text cannot contain a NUL character."
            )
        if active is not None:
            combined = active.text + fragment
            if (
                start - active.end > _MAX_PAUSE_MS
                or end - active.start > _MAX_CUE_MS
                or _sentence_boundary(active.text, fragment)
                or len(_lines(combined)) > 2
            ):
                if _has_display_text(active.text):
                    cues.append(active)
            else:
                active = _Cue(active.start, end, combined)
                continue
        active = _Cue(start, end, fragment)

    if active is not None and _has_display_text(active.text):
        cues.append(active)
    if not cues:
        raise ValueError("No displayable subtitle text was found.")
    return cues


def _timed_cues(captions: Sequence[WordCaption]) -> Iterator[tuple[int, int, str]]:
    cues = [(round(cue.start), round(cue.end), cue.text) for cue in _group(captions)]
    pending: list[str] = []
    for index, (start, end, text) in enumerate(cues):
        pending.append(text)
        if end == start:
            if index + 1 < len(cues) and cues[index + 1][0] == start:
                # The next cue occupies this millisecond. Keep the text there.
                continue
            end = start + 1
        yield start, end, "\n".join(_lines("".join(pending)))
        pending.clear()


def _timestamp(milliseconds: int, separator: str) -> str:
    seconds, milliseconds = divmod(milliseconds, 1_000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}{separator}{milliseconds:03d}"


def format_srt(captions: Sequence[WordCaption]) -> str:
    """Return numbered SRT cues with comma-separated milliseconds."""
    blocks = []
    for number, (start, end, text) in enumerate(_timed_cues(captions), 1):
        timing = f"{_timestamp(start, ',')} --> {_timestamp(end, ',')}"
        blocks.append(f"{number}\n{timing}\n{text}")
    return "\n\n".join(blocks) + "\n"


def format_vtt(captions: Sequence[WordCaption]) -> str:
    """Return WebVTT with cue text escaped so it renders literally."""
    blocks = ["WEBVTT"]
    for start, end, text in _timed_cues(captions):
        timing = f"{_timestamp(start, '.')} --> {_timestamp(end, '.')}"
        blocks.append(f"{timing}\n{escape(text, quote=False)}")
    return "\n\n".join(blocks) + "\n"
