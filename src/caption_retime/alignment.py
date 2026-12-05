"""Forced word alignment for canonical transcripts and ASR timings.

The ASR transcript is deliberately *not* treated as copy.  It supplies only
temporal anchors.  Every emitted caption fragment comes from the canonical
transcript byte-for-byte, including its case, whitespace and punctuation.
"""

from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from collections.abc import Iterator, Mapping, Sequence
from itertools import chain, pairwise
from typing import Literal, NoReturn

from pydantic import BaseModel, ConfigDict, Field, model_validator

CAPTION_ALIGNMENT_V1 = "caption-retime-alignment.v1"
_JOINERS = frozenset("-'’ʼ‐‑‒–—―")
_JOIN_CONTROLS = frozenset("\u200c\u200d")
_HALFWIDTH_KANA_MARKS = frozenset("\uff9e\uff9f")
_HAN_AND_KANA_NAMES = (
    "CJK UNIFIED IDEOGRAPH",
    "CJK COMPATIBILITY IDEOGRAPH",
    "HIRAGANA ",
    "KATAKANA ",
    "HALFWIDTH KATAKANA ",
    "IDEOGRAPHIC ITERATION MARK",
)
_MAX_TRANSCRIPT_CHARS = 1_000_000
_MAX_ASR_CAPTIONS = 50_000
_MAX_DP_CELLS = 4_000_000
_MAX_FUZZY_CELLS = 4_000_000
_EPSILON = 1e-6


class CaptionAlignmentV1Error(ValueError):
    """Stable fail-closed error for an orchestrator."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(f"caption alignment rejected ({code})")


def _reject(code: str) -> NoReturn:
    raise CaptionAlignmentV1Error(code) from None


class _ClosedModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        allow_inf_nan=False,
        validate_default=True,
        revalidate_instances="always",
    )


class AsrRemotionWordCaptionV1(_ClosedModel):
    """Input mirror of Remotion's word-caption carrier."""

    text: str = Field(min_length=1, max_length=8_000)
    startMs: float = Field(ge=0)
    endMs: float = Field(gt=0)
    timestampMs: float | None = Field(default=None, ge=0)
    confidence: float | None = Field(default=None, ge=0, le=1)
    pageBreakAfter: bool = False

    @model_validator(mode="after")
    def _bounds(self) -> AsrRemotionWordCaptionV1:
        if self.endMs < self.startMs:
            raise ValueError("caption interval must not run backwards")
        if self.timestampMs is not None and not (
            self.startMs <= self.timestampMs <= self.endMs
        ):
            raise ValueError("caption timestamp must be within its interval")
        return self


class CanonicalAlignedCaptionV1(_ClosedModel):
    """Output-compatible Remotion caption containing canonical copy only."""

    text: str = Field(min_length=1, max_length=64_000)
    startMs: float = Field(ge=0)
    endMs: float = Field(gt=0)
    timestampMs: None = None
    confidence: None = None

    @model_validator(mode="after")
    def _bounds(self) -> CanonicalAlignedCaptionV1:
        if self.endMs < self.startMs:
            raise ValueError("caption interval must not run backwards")
        return self


class CaptionAlignmentResultV1(_ClosedModel):
    version: Literal["caption-retime-alignment.v1"] = CAPTION_ALIGNMENT_V1
    transcriptDigest: str = Field(pattern=r"^[0-9a-f]{64}$")
    alignmentDigest: str = Field(pattern=r"^[0-9a-f]{64}$")
    canonicalWordCount: int = Field(gt=0)
    asrWordCount: int = Field(gt=0)
    matchedWordCount: int = Field(gt=0)
    exactMatchCount: int = Field(ge=0)
    canonicalCoverage: float = Field(ge=0, le=1)
    asrCoverage: float = Field(ge=0, le=1)
    meanMatchedSimilarity: float = Field(ge=0, le=1)
    captions: tuple[CanonicalAlignedCaptionV1, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _canonical_shape(self) -> CaptionAlignmentResultV1:
        if len(self.captions) != self.canonicalWordCount:
            raise ValueError("one output caption is required per canonical word")
        if self.exactMatchCount > self.matchedWordCount:
            raise ValueError("exact matches exceed total matches")
        previous_end = -1.0
        for caption in self.captions:
            if caption.startMs + _EPSILON < previous_end:
                raise ValueError("output caption intervals overlap")
            previous_end = caption.endMs
        return self


class _CanonicalWord:
    __slots__ = ("normalised", "text")

    def __init__(self, text: str, normalised: str) -> None:
        self.text = text
        self.normalised = normalised


class _AsrWord:
    __slots__ = ("end_ms", "normalised", "start_ms")

    def __init__(self, normalised: str, start_ms: float, end_ms: float) -> None:
        self.normalised = normalised
        self.start_ms = start_ms
        self.end_ms = end_ms


def _is_word_base(character: str) -> bool:
    return unicodedata.category(character)[0] in {"L", "N"}


def _word_spans(text: str) -> Iterator[tuple[int, int]]:
    start = None
    separate_character = False
    for index, character in enumerate(text):
        if character in _HALFWIDTH_KANA_MARKS:
            continue
        if _is_word_base(character):
            is_han_or_kana = unicodedata.name(character, "").startswith(
                _HAN_AND_KANA_NAMES
            )
            # Chinese and Japanese ASR may use different boundaries within
            # the same unspaced text. Match Han and kana one character at a time.
            if start is None:
                start = index
            elif separate_character or is_han_or_kana:
                yield start, index
                start = index
            separate_character = is_han_or_kana
            continue
        if start is None:
            continue
        if character in _JOIN_CONTROLS or unicodedata.category(character).startswith(
            "M"
        ):
            continue
        if (
            character in _JOINERS
            and not separate_character
            and index + 1 < len(text)
            and _is_word_base(text[index + 1])
        ):
            continue
        yield start, index
        start = None
    if start is not None:
        yield start, len(text)


def _normalise_word(value: str) -> str:
    result = []
    strip_marks = False
    for character in unicodedata.normalize("NFKD", value).casefold():
        if _is_word_base(character):
            result.append(character)
            strip_marks = unicodedata.name(character, "").startswith(
                ("LATIN ", "CYRILLIC ")
            )
        elif unicodedata.category(character).startswith("M") and not strip_marks:
            result.append(character)
    return "".join(result)


def _canonical_words(transcript: str) -> tuple[_CanonicalWord, ...]:
    if type(transcript) is not str or not transcript:
        _reject("canonical-transcript-empty")
    try:
        encoded = transcript.encode("utf-8")
    except UnicodeError:
        _reject("canonical-transcript-invalid-unicode")
    if len(transcript) > _MAX_TRANSCRIPT_CHARS or len(encoded) > 4_000_000:
        _reject("canonical-transcript-too-large")
    matches = tuple(_word_spans(transcript))
    if not matches:
        _reject("canonical-transcript-has-no-words")

    # Attach punctuation before whitespace to the preceding word and whitespace
    # (plus any opening punctuation after it) to the next word.  Concatenating
    # the emitted fragments therefore recreates the canonical transcript exactly.
    fragments = [transcript[start:end] for start, end in matches]
    fragments[0] = transcript[: matches[0][0]] + fragments[0]
    for index, ((_, left_end), (right_start, _)) in enumerate(pairwise(matches)):
        gap = transcript[left_end:right_start]
        whitespace = next(
            (position for position, character in enumerate(gap) if character.isspace()),
            None,
        )
        if whitespace is None:
            fragments[index] += gap
        else:
            fragments[index] += gap[:whitespace]
            fragments[index + 1] = gap[whitespace:] + fragments[index + 1]
    fragments[-1] += transcript[matches[-1][1] :]

    words = tuple(
        _CanonicalWord(fragment, _normalise_word(transcript[start:end]))
        for fragment, (start, end) in zip(fragments, matches, strict=True)
    )
    if any(not word.normalised for word in words):  # pragma: no cover - regex guard.
        _reject("canonical-transcript-has-invalid-word")
    return words


def _coerce_asr_caption(value: object) -> AsrRemotionWordCaptionV1:
    try:
        if isinstance(value, AsrRemotionWordCaptionV1):
            raw: object = value.model_dump(mode="python")
        elif isinstance(value, BaseModel):
            raw = value.model_dump(mode="python")
        elif isinstance(value, Mapping):
            raw = dict(value)
        else:
            _reject("asr-caption-invalid")
        return AsrRemotionWordCaptionV1.model_validate(raw)
    except CaptionAlignmentV1Error:
        raise
    except (TypeError, ValueError):
        _reject("asr-caption-invalid")


def _asr_words(captions: Sequence[object]) -> tuple[_AsrWord, ...]:
    if isinstance(captions, (str, bytes)):
        _reject("asr-captions-invalid")
    try:
        count = len(captions)
    except (TypeError, ValueError):
        _reject("asr-captions-invalid")
    if not 1 <= count <= _MAX_ASR_CAPTIONS:
        _reject("asr-captions-empty" if count == 0 else "asr-captions-too-large")

    parsed = tuple(_coerce_asr_caption(item) for item in captions)
    previous_end = -1.0
    for caption in parsed:
        if caption.startMs + _EPSILON < previous_end:
            _reject("asr-caption-bounds-non-monotonic")
        previous_end = caption.endMs

    words: list[_AsrWord] = []
    for caption in parsed:
        normalised_words = tuple(
            _normalise_word(caption.text[start:end])
            for start, end in _word_spans(caption.text)
        )
        if not normalised_words:
            continue
        weights = [max(1, len(word)) for word in normalised_words]
        total_weight = sum(weights)
        cursor = caption.startMs
        duration = caption.endMs - caption.startMs
        for index, (normalised, weight) in enumerate(
            zip(normalised_words, weights, strict=True)
        ):
            end = (
                caption.endMs
                if index + 1 == len(normalised_words)
                else cursor + duration * weight / total_weight
            )
            if not normalised:
                _reject("asr-caption-has-invalid-word")
            words.append(_AsrWord(normalised, cursor, end))
            cursor = end
            total_weight -= weight
            duration = caption.endMs - cursor
    if not words:
        _reject("asr-captions-empty")
    return tuple(words)


def _edit_alignment(
    canonical: Sequence[_CanonicalWord],
    asr: Sequence[_AsrWord],
    *,
    minimum_match_similarity: float | None = None,
) -> tuple[tuple[int | None, int | None], ...]:
    rows = len(canonical)
    columns = len(asr)
    if rows == columns and all(
        left.normalised == right.normalised
        for left, right in zip(canonical, asr, strict=True)
    ):
        return tuple((index, index) for index in range(rows))
    if rows * columns > _MAX_DP_CELLS:
        _reject("alignment-input-too-large")

    # In a fuzzy gap, maximize the number of accepted pairs first and use
    # similarity to choose among paths with the same number of pairs.
    similarity_divisor = min(rows, columns) + 1
    previous: list[int | float] = list(range(columns + 1))
    moves = [bytearray([2] * (columns + 1))]
    moves[0][0] = 0
    for row in range(1, rows + 1):
        current: list[int | float] = [row] + [0] * columns
        current_moves = bytearray(columns + 1)
        current_moves[0] = 1
        left_word = canonical[row - 1].normalised
        for column in range(1, columns + 1):
            right_word = asr[column - 1].normalised
            substitution: int | float = 0 if left_word == right_word else 2
            if substitution and minimum_match_similarity is not None:
                similarity = _word_similarity(left_word, right_word)
                if similarity + _EPSILON >= minimum_match_similarity:
                    substitution = -similarity / similarity_divisor
            candidates = (
                (previous[column - 1] + substitution, 0),
                (previous[column] + 1, 1),
                (current[column - 1] + 1, 2),
            )
            cost, move = min(candidates, key=lambda item: (item[0], item[1]))
            current[column] = cost
            current_moves[column] = move
        previous = current
        moves.append(current_moves)

    result: list[tuple[int | None, int | None]] = []
    row, column = rows, columns
    while row or column:
        move = moves[row][column]
        if row and column and move == 0:
            row -= 1
            column -= 1
            result.append((row, column))
        elif row and (not column or move == 1):
            row -= 1
            result.append((row, None))
        elif column:
            column -= 1
            result.append((None, column))
        else:  # pragma: no cover - matrix boundary invariant.
            _reject("alignment-backtrace-invalid")
    result.reverse()
    return tuple(result)


def _word_similarity(left: str, right: str) -> float:
    if left == right:
        return 1.0
    if not left or not right or len(left) * len(right) > 65_536:
        # Extremely long tokens need an exact match; fuzzy matching is bounded.
        return 0.0
    previous = list(range(len(right) + 1))
    for left_index, left_character in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_character in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1] + (left_character != right_character),
                )
            )
        previous = current
    return max(0.0, 1.0 - previous[-1] / max(len(left), len(right)))


def _word_anchors(
    canonical: Sequence[_CanonicalWord],
    asr: Sequence[_AsrWord],
    minimum_match_similarity: float,
) -> Iterator[tuple[int, int, float]]:
    path = _edit_alignment(canonical, asr)
    remaining_fuzzy_cells = _MAX_FUZZY_CELLS
    left_start = right_start = 0
    fallback_pairs: list[tuple[int, int]] = []
    for left, right in chain(path, ((len(canonical), len(asr)),)):
        if left is None or right is None:
            continue
        at_end = left == len(canonical)
        if not at_end and canonical[left].normalised != asr[right].normalised:
            fallback_pairs.append((left, right))
            continue

        # Compare alternatives only between exact anchors. Bound the total
        # character comparisons and keep the original path in larger gaps.
        if left > left_start and right > right_start:
            left_gap = canonical[left_start:left]
            right_gap = asr[right_start:right]
            cells = sum(len(word.normalised) for word in left_gap) * sum(
                len(word.normalised) for word in right_gap
            )
            pairs: Iterator[tuple[int, int]] = iter(fallback_pairs)
            if cells <= remaining_fuzzy_cells:
                remaining_fuzzy_cells -= cells
                gap_path = _edit_alignment(
                    left_gap,
                    right_gap,
                    minimum_match_similarity=minimum_match_similarity,
                )
                pairs = (
                    (left_start + i, right_start + j)
                    for i, j in gap_path
                    if i is not None and j is not None
                )
            for i, j in pairs:
                similarity = _word_similarity(
                    canonical[i].normalised, asr[j].normalised
                )
                if similarity + _EPSILON >= minimum_match_similarity:
                    yield i, j, similarity
        if not at_end:
            yield left, right, 1.0
        left_start, right_start = left + 1, right + 1
        fallback_pairs.clear()


def _timed_canonical_captions(
    canonical: Sequence[_CanonicalWord],
    asr: Sequence[_AsrWord],
    anchors: Sequence[tuple[int, int, float]],
    *,
    audio_duration_ms: float | None,
    minimum_word_duration_ms: float,
) -> tuple[CanonicalAlignedCaptionV1, ...]:
    first_anchor_index, first_asr_index, _ = anchors[0]
    last_anchor_index, last_asr_index, _ = anchors[-1]
    first_word_anchored = first_anchor_index == 0
    last_word_anchored = last_anchor_index == len(canonical) - 1
    speech_start = asr[first_asr_index if first_word_anchored else 0].start_ms
    speech_end = asr[last_asr_index if last_word_anchored else -1].end_ms
    if audio_duration_ms is not None:
        if (
            not math.isfinite(audio_duration_ms)
            or audio_duration_ms <= 0
            or audio_duration_ms + _EPSILON < asr[-1].end_ms
        ):
            _reject("audio-duration-invalid")
        if not last_word_anchored:
            speech_end = audio_duration_ms
    if speech_end <= speech_start:
        _reject("alignment-timing-span-invalid")

    centers: list[float | None] = [None] * len(canonical)
    for canonical_index, asr_index, _similarity in anchors:
        centers[canonical_index] = (asr[asr_index].start_ms + asr[asr_index].end_ms) / 2

    first_index = anchors[0][0]
    first_center = centers[first_index]
    assert first_center is not None
    for index in range(first_index):
        centers[index] = speech_start + (first_center - speech_start) * (
            (index + 0.5) / (first_index + 0.5)
        )

    for left_anchor, right_anchor in pairwise(anchors):
        left_index, right_index = left_anchor[0], right_anchor[0]
        left_center = centers[left_index]
        right_center = centers[right_index]
        assert left_center is not None and right_center is not None
        if right_center <= left_center:
            _reject("alignment-anchor-bounds-non-monotonic")
        distance = right_index - left_index
        for offset in range(1, distance):
            centers[left_index + offset] = (
                left_center + (right_center - left_center) * offset / distance
            )

    last_index = anchors[-1][0]
    last_center = centers[last_index]
    assert last_center is not None
    tail = len(canonical) - last_index - 1
    for offset in range(1, tail + 1):
        centers[last_index + offset] = last_center + (speech_end - last_center) * (
            offset / (tail + 0.5)
        )

    resolved_centers = [float(value) for value in centers if value is not None]
    if len(resolved_centers) != len(canonical):
        _reject("alignment-timing-interpolation-invalid")
    if any(right <= left for left, right in pairwise(resolved_centers)):
        _reject("alignment-output-bounds-non-monotonic")

    boundaries = [speech_start]
    boundaries.extend((left + right) / 2 for left, right in pairwise(resolved_centers))
    boundaries.append(speech_end)
    starts = boundaries[:-1]
    ends = boundaries[1:]
    for (left, left_asr, _), (right, right_asr, _) in pairwise(anchors):
        if right != left + 1:
            continue
        left_end = asr[left_asr].end_ms
        right_start = asr[right_asr].start_ms
        if (
            left_end <= right_start
            and left_end - starts[left] >= minimum_word_duration_ms
            and ends[right] - right_start >= minimum_word_duration_ms
        ):
            ends[left] = left_end
            starts[right] = right_start

    captions: list[CanonicalAlignedCaptionV1] = []
    for word, raw_start, raw_end in zip(canonical, starts, ends, strict=True):
        start = round(raw_start, 3)
        end = round(raw_end, 3)
        if end - start + _EPSILON < minimum_word_duration_ms:
            _reject("alignment-word-duration-too-short")
        captions.append(
            CanonicalAlignedCaptionV1(
                text=word.text,
                startMs=start,
                endMs=end,
                timestampMs=None,
                confidence=None,
            )
        )
    return tuple(captions)


def force_align_captions_v1(
    canonical_transcript: str,
    asr_captions: Sequence[object],
    *,
    minimum_coverage: float = 0.72,
    minimum_match_similarity: float = 0.58,
    minimum_word_duration_ms: float = 5.0,
    audio_duration_ms: float | None = None,
    preserve_exact_word_intervals: bool = False,
) -> CaptionAlignmentResultV1:
    """Align canonical copy to ASR timing anchors with global DP.

    Coverage is checked in both directions: a mostly missing canonical script
    and an ASR stream dominated by unrelated hallucinations both fail closed.
    """

    if (
        type(minimum_coverage) not in {int, float}
        or not math.isfinite(float(minimum_coverage))
        or not 0 < float(minimum_coverage) <= 1
    ):
        _reject("minimum-coverage-invalid")
    if (
        type(minimum_match_similarity) not in {int, float}
        or not math.isfinite(float(minimum_match_similarity))
        or not 0 < float(minimum_match_similarity) <= 1
    ):
        _reject("minimum-match-similarity-invalid")
    if (
        type(minimum_word_duration_ms) not in {int, float}
        or not math.isfinite(float(minimum_word_duration_ms))
        or not 0 < float(minimum_word_duration_ms) <= 1_000
    ):
        _reject("minimum-word-duration-invalid")

    canonical = _canonical_words(canonical_transcript)
    asr = _asr_words(asr_captions)
    anchors = tuple(_word_anchors(canonical, asr, minimum_match_similarity))
    if not anchors:
        _reject("alignment-poor-coverage")
    canonical_coverage = len(anchors) / len(canonical)
    asr_coverage = len(anchors) / len(asr)
    if min(canonical_coverage, asr_coverage) + _EPSILON < minimum_coverage:
        _reject("alignment-poor-coverage")

    if preserve_exact_word_intervals:
        # Measured forced-alignment intervals include actual pauses and can
        # include a zero-duration reduced article. Preserve those observations
        # exactly; the default ASR interpolation remains for historical input.
        if len(canonical) != len(asr) or any(
            left.normalised != right.normalised
            for left, right in zip(canonical, asr, strict=True)
        ):
            _reject("measured-word-inventory-mismatch")
        if audio_duration_ms is not None and asr[-1].end_ms > audio_duration_ms:
            _reject("measured-word-exceeds-audio")
        captions = tuple(
            CanonicalAlignedCaptionV1(
                text=left.text, startMs=right.start_ms, endMs=right.end_ms
            )
            for left, right in zip(canonical, asr, strict=True)
        )
    else:
        captions = _timed_canonical_captions(
            canonical,
            asr,
            anchors,
            audio_duration_ms=audio_duration_ms,
            minimum_word_duration_ms=float(minimum_word_duration_ms),
        )
    if "".join(caption.text for caption in captions) != canonical_transcript:
        _reject("canonical-copy-integrity-failed")  # pragma: no cover - invariant.

    transcript_digest = hashlib.sha256(canonical_transcript.encode("utf-8")).hexdigest()
    exact_match_count = sum(
        canonical[canonical_index].normalised == asr[asr_index].normalised
        for canonical_index, asr_index, _similarity in anchors
    )
    unsigned = {
        "version": CAPTION_ALIGNMENT_V1,
        "transcriptDigest": transcript_digest,
        "canonicalWordCount": len(canonical),
        "asrWordCount": len(asr),
        "matchedWordCount": len(anchors),
        "exactMatchCount": exact_match_count,
        "canonicalCoverage": canonical_coverage,
        "asrCoverage": asr_coverage,
        "meanMatchedSimilarity": sum(item[2] for item in anchors) / len(anchors),
        "captions": tuple(caption.model_dump(mode="json") for caption in captions),
    }
    alignment_digest = hashlib.sha256(
        b"caption-retime-alignment.v1\0"
        + json.dumps(
            unsigned,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    return CaptionAlignmentResultV1(
        **unsigned,
        alignmentDigest=alignment_digest,
    )


__all__ = [
    "CAPTION_ALIGNMENT_V1",
    "AsrRemotionWordCaptionV1",
    "CanonicalAlignedCaptionV1",
    "CaptionAlignmentResultV1",
    "CaptionAlignmentV1Error",
    "force_align_captions_v1",
]
