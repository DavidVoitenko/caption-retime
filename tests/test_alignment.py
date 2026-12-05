from __future__ import annotations

import json
from itertools import pairwise

import pytest

from caption_retime.alignment import (
    CaptionAlignmentV1Error,
    force_align_captions_v1,
)


def _asr(*words: str, step: float = 400.0) -> list[dict[str, object]]:
    return [
        {
            "text": word if index == 0 else f" {word}",
            "startMs": index * step,
            "endMs": (index + 1) * step,
            "timestampMs": None,
            "confidence": None,
        }
        for index, word in enumerate(words)
    ]


def test_russian_canonical_copy_and_punctuation_are_byte_exact() -> None:
    transcript = "Мы помним Фермопилы. Это не миф."
    result = force_align_captions_v1(
        transcript,
        _asr("мы", "помним", "Фермопилы", "Это", "не", "миф"),
    )

    assert "".join(caption.text for caption in result.captions) == transcript
    assert [caption.text for caption in result.captions] == [
        "Мы",
        " помним",
        " Фермопилы.",
        " Это",
        " не",
        " миф.",
    ]
    assert result.matchedWordCount == result.canonicalWordCount == 6
    assert result.canonicalCoverage == result.asrCoverage == 1
    assert result.exactMatchCount == 6
    assert all(left.endMs <= right.startMs for left, right in pairwise(result.captions))


def test_dp_interpolates_missing_russian_abbreviation_without_rewriting_copy() -> None:
    transcript = "В 480 году до н. э. армия шла на юг."
    result = force_align_captions_v1(
        transcript,
        _asr("В", "480", "году", "до", "нэ", "армия", "шла", "на", "юг"),
    )

    assert "".join(caption.text for caption in result.captions) == transcript
    assert result.canonicalWordCount == 10
    assert result.asrWordCount == 9
    assert result.canonicalCoverage >= 0.8
    assert [caption.text for caption in result.captions][4:6] == [" н.", " э."]
    assert all(caption.endMs > caption.startMs for caption in result.captions)


def test_unicode_nfkd_casefold_and_russian_yo_are_matching_only() -> None:
    transcript = "ВСЁ ещё возможно — café готов."
    result = force_align_captions_v1(
        transcript,
        _asr("все", "еще", "возможно", "cafe\u0301", "готов"),
    )

    assert result.canonicalCoverage == 1
    assert result.exactMatchCount == 5
    assert "".join(caption.text for caption in result.captions) == transcript


def test_multiword_asr_caption_is_split_inside_its_bounds() -> None:
    transcript = "Один два три."
    result = force_align_captions_v1(
        transcript,
        [
            {
                "text": "Один два",
                "startMs": 100,
                "endMs": 700,
                "timestampMs": 400,
                "confidence": 0.9,
            },
            {
                "text": " три",
                "startMs": 700,
                "endMs": 1_000,
                "timestampMs": None,
                "confidence": None,
            },
        ],
    )

    assert result.asrWordCount == 3
    assert result.matchedWordCount == 3
    assert result.captions[0].startMs == 100
    assert result.captions[-1].endMs == 1_000


def test_unrelated_asr_fails_closed_on_bidirectional_coverage() -> None:
    with pytest.raises(CaptionAlignmentV1Error) as caught:
        force_align_captions_v1(
            "Спартанцы удерживали узкий проход.",
            _asr("космос", "ракета", "орбита", "Луна"),
        )
    assert caught.value.code == "alignment-poor-coverage"


@pytest.mark.parametrize(
    "captions",
    [
        [
            {"text": "раз", "startMs": 0, "endMs": 500},
            {"text": " два", "startMs": 400, "endMs": 800},
        ],
        [
            {"text": "раз", "startMs": 500, "endMs": 800},
            {"text": " два", "startMs": 100, "endMs": 400},
        ],
    ],
)
def test_overlapping_or_backward_asr_bounds_fail_closed(
    captions: list[dict[str, object]],
) -> None:
    with pytest.raises(CaptionAlignmentV1Error) as caught:
        force_align_captions_v1("Раз два.", captions)
    assert caught.value.code == "asr-caption-bounds-non-monotonic"


def test_audio_duration_must_cover_last_asr_bound() -> None:
    with pytest.raises(CaptionAlignmentV1Error) as caught:
        force_align_captions_v1(
            "Раз два.",
            _asr("Раз", "два"),
            audio_duration_ms=500,
        )
    assert caught.value.code == "audio-duration-invalid"


def test_result_is_deterministic_and_remotion_serializable() -> None:
    transcript = "Точное слово остаётся точным."
    captions = _asr("точное", "слово", "остается", "точным")
    first = force_align_captions_v1(transcript, captions)
    second = force_align_captions_v1(transcript, captions)

    assert first.model_dump_json() == second.model_dump_json()
    assert len(first.alignmentDigest) == 64
    payload = json.loads(first.model_dump_json())
    assert payload["captions"][0] == {
        "text": "Точное",
        "startMs": 0.0,
        "endMs": 400.0,
        "timestampMs": None,
        "confidence": None,
    }


def test_spans_preserve_devanagari_and_decomposed_letters() -> None:
    transcript = "यह पूरी तरह सही है। Voici une analyse\u0301."
    timings = _asr("यह", "पूरी", "तरह", "सही", "है", "voici", "une", "analysé")
    result = force_align_captions_v1(transcript, timings)

    assert result.canonicalWordCount == result.exactMatchCount == 8
    assert "".join(caption.text for caption in result.captions) == transcript
    assert result.captions[1].text == " पूरी"


@pytest.mark.parametrize(
    ("transcript", "words"),
    [
        ("او کتاب‌ها را می‌خواند.", ("او", "کتابها", "را", "میخواند")),
        ("यह क्‍षेत्र सुरक्षित है।", ("यह", "क्षेत्र", "सुरक्षित", "है")),
    ],
)
def test_join_controls_do_not_split_words(transcript, words) -> None:
    result = force_align_captions_v1(transcript, _asr(*words))

    assert result.canonicalWordCount == result.exactMatchCount == len(words)
    assert "".join(caption.text for caption in result.captions) == transcript


@pytest.mark.parametrize(
    ("transcript", "words"),
    [
        ("今天很暖和。", ("今天", "很", "暖和")),
        ("今日は晴れている。", ("今日は", "晴れ", "て", "いる")),
    ],
)
def test_unspaced_transcript_matches_differently_segmented_asr(transcript, words):
    result = force_align_captions_v1(transcript, _asr(*words))

    assert result.exactMatchCount == len(transcript) - 1
    assert "".join(caption.text for caption in result.captions) == transcript
    assert result.captions[len(words[0]) - 1].endMs == 400
    assert result.captions[len(words[0])].startMs == 400
    assert result.captions[-1].endMs == 400 * len(words)


def test_halfwidth_voiced_mark_stays_with_its_kana() -> None:
    result = force_align_captions_v1("ｶﾞｸ。", _asr("ガ", "ク"))

    assert result.exactMatchCount == 2
    assert [caption.text for caption in result.captions] == ["ｶﾞ", "ｸ。"]


def test_fuzzy_gap_uses_closest_word_when_asr_inserts_a_token() -> None:
    result = force_align_captions_v1(
        "The revised colour format works today.",
        _asr("the", "revised", "color", "caller", "format", "works", "today"),
    )

    assert result.matchedWordCount == 6
    assert result.exactMatchCount == 5
    assert result.captions[2].text == " colour"
    assert (result.captions[2].startMs, result.captions[2].endMs) == (800, 1_200)


def test_observed_word_intervals_leave_a_silent_pause() -> None:
    result = force_align_captions_v1(
        "First. Last.",
        [
            {"text": "first", "startMs": 110, "endMs": 240},
            {"text": "last", "startMs": 1_300, "endMs": 1_710},
        ],
        audio_duration_ms=3_000,
    )

    assert [(item.startMs, item.endMs) for item in result.captions] == [
        (110, 240),
        (1_300, 1_710),
    ]
