from dataclasses import dataclass
from unittest import TestCase

from caption_retime.export import format_srt, format_vtt


@dataclass(frozen=True)
class Word:
    text: str
    startMs: float
    endMs: float


class ExportTests(TestCase):
    def test_srt_uses_punctuation_and_pause_to_group_cues(self):
        captions = [
            Word("Привет,", 10, 300),
            Word(" мир!", 300, 500),
            Word(" Затем", 510, 800),
            Word(" пауза", 1_500, 2_000),
        ]
        self.assertEqual(
            format_srt(captions),
            "1\n00:00:00,010 --> 00:00:00,500\nПривет, мир!\n\n"
            "2\n00:00:00,510 --> 00:00:00,800\nЗатем\n\n"
            "3\n00:00:01,500 --> 00:00:02,000\nпауза\n",
        )

    def test_vtt_escapes_markup_and_normalizes_blank_lines(self):
        self.assertEqual(
            format_vtt(
                [Word('  Voilà\r\n\r\n <i>& --> "世界"', 3_600_001.2, 3_660_002.8)]
            ),
            "WEBVTT\n\n01:00:00.001 --> 01:01:00.003\n"
            'Voilà &lt;i&gt;&amp; --&gt; "世界"\n',
        )

    def test_no_spaces_added_to_adjacent_unicode_fragments_or_decimals(self):
        captions = [
            Word("中文", 0, 100),
            Word("測試。", 100, 400),
            Word("下一句", 450, 600),
            Word(" 3.", 600, 700),
            Word("14", 700, 800),
        ]
        self.assertEqual(
            format_vtt(captions),
            "WEBVTT\n\n00:00:00.000 --> 00:00:00.400\n中文測試。\n\n"
            "00:00:00.450 --> 00:00:00.800\n下一句 3.14\n",
        )

    def test_groups_by_duration_and_wraps_to_two_lines(self):
        words = ["a" * 24, "b" * 23, "c" * 22, "d" * 18, "last"]
        captions = [
            Word(words[0], 0, 400),
            Word(" " + words[1], 400, 800),
            Word(" " + words[2], 800, 2_500),
            Word(" " + words[3], 2_500, 4_500),
            Word(" " + words[4], 4_500, 5_500),
        ]
        self.assertEqual(
            format_srt(captions),
            f"1\n00:00:00,000 --> 00:00:00,800\n{words[0]}\n{words[1]}\n\n"
            f"2\n00:00:00,800 --> 00:00:04,500\n{words[2]} {words[3]}\n\n"
            f"3\n00:00:04,500 --> 00:00:05,500\n{words[4]}\n",
        )

    def test_submillisecond_cues_keep_text_without_overlapping(self):
        captions = [
            Word("One!", 0.1, 0.2),
            Word(" Two!", 0.2, 0.4),
            Word(" Three!", 0.4, 1.2),
            Word(" Four", 1.2, 1.2),
        ]
        self.assertEqual(
            format_vtt(captions),
            "WEBVTT\n\n00:00:00.000 --> 00:00:00.001\nOne! Two! Three!\n\n"
            "00:00:00.001 --> 00:00:00.002\nFour\n",
        )

    def test_alignment_tolerance_cannot_make_subtitle_cues_overlap(self):
        captions = [
            Word("One!", 0, 1.5000001),
            Word(" Two", 1.4999999, 3),
        ]
        self.assertEqual(
            format_srt(captions),
            "1\n00:00:00,000 --> 00:00:00,002\nOne!\n\n"
            "2\n00:00:00,002 --> 00:00:00,003\nTwo\n",
        )

    def test_rejects_nul_that_media_readers_may_truncate(self):
        for formatter in (format_srt, format_vtt):
            with (
                self.subTest(formatter=formatter),
                self.assertRaisesRegex(ValueError, "NUL character"),
            ):
                formatter([Word("Good\x00bye.", 0, 100)])

    def test_reports_invalid_timings_and_non_displayable_text(self):
        for formatter in (format_srt, format_vtt):
            for captions in ([], [Word(" \u00a0\n\u200b\u2066", 0, 100)]):
                with (
                    self.subTest(formatter=formatter, captions=captions),
                    self.assertRaisesRegex(ValueError, "No displayable subtitle text"),
                ):
                    formatter(captions)
            invalid = (
                [Word("Hello", float("nan"), 10)],
                [Word("Hello", -1, 10)],
                [Word("Hello", 10, 7)],
                [Word("Hello", 0, 10), Word(" world", 9, 20)],
            )
            for captions in invalid:
                with (
                    self.subTest(formatter=formatter, captions=captions),
                    self.assertRaisesRegex(ValueError, "Caption intervals"),
                ):
                    formatter(captions)
