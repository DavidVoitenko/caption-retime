"""Command-line interface for reusing existing word timestamps."""

from __future__ import annotations

import argparse
import errno
import json
import os
import sys
from importlib.resources import files
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from typing import Any

from . import __version__
from .alignment import CaptionAlignmentV1Error, force_align_captions_v1
from .export import format_srt, format_vtt

_FORMATS = ("srt", "vtt", "json")
_GUIDES = (
    "en",
    "ru",
    "uk",
    "es",
    "pt",
    "de",
    "fr",
    "it",
    "pl",
    "nl",
    "sv",
    "tr",
    "hi",
    "fil",
    "id",
)
_MAX_SCRIPT_BYTES = 4_000_000
_MAX_JSON_BYTES = 32_000_000


def _read(path: Path, size_limit: int, *, encoding: str = "utf-8") -> str:
    with path.open("rb") as source:
        data = source.read(size_limit + 1)
    if len(data) > size_limit:
        raise ValueError(f"input exceeds the {size_limit:,}-byte limit: {path.name}")
    return data.decode(encoding)


def _whisper_ms(value: object) -> float:
    if type(value) not in (int, float):
        raise TypeError("a Whisper word has a non-numeric timestamp")
    return float(value) * 1_000


def _whisper_words(
    words: list[Any], *, is_whisperx: bool = False
) -> list[dict[str, Any]]:
    captions = []
    for word in words:
        if not isinstance(word, dict) or not isinstance(word.get("word"), str):
            raise TypeError("expected a Whisper word object with a 'word' string")
        if word.get("start") is None or word.get("end") is None:
            # WhisperX may emit untimed words. The aligner's coverage check still applies.
            continue
        start = _whisper_ms(word["start"])
        end = _whisper_ms(word["end"])
        if start == end == 0:
            continue
        captions.append(
            {
                "text": word["word"],
                "startMs": start,
                "endMs": end,
                "confidence": word.get("probability", word.get("score")),
            }
        )
    if is_whisperx:
        # Nearest-neighbor interpolation can give an unscored WhisperX word
        # another word's entire interval. Only the scored word supplies timing.
        measured = {
            (caption["startMs"], caption["endMs"])
            for caption in captions
            if caption["confidence"] is not None
        }
        captions = [
            caption
            for caption in captions
            if caption["confidence"] is not None
            or (caption["startMs"], caption["endMs"]) not in measured
        ]
    if not captions:
        raise ValueError(
            "no timed words found; enable word timestamps in your transcriber"
        )
    return captions


def _timings(payload: object) -> list[Any]:
    if isinstance(payload, list):
        return payload
    if not isinstance(payload, dict):
        raise TypeError(
            "expected a Remotion Caption array or a Whisper/WhisperX object"
        )
    if isinstance(payload.get("captions"), list):
        return payload["captions"]
    if isinstance(payload.get("word_segments"), list) and payload["word_segments"]:
        return _whisper_words(payload["word_segments"], is_whisperx=True)
    segments = payload.get("segments")
    if not isinstance(segments, list):
        raise TypeError(
            "expected a Remotion Caption array or a Whisper/WhisperX object"
        )
    words: list[Any] = []
    for segment in segments:
        if not isinstance(segment, dict):
            raise TypeError("expected a Whisper segment object")
        items = segment.get("words", [])
        if not isinstance(items, list):
            raise TypeError("expected an array of words in each Whisper segment")
        words.extend(items)
    return _whisper_words(
        words,
        is_whisperx=any(isinstance(word, dict) and "score" in word for word in words),
    )


def _write_output(path: Path, content: str, *, force: bool) -> None:
    temporary_path = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(content.encode("utf-8"))
        if force:
            temporary_path.replace(path)
        else:
            # Link a complete file with exclusive creation, including against concurrent writers.
            try:
                os.link(temporary_path, path)
            except OSError as exc:
                unsupported = {errno.ENOSYS, errno.ENOTSUP, errno.EPERM, errno.EXDEV}
                if exc.errno not in unsupported and getattr(
                    exc, "winerror", None
                ) not in {1, 50}:
                    raise
                with temporary_path.open("rb") as source:
                    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                    try:
                        try:
                            with os.fdopen(fd, "wb", closefd=False) as output:
                                copyfileobj(source, output)
                        finally:
                            os.close(fd)
                    except BaseException:
                        path.unlink(missing_ok=True)
                        raise
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _same_file(first: Path, second: Path) -> bool:
    try:
        return first.samefile(second)
    except FileNotFoundError:
        return False


def _write_stdout(text: str) -> None:
    buffer = getattr(sys.stdout, "buffer", None)
    if buffer is not None and not sys.stdout.isatty():
        # Keep redirected output in UTF-8 regardless of the console code page.
        sys.stdout.flush()
        buffer.write(text.encode("utf-8"))
        buffer.flush()
    else:
        sys.stdout.write(text)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="caption-retime",
        description="Reuse word timings and keep your transcript's wording and punctuation.",
        epilog="Example: caption-retime script.txt words.json -o captions.srt",
    )
    parser.add_argument(
        "transcript", nargs="?", type=Path, help="approved UTF-8 transcript"
    )
    parser.add_argument(
        "timings", nargs="?", type=Path, help="Whisper, WhisperX or Remotion JSON"
    )
    parser.add_argument(
        "-o", "--output", type=Path, help="output path ending in .srt, .vtt or .json"
    )
    parser.add_argument(
        "--format",
        choices=_FORMATS,
        help="output format; defaults to the file extension",
    )
    parser.add_argument(
        "--guide", choices=_GUIDES, help="show the quick start in a supported language"
    )
    parser.add_argument(
        "--force", action="store_true", help="replace an existing output file"
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.guide:
        guide = files("caption_retime.guides").joinpath(f"{args.guide}.txt")
        _write_stdout(guide.read_text(encoding="utf-8"))
        return 0
    if args.transcript is None or args.timings is None or args.output is None:
        parser.error("transcript, timings and --output are required")
    output_format = args.format or args.output.suffix.lower().removeprefix(".")
    if output_format not in _FORMATS:
        parser.error("use an .srt, .vtt or .json output path, or specify --format")

    try:
        transcript = _read(args.transcript, _MAX_SCRIPT_BYTES)
        timings = _timings(
            json.loads(_read(args.timings, _MAX_JSON_BYTES, encoding="utf-8-sig"))
        )
        if any(
            _same_file(args.output, path) for path in (args.transcript, args.timings)
        ):
            raise ValueError("the output path would overwrite an input file")
        result = force_align_captions_v1(transcript, timings)
        if output_format == "srt":
            content = format_srt(result.captions)
        elif output_format == "vtt":
            content = format_vtt(result.captions)
        else:
            captions = [item.model_dump(mode="json") for item in result.captions]
            content = json.dumps(captions, ensure_ascii=False, indent=2) + "\n"
        _write_output(args.output, content, force=args.force)
    except CaptionAlignmentV1Error as exc:
        message = {
            "alignment-poor-coverage": "the transcript and timed words differ too much",
            "alignment-input-too-large": "too many words to compare at once; align each chapter separately",
            "asr-caption-bounds-non-monotonic": "the input word intervals overlap or run backwards",
            "asr-caption-invalid": "an input caption has invalid text, timing or confidence",
        }.get(exc.code, str(exc))
        print(f"caption-retime: {message}", file=sys.stderr)
        return 1
    except FileExistsError:
        print(
            "caption-retime: output already exists; use --force to replace it",
            file=sys.stderr,
        )
        return 1
    except (OSError, ValueError, TypeError, OverflowError, RecursionError) as exc:
        print(f"caption-retime: {exc}", file=sys.stderr)
        return 1
    _write_stdout(
        f"{args.output}: {result.matchedWordCount}/{result.canonicalWordCount} words matched\n"
    )
    return 0
