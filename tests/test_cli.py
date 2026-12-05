import errno
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from caption_retime.cli import main

SAMPLE = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.parametrize(
    ("suffix", "expected"),
    [("srt", "00:00:00,100"), ("vtt", "WEBVTT"), ("json", "startMs")],
)
def test_cli_accepts_whisper_and_writes_the_requested_format(
    tmp_path, suffix, expected
):
    output = tmp_path / f"captions.{suffix}"
    transcript = SAMPLE / "script.txt"

    assert main([str(transcript), str(SAMPLE / "words.json"), "-o", str(output)]) == 0
    exported = output.read_text(encoding="utf-8")
    assert expected in exported
    if suffix == "json":
        assert "".join(
            item["text"] for item in json.loads(exported)
        ) == transcript.read_bytes().decode("utf-8")
    else:
        assert "The new API is ready!" in exported


def test_whisperx_missing_timings_preserve_approved_copy_and_utf8(tmp_path):
    script = tmp_path / "script.txt"
    script.write_bytes("\ufeffExact\r\nword timing!\r\n".encode("utf-8"))
    whisperx = tmp_path / "words.json"
    whisperx.write_text(
        json.dumps(
            {
                "word_segments": [
                    {"word": "exact", "start": 0.1, "end": 0.4, "score": 0.95},
                    {"word": "word", "start": 0.4, "end": 0.7},
                    {"word": "timing", "start": 0.7, "end": 1.1},
                    {"word": "untimed"},
                    {"word": "zero", "start": 0, "end": 0},
                ]
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "captions.json"

    assert main([str(script), str(whisperx), "-o", str(output)]) == 0
    assert (
        "".join(item["text"] for item in json.loads(output.read_text(encoding="utf-8")))
        == "\ufeffExact\r\nword timing!\r\n"
    )


@pytest.mark.parametrize("flattened", [True, False])
def test_whisperx_interpolated_word_reuses_measured_neighbor_interval(
    tmp_path, flattened
):
    script = tmp_path / "script.txt"
    script.write_text("The new API is ready.", encoding="utf-8")
    words = [
        {"word": "The", "start": 0.1, "end": 0.3, "score": 0.96},
        {"word": "new", "start": 0.3, "end": 0.6, "score": 0.95},
        {"word": "API", "start": 0.3, "end": 0.6},
        {"word": "is", "start": 0.8, "end": 1.0, "score": 0.96},
        {"word": "ready", "start": 1.0, "end": 1.3, "score": 0.97},
    ]
    payload = (
        {"word_segments": words} if flattened else {"segments": [{"words": words}]}
    )
    whisperx = tmp_path / "words.json"
    whisperx.write_text(json.dumps(payload), encoding="utf-8")
    output = tmp_path / "captions.json"
    args = [str(script), str(whisperx), "-o", str(output)]

    assert main(args) == 0
    captions = json.loads(output.read_text(encoding="utf-8"))
    assert "".join(caption["text"] for caption in captions) == "The new API is ready."
    assert captions[2]["text"] == " API"
    assert captions[2]["startMs"] > words[2]["start"] * 1_000
    assert captions[2]["endMs"] > captions[2]["startMs"]

    words[2]["score"] = 0.90
    whisperx.write_text(json.dumps(payload), encoding="utf-8")
    assert main([*args, "--force"]) == 1
    assert json.loads(output.read_text(encoding="utf-8")) == captions


def test_remotion_captions_accept_optional_page_break_metadata(tmp_path):
    script = tmp_path / "script.txt"
    script.write_text("Hello, world!", encoding="utf-8")
    timing = tmp_path / "words.json"
    timing.write_text(
        json.dumps(
            [
                {"text": "hello", "startMs": 100, "endMs": 300, "pageBreakAfter": True},
                {"text": " world", "startMs": 900, "endMs": 1_200},
            ]
        ),
        encoding="utf-8",
    )
    output = tmp_path / "captions.json"

    assert main([str(script), str(timing), "-o", str(output)]) == 0
    captions = json.loads(output.read_text(encoding="utf-8"))
    assert "".join(caption["text"] for caption in captions) == "Hello, world!"
    assert [(caption["startMs"], caption["endMs"]) for caption in captions] == [
        (100, 300),
        (900, 1_200),
    ]


def test_different_transcript_and_input_overwrite_leave_existing_files_intact(tmp_path):
    source = SAMPLE / "script.txt"
    script = tmp_path / "script.txt"
    script.write_bytes(source.read_bytes())
    timing = tmp_path / "words.json"
    timing.write_text(
        '[{"text": "unrelated", "startMs": 0, "endMs": 500}]', encoding="utf-8"
    )
    assert main([str(script), str(timing), "-o", str(timing), "--force"]) == 1
    assert "unrelated" in timing.read_text(encoding="utf-8")
    output = tmp_path / "captions.srt"
    assert main([str(script), str(timing), "-o", str(output)]) == 1
    assert not output.exists()
    output.write_bytes(b"existing captions")
    args = [str(script), str(SAMPLE / "words.json"), "-o", str(output)]
    assert main(args) == 1
    assert output.read_bytes() == b"existing captions"
    assert main([*args, "--force"]) == 0
    assert b"Welcome back." in output.read_bytes()


def test_symlink_loop_is_reported_as_an_output_error(tmp_path, capsys):
    output = tmp_path / "loop.srt"
    try:
        output.symlink_to(output.name)
    except (NotImplementedError, OSError):
        pytest.skip("symlink creation is unavailable")

    args = [str(SAMPLE / "script.txt"), str(SAMPLE / "words.json"), "-o", str(output)]
    assert main(args) == 1
    assert "caption-retime:" in capsys.readouterr().err
    assert output.is_symlink()


@pytest.mark.parametrize(
    "language",
    [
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
    ],
)
def test_each_guide_is_packaged(language, capsys):
    assert main(["--guide", language]) == 0
    text = capsys.readouterr().out
    assert "caption-retime examples/script.txt examples/words.json -o demo.srt" in text
    assert "caption-retime --help" in text


def test_redirected_stdout_can_write_unicode_on_a_legacy_code_page(tmp_path):
    env = {**os.environ, "PYTHONIOENCODING": "cp1252:strict"}
    command = [sys.executable, "-m", "caption_retime"]
    guide = subprocess.run(
        [*command, "--guide", "ru"], env=env, capture_output=True, check=True
    )
    assert "Сохраните сценарий" in guide.stdout.decode("utf-8")

    output = tmp_path / "субтитры.srt"
    result = subprocess.run(
        [
            *command,
            str(SAMPLE / "script.txt"),
            str(SAMPLE / "words.json"),
            "-o",
            str(output),
        ],
        env=env,
        capture_output=True,
        check=True,
    )
    assert "субтитры.srt: 6/7 words matched" in result.stdout.decode("utf-8")
    assert output.is_file()


def test_output_can_be_created_on_filesystems_without_hard_links(tmp_path, monkeypatch):
    def fail_link(*args):
        raise OSError(errno.ENOTSUP, "hard links unsupported")

    monkeypatch.setattr("caption_retime.cli.os.link", fail_link)
    output = tmp_path / "captions.vtt"
    args = [str(SAMPLE / "script.txt"), str(SAMPLE / "words.json"), "-o", str(output)]
    previous_umask = os.umask(0o022)
    try:
        assert main(args) == 0
    finally:
        os.umask(previous_umask)
    if os.name == "posix":
        assert stat.S_IMODE(output.stat().st_mode) == 0o600
    assert output.read_text(encoding="utf-8").startswith("WEBVTT")
    assert main(args) == 1
    assert sorted(tmp_path.iterdir()) == [output]
