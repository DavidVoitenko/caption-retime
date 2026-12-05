CAPTION RETIME
==============

Download the wheel or source archive from the latest release.
  https://github.com/DavidVoitenko/caption-retime/releases/latest

Read the full guides in 15 languages.
  https://github.com/DavidVoitenko/caption-retime/tree/main/src/caption_retime/guides

Your finished script, with timing from an existing speech transcript.

Example
-------
Automatic transcript: this is api version two
Approved transcript:  This is API version 2.
Result:                The approved wording, with timing inferred from the JSON.

A narration workflow often has two files: a script with the right spelling and
punctuation, and an automatic transcript with word timestamps. Caption Retime
combines them locally and exports SRT, WebVTT or Remotion Caption JSON.

Install and try
---------------
Requires Python 3.11 or later. Use an activated virtual environment if pip is
managed by your operating system.
To install a downloaded wheel, use `python -m pip install ./FILE.whl`.
Replace FILE.whl with the downloaded filename.
The repository and source archive contain the example files.

  git clone https://github.com/DavidVoitenko/caption-retime.git
  cd caption-retime
  python -m pip install .
  caption-retime examples/script.txt examples/words.json -o demo.srt

After installation, processing runs offline and needs no account or model.

Your own files
--------------
  caption-retime script.txt timed-words.json -o captions.srt
  caption-retime script.txt timed-words.json -o captions.vtt
  caption-retime script.txt timed-words.json -o captions.json

The script must be UTF-8. Input timing can come from Whisper JSON generated
with word timestamps, WhisperX JSON, or a Remotion Caption array. Whisper and
WhisperX timestamps are in seconds. Remotion times are in milliseconds. Use a
single spoken language and ordered timing intervals with no overlaps.

Remotion JSON keeps the exact script when you concatenate the text fragments,
including whitespace and line endings. SRT and WebVTT group words into cues
and normalize display spacing. Some SRT players treat angle-bracket tags as
formatting. Use WebVTT for literal display of those tags. Words missing from the
automatic transcript get estimated times. Review these times before publishing.
The command stops if the transcript and timings diverge too far. With large
mismatched inputs, process each chapter separately. The tool expects existing
timings for the same audio and language, so it cannot start from audio alone
or generate translations.

Quick starts
------------
  caption-retime --guide ru
  caption-retime --guide es

Available guides: en, ru, uk, es, pt, de, fr, it, pl, nl, sv, tr, hi, fil, id.
Redirected command output uses UTF-8.
Create the output directory before running. The -o argument is required.
See caption-retime --help for options. Use --force to replace an output file.
Caption Retime requests owner-only access for new files. On filesystems
without POSIX permissions, access depends on the system and mount settings.

Development
-----------
  python -m pip install '.[test]'
  python -m pytest

MIT license. Written by Davyd Voitenko.

The GitHub Actions python-source artifact is the distribution tarball. Its
filesystem ownership and timestamps are normalized before upload.
