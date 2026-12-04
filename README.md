# Karaoke TXT Song Timing Analysis

Analyze UltraStar Deluxe karaoke charts against their audio to estimate
whether the chart's `#GAP` value should be adjusted and, optionally, verify
whether its `#BPM` should be corrected. The tool uses WhisperX transcription
and word timestamps to compare chart lyrics with the recorded vocals, then
writes its findings to a text report. GAP analysis uses the opening lyrics;
optional BPM analysis checks consecutive 45-second sections across the full
song and is disabled by default. Demucs separates the vocals before
transcription so both GAP and optional BPM analysis use the isolated vocal
stem.

For sample output visuals, jump to the [analysis graphs](#example-analysis-graphs).

## Quick start

Install [Python 3.13](https://www.python.org/downloads/) (Python 3.12 is also
supported) and
[Poetry 2.5.1 or later](https://python-poetry.org/docs/#installation). You
also need FFmpeg with `ffmpeg` and `ffprobe` on your `PATH`. On Ubuntu or
Debian, install FFmpeg with `sudo apt install ffmpeg`. If you plan to use CUDA,
make sure your PyTorch and CUDA setup is compatible; otherwise use
`--device cpu`.

Clone the repository and install its dependencies:

```sh
git clone https://github.com/jonbike/karaoke-txt-song-timing-analysis.git
cd karaoke-txt-song-timing-analysis
poetry env use python3.13
poetry install
mkdir -p "$HOME/Music/Karaoke-Reports"
cd karaoke_txt_song_timing_analysis
```

If you use Python 3.12, replace `python3.13` with `python3.12`.

Start with a read-only analysis of one song. Without `--write-gap` or
`--write-bpm`, the tool does not modify chart files:

```sh
poetry run python karaoke_txt_song_timing_analysis.py \
  --source "/media/myname/Karaoke/English/A-Song - Their Song" \
  --report "$HOME/Music/Karaoke-Reports/report.txt" \
  --language en \
  --model medium \
  --device cuda \
  --match-threshold 0.55
```

The tool creates the main report and a companion report named
`report_review.txt`. Review the suggested GAP and confidence in the main
report. The review report highlights larger GAP corrections, failed or
uncertain analyses, and unresolved timing-drift warnings. When `--bpm` is
enabled, a Medium or High confidence BPM estimate below the 0.10% write
threshold clears an opening-only warning from the review list; the warning
still appears in the main report.

Many songs only need a GAP correction, so start with GAP and see whether that
addresses the timing issue. If the suggestion looks right, rerun the same
command with `--write-gap` to write an eligible correction for that song. The
tool only writes suggestions that pass its confidence and size checks.

If you also suspect the chart BPM is wrong, first run a read-only BPM analysis
by adding `--bpm` and inspect both reports. To write an eligible BPM change,
run with both `--bpm` and `--write-bpm`. A BPM write also enables GAP writing
and triggers a second analysis to recalculate GAP using the updated BPM.

Some songs will not have enough reliable lyric matches for a GAP or BPM
suggestion. Use the reports to find these cases; the
[`extract_low_gap_confidence_directories.py`](#extract-low-confidence-gap-results)
helper can collect song directories with Low GAP confidence for closer review.
After applying a change, play the song against the chart and check the timing
manually.

## License

Copyright (C) 2026 Jonathan Moore. This project is licensed under the GNU
General Public License, version 3 only. See [LICENSE](LICENSE) for the full
license text.

By default, analysis does not change chart or audio files. Optional `#GAP` and
`#BPM` updates are available with `--write-gap` and `--write-bpm`; see
[Writing suggested chart values](#writing-suggested-chart-values) before enabling
them.

## Requirements

- Python 3.12 or 3.13 (Python 3.14 is not supported by the current
  WhisperX dependency)
- [Poetry](https://python-poetry.org/) 2.5.1 or later (needed to resolve the
  project dependencies for Python 3.12 and 3.13)
- Project Python packages, including WhisperX, Demucs, and `korean-romanizer`;
  install them with `poetry install` as described in [Installation](#installation).
- An FFmpeg distribution providing the `ffmpeg` and `ffprobe` command-line
  tools on your `PATH`. These are used when BPM analysis is disabled (the
  default) to inspect the audio codec and create a temporary opening clip
  before vocal separation.
- Audio files supported by WhisperX, such as MP3, M4A, WAV, FLAC, OGG, AAC,
  Opus, or MP4 containers with an audio stream

Poetry installs the project's Python dependencies, including
`korean-romanizer` for Korean lyric matching and Demucs for music source
separation. WhisperX and its transcription dependencies are declared for Linux
and Windows. Windows dependency resolution and runtime behavior have not yet
been tested, so Windows support is intended but unverified. Demucs 4.1.0's
PyTorch dependency constraints allow it on Linux and Windows; macOS is not
supported by this dependency setup.

The selected WhisperX model is downloaded the first time it is used and then
reused from the local cache for subsequent songs. CPU inference is supported;
CUDA can be selected on a machine with a compatible CUDA/PyTorch setup. Demucs
runs on the same device selected for analysis (`cpu` by default, or `cuda` when
requested). It writes its `vocals.wav` stem to an isolated temporary
directory; that directory is removed after the song has been analyzed. Demucs
failures are reported and do not silently fall back to transcribing the
original mix. The WhisperX transcription model is loaded once per song and
reused for its opening and optional full-song BPM sections.
When BPM analysis is disabled (the default), `ffmpeg` is used to make a
temporary, stream-copied clip one second longer than the selected opening
window before Demucs runs. The script probes the first audio stream to choose a
matching snippet extension; for example, MP2 audio in a file named `.mp3` is
written into a temporary `.mp2` snippet instead of being incorrectly muxed as
MP3. When BPM analysis is enabled with `--bpm`, Demucs receives the full audio
so every BPM section remains available. If a song encounters a CUDA/GPU error
while CUDA is selected, including WhisperX's batch-size memory error or an
error during full-song BPM section transcription, that song is retried once
using CPU and `int8`; the next song still uses the originally selected device.

GStreamer is not used directly by this project and does not need to be
installed for it.

When WhisperX detects Korean and chart lyrics contain no Hangul, aligned
Whisper words are romanized using Revised Romanization for lyric matching.
Korean-script charts continue to be matched against the original Hangul
transcription. The transcription shown in the report remains WhisperX's
original output.

## Installation

From the cloned repository's root directory, install the project and its
dependencies:

```sh
poetry install
```

## Preparing your files

Pass `--source` a directory containing UltraStar `.txt` chart files and their
audio. The directory is searched recursively. Each chart should include valid
`#BPM` and `#GAP` values and lyric note lines with usable timings.

Songs are typically organized in their own directories, each containing the
UltraStar text chart, song audio track, video, and any cover art or other
images. For analysis, the chart and its matching audio are required. A video
file can be used when the chart's audio reference points to a video container
that includes an audio stream; cover art and other images are not used.

To process only selected song directories, `--source` can instead point to a
UTF-8 text file containing one directory path per line. Blank lines are
ignored. Paths can be absolute or relative to the list file's directory. Each
listed directory is searched recursively; overlapping entries are handled
without processing the same chart more than once. If any listed path does not
exist or is not a directory, the command stops and identifies its line number.
For example, `unfinished-folders.txt` could contain:

```text
/music/Karaoke/Artist A - Song One
../Karaoke/Artist B - Song Two
```

Then pass the list file as `--source`:

```sh
poetry run python karaoke_txt_song_timing_analysis/karaoke_txt_song_timing_analysis.py --source "~/Music/unfinished-folders.txt" --report "~/Music/retry_report.txt" --language en --device cpu --model small --match-threshold 0.55
```

To create a list of charts missing from a previous report or whose analysis
failed, use [`generate_retry_list.py`](#retry-unfinished-song-directories),
described in the [Tooling](#tooling) section.

Audio is found from the chart's `#AUDIO` entry (or legacy `#MP3` entry), or by
looking for a supported audio file with the same base name in the chart's
directory. If a chart references an audio file, that reference must resolve to
a supported audio file. MP4 containers are supported when they contain an
audio stream. If a referenced file exists but has an unsupported extension, the
report identifies that file type separately from a missing file.

## Tooling

The repository includes two helper scripts for building `--source` directory
lists from analysis reports.

### Retry unfinished song directories

`generate_retry_list.py` compares the original source tree with the main
analysis report. It lists a song directory if any chart in that directory is
missing from the report or has a status other than `Analysis complete`. This
is useful after an interrupted run or when a chart worker failed. It reads the
base report and all numbered rollover parts automatically:

```sh
poetry run python tools/generate_retry_list.py \
  --source "~/Music/Testing" \
  --report "~/Music/gap_report.txt" \
  --output "~/Music/unfinished-folders.txt"
```

The output contains one unique song directory per line and can be passed to
the analysis program as `--source`. Keep it outside the scanned source tree so
it is not mistaken for a chart on later runs. Existing output files are
preserved unless `--overwrite` is supplied.

### Extract Low-confidence GAP results

`extract_low_gap_confidence_directories.py` finds report entries whose GAP
result has `Confidence: Low`. It accepts either the main analysis report or
the companion review report, including all numbered rollover parts, and writes
one unique full song directory path per line. For the main report, it takes the
directory from the chart path; for review entries without a chart path, it uses
the audio path. BPM confidence does not affect selection.

```sh
poetry run python tools/extract_low_gap_confidence_directories.py \
  --report "~/Music/gap_report.txt" \
  --output "~/Music/low-gap-confidence.txt"
```

Pass the output file to `--source` to analyze those directories again. Existing
output files are preserved unless `--overwrite` is supplied.

## Usage

Run the analysis from the repository root. For example:

```sh
poetry run python karaoke_txt_song_timing_analysis/karaoke_txt_song_timing_analysis.py --source "~/Music/Testing" --report "~/Music/gap_report.txt" --model small --device cpu --match-threshold 0.55 --write-gap
```

This scans `~/Music/Testing` and its subdirectories, analyzes charts using the
WhisperX model `small` on the CPU with automatic language detection, and writes
the report to `~/Music/gap_report.txt`. The quoted home-directory paths are
expanded by the program. In this example, `--write-gap` also enables eligible
chart updates; omit it to produce a report without changing chart files.

To specify a language instead of using automatic detection, pass a WhisperX
language code, for example `--language de` for German.
For Korean songs with a mix of Korean and English lyrics, explicitly setting
`--language ko` skips automatic language identification and may improve
transcription and the resulting GAP confidence compared with automatic
language detection.

For CUDA inference, run the script from the `karaoke_txt_song_timing_analysis/`
directory. This example with the `medium` model and a batch size of 32 worked
well on a reasonably powerful laptop:

```sh
poetry run python karaoke_txt_song_timing_analysis.py --source "~/Music" --report "~/Music/gap_report_english.txt" --language en --model medium --device cuda --match-threshold 0.55 --batch-size 32
```

For CPU inference, run the script from the same directory:

```sh
poetry run python karaoke_txt_song_timing_analysis.py --source "~/Musik/Karaoke/ultrastar-es.org/English/Madonna - Like a Virgin" --report "~/Music/new-gap_report_english.txt" --language en --model medium --device cpu --match-threshold 0.55
```

Both examples only generate reports; they do not modify chart files. Chart
updates must be explicitly enabled with a command-line switch: use `--write-gap`
for GAP updates, or `--write-bpm` with `--bpm` for BPM updates (which also
enables GAP writing).

The settings in these examples worked well in practice. Depending on the audio
and transcription, increasing `--match-threshold` or trying a larger WhisperX
model may improve results. A higher threshold is stricter and may reject some
valid matches, while larger models require more compute and memory.

## BPM differences and timing drift

A small BPM difference can accumulate into a noticeable timing offset over a
song. For example, changing a four-minute song from 256 BPM to 255 BPM is a
difference of about 0.39% relative to 256 BPM. Assuming the song starts aligned
and both tempos stay constant, that one-BPM decrease can put the chart about
0.82 seconds out of sync by 3:30 and about 0.94 seconds out of sync by 4:00.
The words may therefore feel increasingly early or late even though the BPM
values differ by only one.

The default BPM write threshold is 0.10% of the current chart BPM, evaluated
after rounding the suggestion to the three decimal places written to the chart.
At 256 BPM, a one-BPM change is about 0.39%, so it passes the size threshold;
confidence and the other write safeguards must still pass. This threshold is a
minimum write size, not a guarantee that a suggested tempo is correct. Listen
to the song and review its analysis before accepting a BPM change, especially
for songs whose tempo varies.

The report is created or overwritten at the path given by `--report`. It
includes each chart's original and current `#GAP` and `#BPM` values as adjacent
pairs, followed by suggestions, confidence, analysis details, and any reason a
suggestion was withheld or a chart could not be analyzed. If no update is
written, the current value matches the original; successful updates show the
new chart value as current. A companion report with `_review` appended to the
filename is also created or overwritten (for example, `gap_report.txt` produces
`gap_report_review.txt`). It lists eligible Medium/High GAP suggestions whose
absolute correction is at least 1,000 ms, every song that triggers the opening
timing-drift warning described below, every song that triggers a later GAP
recheck, every unresolved full-song GAP fallback, and every failed analysis
with its chart path and failure reason.
Both reports are updated after each song is processed. Each report part is
limited to 25 MiB by default. When the next complete song entry would exceed
the limit, the tool starts a numbered part such as `gap_report.part-002.txt`;
it never splits a song's entry. Each part repeats the report header so it can
be read on its own. The review report rolls over independently using the same
limit. Set `--report-max-size-mib` to change the limit. On a new run, existing
numbered parts for these report names are removed along with the reports being
overwritten. The command prints the paths of any additional parts to the
terminal.

When an opening GAP estimate differs from the current `#GAP` by more than
3,000 ms, the tool rechecks it using the existing 45-second middle and end BPM
sample windows, but evaluates each sample with the normal GAP confidence
criteria. Both section evaluations must be Medium or High confidence, span at
least 30 chart seconds, and have GAP estimates within 300 ms of each other. If
their median is within 300 ms of the opening estimate, the tool keeps the
opening estimate as the GAP suggestion for writing. If the later median
differs, it uses that median, provided both section evaluations passed. If
either sample is unavailable, fails the GAP criteria, or the estimates suggest
timing drift, the GAP suggestion is withheld. The main report records every
triggered recheck, including the opening estimate, each section's GAP
evaluation, and any reason it could not confirm a GAP. The compact review
report includes eligible corrections, timing-drift warnings, and unresolved
rechecks. A confirmed correction under 1,000 ms is omitted unless there is a
timing-drift warning.

If the normal GAP path leaves confidence Low or unavailable, including after
any required large-correction recheck, the tool runs a full-song fallback. It checks
the opening and consecutive sections of up to 45 seconds with the same GAP
match-quality rules used before BPM samples are accepted. At least two usable
sections must span 30 seconds, agree within 300 ms, and show no timing trend
over 300 ms across the sampled span. The tool combines the agreeing matches
and applies the usual GAP confidence and maximum-correction limits. A fallback
cannot override `--max-correction-ms`; if the checks still fail, GAP remains
withheld and the result is recorded in both reports. With `--bpm`, the fallback
reuses the full-song sections already transcribed for BPM. In GAP-only mode,
the full track is prepared and sampled only when the normal GAP checks need
fallback evidence. A successful fallback can satisfy the existing GAP
confidence gate for a BPM write, but it does not change the BPM estimate,
confidence, or size limits.

## Decision diagrams

The decision diagrams show the normal GAP route, the full-song fallback, and
the separate BPM confidence and write gates:

![GAP-only decision path](docs/figures/gap-only-decision-path.png)

![GAP and BPM decision path](docs/figures/gap-bpm-decision-path.png)

### Example analysis graphs

The GAP example shows an opening estimate checked against later song
sections. The BPM example shows the distributed full-song samples, including
a rejected section.

![GAP correction and later-section verification example](docs/figures/gap-large-correction-example.png)

![Full-song BPM sampling example](docs/figures/bpm-full-song-example.png)

The diagrams are generated by `tools/generate_decision_diagrams.py`. To
regenerate the PNG and SVG files after editing the diagram source, install
Matplotlib in the active Python environment and run:

```sh
poetry run python tools/generate_decision_diagrams.py
```

The main report header records the full command line used to run the analysis
and lists defaults for options omitted from it. Omitted opening-window options
are shown as `automatic`, because their windows may extend to cover late
opening lyrics. When `--allow-small-updates` is set, the report notes that the
standard size thresholds are bypassed; any GAP or BPM write that relies on
this option also states that explicitly in its write status.

## Typical workflow and review tips

How much to review manually depends on the size of your collection and the
time you have:

The medium-size WhisperX model has given good results in practice, though
transcription quality can vary with the audio and lyrics.

If you are starting with a new collection or tuning your settings, first run a
small batch without `--write-gap` or `--write-bpm`. Review the main and
companion reports and listen to a few results before deciding whether to
enable chart updates for a larger run.

- **A handful of songs:** Review each result and play back the songs to check
  that the suggested timing works in practice. A report is an estimate, so
  listening is the best way to catch a chart that still feels out of sync.
- **Hundreds of songs:** Use the companion `_review` report to prioritize
  eligible Medium/High-confidence GAP suggestions with corrections of at least
  1,000 ms, songs flagged for possible timing drift, and all failed analyses.
  It does not include every Medium/Low-confidence result; use the main report
  to find and review those as well. Check larger corrections and uncertain
  results before deciding whether to write them.
- **Thousands of songs:** You may decide to accept High-confidence GAP
  suggestions with less manual checking, then focus your time on Medium/Low
  confidence, large corrections, and timing-drift warnings. The right balance
  depends on how many songs need review and how much time you can spend.

By default, the tool skips GAP changes smaller than 100 ms and BPM changes
smaller than 0.10%. These thresholds help with large catalogues by avoiding
chart edits for small adjustments, making it easier to see which song files
were meaningfully changed. To write smaller changes, add
`--allow-small-updates` alongside `--write-gap` and/or `--write-bpm`.

BPM analysis is optional (`--bpm`) and checks the full song in consecutive
45-second sections. Each section must pass the same context and match-quality
checks used for GAP estimates before it can contribute to the BPM trend.
Check BPM suggestions and their separate BPM confidence in the main report;
the companion `_review` report is focused on failed analyses, GAP corrections,
GAP checks triggered by large corrections, and timing-drift warnings. A BPM
estimate can have high BPM confidence but still be diagnostic-only when GAP
confidence is too low. Even a confident BPM suggestion is worth checking by
listening. If you enable `--write-bpm`, the
tool updates an eligible BPM and runs one more analysis to recalculate GAP and
verify BPM; it does not apply another BPM correction in that same run. Review
the result and run the tool again if another adjustment seems warranted. Songs
that speed up or slow down may not have one constant BPM, so any single
suggested tempo is a compromise.

## Resuming after an interruption

Charts are processed in sorted path order. After each chart finishes, its
result is appended to both reports and flushed to disk. If a run stops, the
main report therefore records charts that completed; a chart that was still
being analyzed when the run stopped may not have an entry. Check its `Chart:`
paths to identify completed charts, and include the interrupted chart in any
retry.

There is no automatic resume or skip option. Starting the command again with
the same `--report` path creates new reports and starts processing from the
beginning; save the existing main and review reports elsewhere first if you
need to keep them. To retry only unfinished charts, make a source directory
containing those charts and their audio, preserving any relative paths used by
chart audio references, or generate a directory list with the helper described
in [Preparing your files](#preparing-your-files) and pass that list to
`--source`. Alternatively, rerun the original source if reprocessing completed
charts is acceptable.

In a Linux terminal, **Ctrl+Z suspends the process; it does not stop it**. The
same run can continue from where it paused: use `jobs -l` to find its job
number, then run `fg %1` (replace `1` with the job number shown). Press Ctrl+C
only if you intend to stop that resumed run. A suspended process remains alive
and may continue holding GPU memory and temporary files.

Demucs working files are created in temporary directories named
`karaoke-demucs-*` under the system temporary directory (commonly `/tmp`).
Python normally removes them when analysis of a song exits, including when
Ctrl+C interrupts it. A suspended run keeps its temporary directory; a forced
kill, crash, or power loss may leave one behind. After confirming no analysis
process is still running, you can inspect matching directories and remove
only confirmed leftovers from this tool.

Use `--report-level summary` to write only the key settings and per-chart
results. The default `--report-level all` keeps the detailed report. When
`--write-gap` is enabled, either report level includes the result of each
chart's `#GAP` write attempt.

## Options

| Option | Default | Description |
| --- | --- | --- |
| `--help` | — | Show the command-line options and exit. |
| `--source` | Required | Directory containing charts and matching audio, or a UTF-8 text file listing song directories (one per line). Relative paths in a list file are resolved relative to that file. |
| `--report` | Required | Text report path; an existing report at this path is overwritten. |
| `--report-max-size-mib` | `25` | Maximum size of each report and review part before rollover. Entries are kept whole. |
| `--report-level` | `all` | Report detail level: `all` for full diagnostics or `summary` for key results. |
| `--language` | Automatic detection | WhisperX language code, such as `de` for German. |
| `--model` | `medium` | WhisperX model name. |
| `--device` | `cpu` | Inference device: `cpu`, `cuda`, or `both` (one CPU and one CUDA song at a time). |
| `--compute-type` | Device-dependent | WhisperX compute type; defaults to `int8` on CPU and `float16` on CUDA. In `both` mode, those defaults apply to their respective workers; an explicit value is used on both. |
| `--batch-size` | `4` | WhisperX transcription batch size. Choose `4`, `8`, `16`, `32`, or `64`; larger batches use more memory. |
| `--match-threshold` | `0.55` | Minimum fuzzy word similarity from 0 to 1. Lower values allow less-exact matches. |
| `--audio-opening-seconds` | `60` | Fixed audio opening window when specified; if omitted, starts at 60 seconds and may extend to cover the first three informative lyrics plus 30 seconds. |
| `--chart-opening-seconds` | `60` | Fixed chart opening window when specified; if omitted, starts at 60 seconds and may extend to cover the first three informative lyrics. |
| `--max-correction-ms` | `15000` | Maximum correction allowed for a GAP suggestion. |
| `--bpm` | Off | Enable BPM analysis across the full song in consecutive 45-second sections. |
| `--write-gap` | Off | Update charts when a GAP suggestion is eligible; implied by `--write-bpm`. |
| `--write-bpm` | Off | Update eligible BPM suggestions; requires `--bpm`, also enables GAP writing, and reanalyzes after a BPM update. |
| `--allow-small-updates` | Off | Allow GAP and BPM writes below their normal size thresholds; other write safeguards still apply. |
| `--debug` | Off | Include full exception tracebacks in the report. |

### Running on CPU and CUDA together

Use `--device both` to analyze up to two songs at once: one on CPU and one on
CUDA. This mode is opt-in; `--device cpu` and `--device cuda` continue to
process one song at a time. In `both` mode, reports are written by the parent
process as complete song results finish, so entries appear in completion order
rather than sorted path order. Worker log output is grouped by song and shown
when that song's analysis finishes. Progress includes an estimated finish time
based on the average completion rate observed so far; it is approximate and
should become more useful as more charts complete. Progress counts chart files,
not source-list lines or song directories. A directory with multiple duet
charts contributes multiple jobs to the total.

If a CUDA analysis encounters a CUDA/GPU error, including WhisperX's
batch-size memory error or during full-song BPM section transcription, its song
waits for the CPU worker slot and is retried there with `int8`. It does not
start an additional CPU analysis while that slot is occupied. `--device both`
may or may not be faster: CPU, memory, or disk contention can offset the
benefit of overlapping work.
Benchmark it with representative songs on your machine before relying on a
speedup. Use `--device both` with caution: whether it is suitable depends on
your hardware resources, including CPU, GPU, and memory capacity.

## Writing suggested chart values

Without `--write-gap` or `--write-bpm`, chart and audio files are read only.
`--write-gap` updates a chart only when the GAP estimate has Medium or High
confidence, is finite, and differs from the current value by at least 100 ms.
`--write-bpm` requires `--bpm` and updates only finite, positive BPM
suggestions with Medium or High confidence, and only when the proposed change
is at least 0.10% of the current BPM. The threshold is evaluated after rounding
the suggestion to the three decimal places written to the chart; smaller
changes remain visible in the report but are not written. Add
`--allow-small-updates` to bypass only these GAP and BPM size thresholds. The
option does not enable writing by itself: `--write-gap` and/or `--write-bpm`
are still required. Confidence, finite-value, stale-chart, and all other write
safeguards remain in effect. Enabling `--write-bpm` also enables GAP writing.
If a BPM change is written, the tool first updates only `#BPM`, then reanalyzes
the chart using that new tempo and uses the second pass to verify BPM and
calculate the GAP to write. It never writes the stale first-pass GAP alongside
a BPM change, and does not apply a second BPM correction automatically. The
proposed BPM remains provisional until the second pass returns a usable Medium
or High confidence BPM estimate. If that check is Low, unavailable, or the
second analysis fails, the tool restores the original BPM and recalculates GAP
against the restored tempo before writing GAP. If it cannot restore the BPM,
it withholds the GAP write and reports the failure. The original chart backup
is retained through the update, validation, and any rollback. Reports show
original and current GAP and BPM values as adjacent pairs, including after a
BPM update or rollback.
If the BPM is not changed, the first-pass GAP can be written normally. When
only GAP is eligible, it is written from the first pass. If the second analysis
passes validation, its GAP result is written only if it passes the normal GAP
confidence and size thresholds.
Before changing a chart, the tool refreshes a sibling backup named
`<chart-stem>.bak` (for example, `song.bak` for `song.txt`). If that backup
already exists, it is moved into a `backups/` subdirectory before the latest
backup is created. Archived names start with the local date and time in
`YYYY-MM-DD-THH-MM-SS` format, followed by a sequence number and the original
`.bak` filename, for example `backups/2026-11-08-T11-33-56_000_song.bak`.
Existing archive files are never overwritten. Audio files are never modified.
Review the report and keep backups before enabling chart updates.

When a BPM correction is available, reports also show its signed percentage
relative to the current BPM: `(suggested BPM - current BPM) / current BPM ×
100`. A positive percentage means an increase to the chart tempo; a negative
percentage means a decrease. This describes the suggested chart `#BPM` change,
not a change to the audio playback speed. Diagnostic-only estimates are
labeled accordingly.

## How GAP estimates handle outliers

The GAP estimate is a context-weighted median of timing offsets from accepted
ordered lyric matches. A match receives more weight when its offset agrees
with adjacent lyric matches within 8 chart seconds, and less when nearby
matches disagree or it has no nearby context. Similarity still controls
whether a match meets `--match-threshold`; it only adjusts the weight slightly
after acceptance. Matches are not discarded solely because their offsets are
far from the estimate. The weighted median absolute deviation (MAD) describes
the spread and contributes to confidence.

Confidence depends on context-supported informative matches and their
distribution across lyric phrase groups, not only on the raw match count.
High confidence requires at least five supported informative matches across
at least two phrase groups, weighted MAD no greater than 600 ms, and at least
two strong supported matches. Strong-match similarity must be at least
`min(1.0, max(match threshold + 0.12, 0.67))`. With the default threshold of
`0.55`, the strong-match cutoff is `0.67`; the cutoff can never exceed the
maximum similarity score of `1.0`.
Medium confidence requires at least three
supported informative matches across two phrase groups and weighted MAD no
greater than 1,000 ms. This avoids treating a cluster of repeated words in one
short phrase as broad evidence. A high MAD or insufficiently distributed
support can therefore make a result Low confidence and prevent it from being
recommended or written, even though the weighted median still provides a
diagnostic estimate.

The report also warns when at least 10 opening matches spanning at least 20
chart seconds show a Theil-Sen offset trend of at least 1,000 ms across that
span, with trend-fit residual MAD no greater than 1,000 ms. This can indicate
BPM drift is affecting the GAP estimate. The warning is diagnostic only: it
does not change the GAP estimate, confidence, or write eligibility. The
companion `_review` report includes every song with this warning, even if its
GAP correction would not otherwise qualify for that report. This warning is
covered by a regression test using a real opening-match example with a
localized outlier.

## Limitations

- The tool is not perfect and cannot reliably detect a suitable GAP or BPM
  for every song. Synthesized vocals, unusual vocal sounds, local dialects,
  pronunciation differences, or lyrics that differ from the chart can make
  transcription and lyric matching difficult. Confidence scores help describe
  the available evidence, but do not guarantee that a suggestion is correct.
  Whenever possible, listen to the song and verify suggested GAP and BPM
  values before relying on or writing them.
- GAP analysis starts with the opening audio and chart windows, mapping chart
  word times into audio time using the current `#GAP`. If fewer than three
  informative chart words (at least three characters each) fall in both
  initial windows, or the first lyric is expected in the latter half of the
  audio window, the windows extend to at least 90 seconds and far enough to
  include the first three informative chart words, unless the corresponding
  opening-window option was explicitly specified. Explicitly specified audio
  and chart windows are fixed independently. The audio window includes
  an additional 30 seconds after those words; the chart window ends at the
  third word's chart time. This allows long intros, including starts later than
  90 seconds, to be analyzed without extending the chart window by the current
  `#GAP`. Configured windows are never shortened. When BPM verification is off,
  Demucs is normally run on a temporary audio clip one second longer than the
  selected audio window. If the opening GAP correction exceeds 3,000 ms, the
  tool also separates the full track for the later GAP recheck; with `--bpm`,
  the full audio is already available for later samples.
  It does not transcribe the entire song for the GAP estimate.
- Charts without a valid BPM, GAP, lyric timings, or matching audio cannot
  produce a GAP suggestion. The report records the reason.
- BPM verification is disabled by default. Enable it with `--bpm`; it
  checks consecutive sections across the full song. The opening sample reuses
  the opening GAP matches, and every later 45-second section is transcribed.
  Each section uses the GAP match-quality checks before entering the BPM fit.
  Without `--bpm`, opening matches are
  still checked for a possible timing-drift warning, but no BPM estimate or
  suggested `#BPM` is produced. BPM confidence in the report reflects the BPM
  samples themselves; Low or unassessed GAP confidence is shown separately as
  a reason the BPM result cannot be applied.

## Running the tests

After installing the project dependencies, run the test suite from the
repository root with:

```sh
poetry run python -m unittest discover -s tests
```

This discovers and runs the test modules in `tests/` using Python's built-in
`unittest` framework.

## Acknowledgments

This project was developed by Jonathan Moore, with assistance from
AI-powered development tools, including GitHub Copilot and OpenAI GPT-6 Luna
(medium reasoning effort).
