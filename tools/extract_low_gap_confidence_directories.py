#!/usr/bin/env python3
"""Write song directories whose GAP result has Low confidence to a text file."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


def low_confidence_directories(report: Path) -> list[Path]:
    """Read a main or review report and return directories with Low GAP confidence."""
    report = report.expanduser().resolve()
    if not report.is_file():
        raise ValueError(f"Report is not an existing file: {report}")

    directories: list[Path] = []
    seen: set[Path] = set()
    chart_directory: Path | None = None
    audio_directory: Path | None = None
    low_confidence = False

    def finish_entry() -> None:
        directory = chart_directory or audio_directory
        if low_confidence and directory is not None and directory not in seen:
            seen.add(directory)
            directories.append(directory)

    for line in report.read_text(encoding="utf-8-sig").splitlines():
        if line.startswith("Processed: "):
            finish_entry()
            chart_directory = None
            audio_directory = None
            low_confidence = False
        elif line.startswith("Chart: "):
            if chart_directory is not None or low_confidence:
                finish_entry()
                chart_directory = None
                audio_directory = None
                low_confidence = False
            chart_path = Path(line.removeprefix("Chart: ").strip()).expanduser()
            chart_directory = chart_path.resolve().parent
        elif line.startswith("Audio: "):
            if low_confidence:
                finish_entry()
                chart_directory = None
                audio_directory = None
                low_confidence = False
            audio_path_text = line.removeprefix("Audio: ").strip()
            if chart_directory is None and audio_path_text.casefold() != "not found":
                audio_directory = Path(audio_path_text).expanduser().resolve().parent
        elif line.startswith("Confidence: "):
            value = line.removeprefix("Confidence: ").strip()
            low_confidence = (
                bool(value)
                and value.split(maxsplit=1)[0].casefold() == "low"
            )

    finish_entry()
    return directories


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Write song directory paths for report entries whose GAP confidence "
            "is Low."
        )
    )
    parser.add_argument("--report", required=True, help="Analysis report to parse.")
    parser.add_argument(
        "--output",
        required=True,
        help="Text file to write; each line contains one song directory.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an existing output file.",
    )
    args = parser.parse_args()

    report = Path(args.report).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    if output == report:
        parser.error("--output must not be the same file as --report.")
    if output.exists() and not args.overwrite:
        parser.error(
            "Output already exists; choose another path or use --overwrite: "
            f"{output}"
        )

    try:
        directories = low_confidence_directories(report)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            "".join(f"{directory}\n" for directory in directories),
            encoding="utf-8",
        )
    except (OSError, UnicodeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    print(f"Low-confidence song directories: {len(directories)}")
    print(f"Directory list written to: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
