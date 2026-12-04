"""Helpers for locating analysis report rollover parts."""

from __future__ import annotations

from pathlib import Path
import re


def report_parts(report: Path) -> list[Path]:
    """Return a report and its numbered rollover parts in part order."""
    report = report.expanduser().resolve()
    numbered_name = re.fullmatch(r"(.+)\.part-(\d{3,})", report.stem)
    base_report = (
        report.with_name(f"{numbered_name.group(1)}{report.suffix}")
        if numbered_name
        else report
    )
    part_pattern = re.compile(
        rf"^{re.escape(base_report.stem)}\.part-(\d{{3,}})"
        rf"{re.escape(base_report.suffix)}$"
    )
    numbered_parts = []
    if base_report.parent.exists():
        for path in base_report.parent.iterdir():
            match = part_pattern.fullmatch(path.name)
            if match and path.is_file():
                numbered_parts.append((int(match.group(1)), path))
    candidates = [base_report, *(path for _, path in sorted(numbered_parts))]
    existing = [path for path in candidates if path.is_file()]
    if not existing and report.is_file():
        return [report]
    return existing
