import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import extract_low_gap_confidence_directories


class ExtractLowGapConfidenceDirectoriesTests(unittest.TestCase):
    def test_reads_low_confidence_entries_from_rollover_parts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            low_chart = root / "Artist - Low" / "song.txt"
            report = root / "report.txt"
            report.write_text(
                f"Processed: 2026-12-01 10:00:00\nChart: {root / 'high.txt'}\n"
                "Confidence: High\n",
                encoding="utf-8",
            )
            report.with_name("report.part-002.txt").write_text(
                f"Processed: 2026-12-01 10:01:00\nChart: {low_chart}\n"
                "Confidence: Low\n",
                encoding="utf-8",
            )

            directories = extract_low_gap_confidence_directories.low_confidence_directories(
                report
            )

        self.assertEqual(directories, [(root / "Artist - Low").resolve()])

    def test_selects_low_gap_confidence_from_main_report(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            low_chart = root / "Artist - Low" / "song.txt"
            high_chart = root / "Artist - High" / "song.txt"
            report = root / "report.txt"
            report.write_text(
                "\n".join([
                    "Processed: 2026-12-01 10:00:00",
                    f"Chart: {low_chart}",
                    "Audio: /audio/low.m4a",
                    "Suggested #GAP: WITHHELD because the evidence is insufficient.",
                    "Confidence: Low",
                    "BPM confidence: Low",
                    "50% (middle) GAP evaluation: 5000 ms; confidence Low",
                    "Processed: 2026-12-01 10:01:00",
                    f"Chart: {high_chart}",
                    "Audio: /audio/high.m4a",
                    "Suggested #GAP: 5000",
                    "Confidence: High",
                ]),
                encoding="utf-8",
            )

            directories = extract_low_gap_confidence_directories.low_confidence_directories(
                report
            )

        self.assertEqual(directories, [(root / "Artist - Low").resolve()])

    def test_supports_review_report_audio_path_and_deduplicates_directories(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            song_directory = root / "Artist - Song"
            report = root / "review.txt"
            report.write_text(
                "\n".join([
                    f"Audio: {song_directory / 'song.m4a'}",
                    "GAP Correction: Not calculated",
                    "Confidence: Low (opening timing-drift warning)",
                    "",
                    f"Audio: {song_directory / 'song.m4a'}",
                    "GAP Correction: -1500 ms",
                    "Confidence: Low (retry indicates timing drift)",
                ]),
                encoding="utf-8",
            )

            directories = extract_low_gap_confidence_directories.low_confidence_directories(
                report
            )

        self.assertEqual(directories, [song_directory.resolve()])

    def test_cli_writes_directory_list_and_protects_existing_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            report = root / "report.txt"
            song_directory = root / "Artist - Song"
            output = root / "low-gap-confidence.txt"
            report.write_text(
                f"Chart: {song_directory / 'song.txt'}\nConfidence: Low\n",
                encoding="utf-8",
            )
            with (
                patch(
                    "sys.argv",
                    [
                        "extract_low_gap_confidence_directories.py",
                        "--report",
                        str(report),
                        "--output",
                        str(output),
                    ],
                ),
            ):
                result = extract_low_gap_confidence_directories.main()

            self.assertEqual(result, 0)
            self.assertEqual(
                output.read_text(encoding="utf-8"),
                f"{song_directory.resolve()}\n",
            )

            with (
                patch(
                    "sys.argv",
                    [
                        "extract_low_gap_confidence_directories.py",
                        "--report",
                        str(report),
                        "--output",
                        str(output),
                    ],
                ),
                self.assertRaises(SystemExit) as raised,
            ):
                extract_low_gap_confidence_directories.main()
            self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
