import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from karaoke_txt_song_timing_analysis import karaoke_txt_song_timing_analysis as analysis


class ReportPartWriterTests(unittest.TestCase):
    def test_rotates_before_a_whole_entry_and_repeats_the_header(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            report_path = Path(temporary_directory) / "report.txt"
            header = "H\n"
            first_entry = "é"
            second_entry = "song two"
            limit = len((header + first_entry).encode("utf-8"))

            with analysis.ReportPartWriter(
                report_path,
                limit,
                header,
            ) as writer:
                writer.write_entry(first_entry)
                writer.write_entry(second_entry)

            second_part = report_path.with_name("report.part-002.txt")
            self.assertEqual(writer.paths, [report_path, second_part])
            self.assertEqual(
                report_path.read_text(encoding="utf-8"),
                header + first_entry,
            )
            self.assertEqual(
                second_part.read_text(encoding="utf-8"),
                header + second_entry,
            )

    def test_oversized_single_entry_stays_whole(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            report_path = Path(temporary_directory) / "report.txt"
            header = "Report header\n"
            long_entry = "A single song entry larger than the configured limit.\n"

            with analysis.ReportPartWriter(report_path, 10, header) as writer:
                writer.write_entry(long_entry)
                writer.write_entry("Next song\n")

            self.assertEqual(
                report_path.read_text(encoding="utf-8"),
                header + long_entry,
            )
            self.assertEqual(
                report_path.with_name("report.part-002.txt").read_text(
                    encoding="utf-8"
                ),
                header + "Next song\n",
            )

    def test_existing_parts_are_found_in_numeric_order(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            report_path = Path(temporary_directory) / "report.txt"
            part_2 = analysis.report_rollover_part_path(report_path, 2)
            part_10 = analysis.report_rollover_part_path(report_path, 10)
            part_2.touch()
            part_10.touch()
            (Path(temporary_directory) / "report.part-old.txt").touch()

            self.assertEqual(
                analysis.existing_report_rollover_parts(report_path),
                [part_2, part_10],
            )

    def test_main_writes_complete_songs_to_report_and_review_parts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "songs"
            source.mkdir()
            charts = []
            for index in range(3):
                chart_path = source / f"Song {index}.txt"
                chart_path.write_text("chart", encoding="utf-8")
                charts.append(chart_path)
            report_path = root / "report.txt"
            stale_report_part = root / "report.part-009.txt"
            stale_review_part = root / "report_review.part-009.txt"
            stale_report_part.write_text("old report part", encoding="utf-8")
            stale_review_part.write_text("old review part", encoding="utf-8")

            def analyze(chart_path: Path, args: object) -> analysis.Analysis:
                return analysis.Analysis(
                    chart_path=chart_path,
                    audio_path=chart_path.with_suffix(".mp3"),
                    old_gap_ms=100,
                    bpm=120,
                    status="Analysis complete",
                    suggested_gap_ms=1200,
                    correction_ms=1100,
                    confidence="High",
                    reason="test result",
                )

            with (
                patch(
                    "sys.argv",
                    [
                        "karaoke_txt_song_timing_analysis.py",
                        "--source",
                        str(source),
                        "--report",
                        str(report_path),
                        "--report-level",
                        "summary",
                        "--report-max-size-mib",
                        "0.00001",
                    ],
                ),
                patch.object(
                    analysis,
                    "analyze_chart_with_cpu_fallback",
                    side_effect=analyze,
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(analysis.main(), 0)

            report_parts = [report_path] + [
                report_path.with_name(f"report.part-{index:03d}.txt")
                for index in (2, 3)
            ]
            review_path = report_path.with_name("report_review.txt")
            review_parts = [review_path] + [
                review_path.with_name(f"report_review.part-{index:03d}.txt")
                for index in (2, 3)
            ]
            self.assertTrue(all(path.is_file() for path in report_parts))
            self.assertTrue(all(path.is_file() for path in review_parts))
            self.assertFalse(stale_report_part.exists())
            self.assertFalse(stale_review_part.exists())
            for index, report_part in enumerate(report_parts):
                text = report_part.read_text(encoding="utf-8")
                self.assertIn(str(charts[index]), text)
                self.assertEqual(text.count("Chart:"), 1)
            for index, review_part in enumerate(review_parts):
                text = review_part.read_text(encoding="utf-8")
                self.assertIn(str(charts[index].with_suffix(".mp3")), text)
                self.assertEqual(text.count("Audio:"), 1)


if __name__ == "__main__":
    unittest.main()
