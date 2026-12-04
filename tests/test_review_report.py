import contextlib
import io
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from karaoke_txt_song_timing_analysis import karaoke_txt_song_timing_analysis as analysis


class ReviewReportTests(unittest.TestCase):
    def test_completion_estimate_uses_recent_completed_songs(self) -> None:
        now = datetime(2026, 10, 23, 8, 0)

        estimate = analysis.estimate_completion_time(
            list(range(1, 12)),
            remaining_songs=2,
            now=now,
        )

        self.assertEqual(estimate, datetime(2026, 10, 23, 8, 0, 13))

    def test_completion_estimate_is_unavailable_before_first_song_finishes(self) -> None:
        self.assertIsNone(analysis.estimate_completion_time([], remaining_songs=3))

    def test_estimated_end_format_includes_day_offset_when_needed(self) -> None:
        now = datetime(2026, 10, 23, 8, 0)

        self.assertEqual(
            analysis.format_estimated_end(datetime(2026, 10, 23, 23, 56), now),
            "23:56",
        )
        self.assertEqual(
            analysis.format_estimated_end(datetime(2026, 10, 24, 0, 5), now),
            "+1 day 00:05",
        )
        self.assertEqual(
            analysis.format_estimated_end(datetime(2026, 10, 25, 3, 0), now),
            "+2 days 03:00",
        )

    def test_entry_includes_eligible_corrections_of_at_least_one_second(self) -> None:
        result = analysis.Analysis(
            chart_path=Path("/charts/song.txt"),
            audio_path=Path("/audio/song.mp3"),
            old_gap_ms=100,
            bpm=120,
            status="Analyzed",
            suggested_gap_ms=1100,
            correction_ms=1000,
            confidence="High",
        )

        self.assertEqual(
            analysis.format_review_report_entry(result),
            "Audio: /audio/song.mp3\n"
            "GAP Correction: +1000 ms\n"
            "Confidence: High\n\n",
        )

    def test_entry_includes_failed_analysis_details(self) -> None:
        result = analysis.Analysis(
            chart_path=Path("/charts/failed_song.txt"),
            audio_path=None,
            old_gap_ms=100,
            bpm=120,
            status="Analysis failed",
            reason="RuntimeError: CUDA kernel failed.\nRun again with --debug.",
        )

        self.assertEqual(
            analysis.format_review_report_entry(result),
            "Chart: /charts/failed_song.txt\n"
            "Audio: Not found\n"
            "Analysis failed\n"
            "Reason: RuntimeError: CUDA kernel failed.\n\n",
        )

    def test_entry_excludes_small_and_ineligible_corrections(self) -> None:
        base = {
            "chart_path": Path("/charts/song.txt"),
            "audio_path": Path("/audio/song.mp3"),
            "old_gap_ms": 100,
            "bpm": 120,
            "status": "Analyzed",
            "suggested_gap_ms": 1300,
            "confidence": "Medium",
        }
        results = [
            analysis.Analysis(**base, correction_ms=999),
            analysis.Analysis(
                **{**base, "confidence": "Low"},
                correction_ms=1000,
            ),
            analysis.Analysis(
                **{**base, "suggested_gap_ms": None},
                correction_ms=1000,
            ),
            analysis.Analysis(
                **{**base, "audio_path": None},
                correction_ms=1000,
            ),
        ]

        self.assertTrue(
            all(not analysis.format_review_report_entry(result) for result in results)
        )

    def test_excludes_confirmed_small_gap_recheck_from_review_file(self) -> None:
        result = analysis.Analysis(
            chart_path=Path("/charts/song.txt"),
            audio_path=Path("/audio/song.mp3"),
            old_gap_ms=10000,
            bpm=120,
            status="Analyzed",
            suggested_gap_ms=10500,
            correction_ms=500,
            confidence="High",
            gap_recheck_triggered=True,
            gap_recheck_status="Using the later median.",
        )

        self.assertEqual(analysis.format_review_report_entry(result), "")

    def test_main_writes_compact_gap_recheck_entry_to_review_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "songs"
            source.mkdir()
            chart_path = source / "song.txt"
            chart_path.write_text("#TITLE:Test\n", encoding="utf-8")
            report_path = root / "gap_report.txt"
            result = analysis.Analysis(
                chart_path=chart_path,
                audio_path=Path("/audio/song.m4a"),
                old_gap_ms=10000,
                bpm=120,
                status="Analysis complete",
                suggested_gap_ms=12537,
                correction_ms=2537,
                confidence="High",
                reason="Later GAP validation passed.",
                gap_recheck_triggered=True,
                gap_opening_estimate_ms=14000,
                gap_opening_correction_ms=4000,
                gap_recheck_status=(
                    "Middle/end samples confirmed a different GAP; "
                    "later median 12537 ms. Using the later median."
                ),
                gap_recheck_samples=[
                    analysis.BpmSample(
                        label="50% (middle)",
                        chart_time_seconds=150,
                        offset_ms=12520,
                        match_count=48,
                        spread_ms=40,
                    ),
                    analysis.BpmSample(
                        label="90% (end)",
                        chart_time_seconds=270,
                        offset_ms=12554,
                        match_count=48,
                        spread_ms=42,
                    ),
                ],
                gap_recheck_evaluations=[
                    analysis.GapRecheckEvaluation(
                        label="50% (middle)",
                        suggested_gap_ms=12520,
                        correction_ms=2520,
                        confidence="High",
                        reason="Middle GAP evidence is strong.",
                    ),
                    analysis.GapRecheckEvaluation(
                        label="90% (end)",
                        suggested_gap_ms=12554,
                        correction_ms=2554,
                        confidence="High",
                        reason="End GAP evidence is strong.",
                    ),
                ],
            )

            output = io.StringIO()
            with (
                patch(
                    "sys.argv",
                    [
                        "karaoke_txt_song_timing_analysis.py",
                        "--source",
                        str(source),
                        "--report",
                        str(report_path),
                    ],
                ),
                patch.object(
                    analysis,
                    "analyze_chart_in_child_process",
                    return_value=result,
                ),
                contextlib.redirect_stdout(output),
            ):
                self.assertEqual(analysis.main(), 0)

            review_path = root / "gap_report_review.txt"
            review = review_path.read_text(encoding="utf-8")
            self.assertEqual(
                review,
                "Songs with recommended GAP corrections of at least 1,000 ms, "
                "unresolved opening timing-drift warnings, or unresolved large "
                "GAP rechecks\n\n"
                "Audio: /audio/song.m4a\n"
                "GAP Correction: +2537 ms\n"
                "Confidence: High (later median used)\n\n",
            )
            main_report = report_path.read_text(encoding="utf-8")
            self.assertIn("Opening GAP estimate: 14000 ms", main_report)
            self.assertIn("50% (middle) GAP evaluation:", main_report)
            self.assertIn("90% (end) GAP evaluation:", main_report)

    def test_main_writes_filtered_review_report_next_to_normal_report(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "songs"
            source.mkdir()
            charts = [source / f"song_{index}.txt" for index in range(4)]
            for chart in charts:
                chart.write_text("#TITLE:Test\n", encoding="utf-8")
            report_path = root / "gap_report_english.txt"
            results = [
                analysis.Analysis(
                    chart_path=charts[0],
                    audio_path=Path("/audio/song_0.mp3"),
                    old_gap_ms=100,
                    bpm=120,
                    status="Analyzed",
                    suggested_gap_ms=1300,
                    correction_ms=1200,
                    confidence="High",
                ),
                analysis.Analysis(
                    chart_path=charts[1],
                    audio_path=Path("/audio/song_1.mp3"),
                    old_gap_ms=100,
                    bpm=120,
                    status="Analyzed",
                    suggested_gap_ms=900,
                    correction_ms=800,
                    confidence="Medium",
                ),
                analysis.Analysis(
                    chart_path=charts[2],
                    audio_path=Path("/audio/song_2.mp3"),
                    old_gap_ms=100,
                    bpm=120,
                    status="Analyzed",
                    suggested_gap_ms=None,
                    correction_ms=2000,
                    confidence="Low",
                    gap_drift_warning=(
                        "Opening match offsets show a sustained -2,750 ms trend."
                    ),
                ),
                analysis.Analysis(
                    chart_path=charts[3],
                    audio_path=None,
                    old_gap_ms=None,
                    bpm=None,
                    status="Analysis failed",
                    reason="RuntimeError: CUDA kernel failed.",
                ),
            ]

            output = io.StringIO()
            with (
                patch(
                    "sys.argv",
                    [
                        "karaoke_txt_song_timing_analysis.py",
                        "--source",
                        str(source),
                        "--report",
                        str(report_path),
                    ],
                ),
                patch.object(
                    analysis,
                    "analyze_chart_in_child_process",
                    side_effect=results,
                ),
                contextlib.redirect_stdout(output),
            ):
                self.assertEqual(analysis.main(), 0)

            console_output = output.getvalue()
            self.assertIn(
                "[1/4 Estimated End calculating] Analyzing:",
                console_output,
            )
            self.assertRegex(
                console_output,
                r"\[2/4 Estimated End \d{2}:\d{2}\] Analyzing:",
            )

            review_path = root / "gap_report_english_review.txt"
            review = review_path.read_text(encoding="utf-8")
            report_text = report_path.read_text(encoding="utf-8")
            self.assertIn("Audio: /audio/song_0.mp3", review)
            self.assertIn("GAP Correction: +1200 ms", review)
            self.assertIn("Confidence: High", review)
            self.assertNotIn("song_1.mp3", review)
            self.assertIn("Audio: /audio/song_2.mp3", review)
            self.assertIn(
                "Confidence: Low (opening timing-drift warning)",
                review,
            )
            self.assertIn(f"Chart: {charts[3]}", review)
            self.assertIn("Analysis failed", review)
            self.assertIn("Reason: RuntimeError: CUDA kernel failed.", review)
            self.assertIn(
                "BPM verification: Disabled (pass --bpm to enable).",
                report_text,
            )
            self.assertTrue(report_path.exists())


if __name__ == "__main__":
    unittest.main()
