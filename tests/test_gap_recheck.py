import io
import unittest
from pathlib import Path
from unittest.mock import patch

from karaoke_txt_song_timing_analysis import karaoke_txt_song_timing_analysis as analysis


class GapRecheckTests(unittest.TestCase):
    @staticmethod
    def make_sample(
        label: str,
        offset_ms: float,
        *,
        chart_time: float,
        match_count: int = 49,
        spread_ms: float = 43.0,
    ) -> analysis.BpmSample:
        return analysis.BpmSample(
            label=label,
            chart_time_seconds=chart_time,
            offset_ms=offset_ms,
            match_count=match_count,
            spread_ms=spread_ms,
        )

    @staticmethod
    def make_args(*, bpm: bool = False) -> analysis.argparse.Namespace:
        return analysis.argparse.Namespace(
            audio_opening_seconds=60.0,
            chart_opening_seconds=60.0,
            model="medium",
            language="en",
            device="cpu",
            compute_type="int8",
            batch_size=4,
            match_threshold=0.55,
            max_correction_ms=15000.0,
            bpm=bpm,
            debug=False,
            write_gap=False,
            write_bpm=False,
            report_level="summary",
        )

    @staticmethod
    def make_timing_section(
        label: str,
        offset_ms: float,
        *,
        chart_start: float,
        word_count: int = 12,
    ) -> tuple[analysis.BpmSample | None, analysis.BpmSampleDiagnostic]:
        matches = []
        for index in range(word_count):
            phrase_index, word_in_phrase = divmod(index, 3)
            chart_time = chart_start + phrase_index * 2.0 + word_in_phrase * 0.2
            chart_word = analysis.ChartWord(
                text=f"word{index}",
                beat=float(index),
                seconds=chart_time,
                index=index,
            )
            audio_start = chart_time + offset_ms / 1000.0
            audio_word = analysis.AudioWord(
                text=f"word{index}",
                start=audio_start,
                end=audio_start + 0.15,
                index=index,
            )
            matches.append(
                analysis.Match(
                    chart=chart_word,
                    audio=audio_word,
                    similarity=1.0,
                    gap_ms=offset_ms,
                )
            )

        return (
            analysis.summarize_bpm_sample(label, matches),
            analysis.BpmSampleDiagnostic(
                label=label,
                audio_start=chart_start + offset_ms / 1000.0,
                audio_end=chart_start + 45.0 + offset_ms / 1000.0,
                chart_words=[match.chart for match in matches],
                transcription="",
                aligned_words=[match.audio for match in matches],
                matches=matches,
            ),
        )

    def validate(self, samples, diagnostics, opening_estimate_ms=10038):
        return analysis.validate_gap_with_later_samples(
            samples,
            diagnostics,
            old_gap_ms=10000,
            threshold=0.55,
            max_correction_ms=15000,
            opening_estimate_ms=opening_estimate_ms,
        )

    def test_accepts_medium_or_high_middle_and_end_gap_evaluations(self) -> None:
        middle, middle_diagnostic = self.make_timing_section(
            "50% (middle)", 10040, chart_start=150,
        )
        end, end_diagnostic = self.make_timing_section(
            "90% (end)", 10036, chart_start=269,
        )

        suggested, status, evaluations = self.validate(
            [middle, end],
            [middle_diagnostic, end_diagnostic],
            opening_estimate_ms=10025,
        )

        self.assertEqual(suggested, 10025)
        self.assertIn("Opening GAP estimate confirmed", status)
        self.assertIn("opening estimate 10025 ms", status)
        self.assertEqual([evaluation.confidence for evaluation in evaluations], ["High", "High"])

    def test_uses_later_median_when_opening_estimate_differs(self) -> None:
        middle, middle_diagnostic = self.make_timing_section(
            "50% (middle)", 10040, chart_start=150,
        )
        end, end_diagnostic = self.make_timing_section(
            "90% (end)", 10036, chart_start=269,
        )

        suggested, status, _ = self.validate(
            [middle, end],
            [middle_diagnostic, end_diagnostic],
            opening_estimate_ms=5360,
        )

        self.assertEqual(suggested, 10038)
        self.assertIn("Middle/end samples confirmed a different GAP", status)
        self.assertIn("later median 10038 ms", status)
        self.assertIn("Using the later median", status)

    def test_rejects_missing_weak_and_drifting_later_samples(self) -> None:
        middle, middle_diagnostic = self.make_timing_section(
            "50% (middle)", 10040, chart_start=150,
        )
        _, weak_end_diagnostic = self.make_timing_section(
            "90% (end)", 10040, chart_start=269, word_count=2,
        )
        drift_end, drift_end_diagnostic = self.make_timing_section(
            "90% (end)", 10400, chart_start=269,
        )

        missing_gap, missing_status, _ = self.validate(
            [middle],
            [middle_diagnostic],
        )
        weak_gap, weak_status, weak_evaluations = self.validate(
            [
                middle,
            ],
            [middle_diagnostic, weak_end_diagnostic],
        )
        drift_gap, drift_status, _ = self.validate(
            [middle, drift_end],
            [middle_diagnostic, drift_end_diagnostic],
        )

        self.assertIsNone(missing_gap)
        self.assertIn("both middle and end samples are required", missing_status)
        self.assertIsNone(weak_gap)
        self.assertIn("Only 2 ordered matches", weak_status)
        self.assertEqual(weak_evaluations[-1].confidence, "Low")
        self.assertIsNone(drift_gap)
        self.assertIn("suggesting timing drift", drift_status)

    def test_large_opening_correction_preserves_opening_gap_after_recheck(self) -> None:
        chart_path = Path("/charts/song.txt")
        audio_path = Path("/audio/song.wav")
        chart_words = [
            analysis.ChartWord("one", 0, 0.0, 0),
            analysis.ChartWord("two", 1, 0.5, 1),
            analysis.ChartWord("three", 2, 1.0, 2),
        ]
        opening_audio = [analysis.AudioWord("one", 10.0, 10.2, 0)]
        middle_sample, middle_diagnostic = self.make_timing_section(
            "50% (middle)", 5300, chart_start=150,
        )
        end_sample, end_diagnostic = self.make_timing_section(
            "90% (end)", 5340, chart_start=269,
        )
        later_samples = [middle_sample, end_sample]
        later_diagnostics = [middle_diagnostic, end_diagnostic]
        args = self.make_args()
        evaluate_real_matches = analysis.evaluate_matches

        def evaluate_opening_or_later(matches, **kwargs):
            if not matches:
                return 5360.0, -4640.0, "High", "Opening matches agree."
            return evaluate_real_matches(matches, **kwargs)

        progress_output = io.StringIO()
        with (
            patch.object(
                analysis,
                "parse_chart",
                return_value=(10000, 120.0, chart_words),
            ),
            patch.object(analysis, "detect_unknown_note_types", return_value=[]),
            patch.object(analysis, "find_audio_for_chart", return_value=audio_path),
            patch.object(
                analysis,
                "transcribe_audio_windows",
                return_value=(
                    opening_audio,
                    60.0,
                    "one two three",
                    "en",
                    {},
                    {"opening": "one two three"},
                    object(),
                ),
            ),
            patch.object(analysis, "prepare_audio_words_for_matching", return_value=[]),
            patch.object(analysis, "local_alignment", return_value=[]),
            patch.object(
                analysis,
                "evaluate_matches",
                side_effect=evaluate_opening_or_later,
            ),
            patch.object(
                analysis,
                "separate_vocals",
                return_value=Path("/temporary/full-vocals.wav"),
            ) as separate_vocals,
            patch.object(analysis, "probe_audio_duration_seconds", return_value=300.0),
            patch.object(
                analysis,
                "collect_later_timing_samples",
                return_value=(later_samples, later_diagnostics, []),
            ) as collect_samples,
            patch.object(analysis.sys, "__stdout__", progress_output),
        ):
            result = analysis._analyze_chart_with_audio(
                chart_path,
                args,
                transcription_audio_path=Path("/temporary/opening-vocals.wav"),
                opening_windows=(60.0, 60.0),
            )

        separate_vocals.assert_called_once()
        collect_samples.assert_called_once()
        self.assertIn(
            "GAP retry: opening correction is -4640 ms",
            progress_output.getvalue(),
        )
        self.assertIn(
            "checking middle and end sections for song.txt",
            progress_output.getvalue(),
        )
        self.assertTrue(result.gap_recheck_triggered)
        self.assertEqual(result.suggested_gap_ms, 5360)
        self.assertEqual(result.correction_ms, -4640)
        self.assertEqual(result.confidence, "High")
        self.assertEqual(len(result.gap_recheck_samples), 2)
        self.assertEqual(len(result.gap_recheck_evaluations), 2)
        self.assertEqual(
            analysis.format_review_report_entry(result),
            "Audio: /audio/song.wav\n"
            "GAP Correction: -4640 ms\n"
            "Confidence: High (retry confirmed opening estimate)\n\n",
        )

    def test_bpm_suggestion_uses_final_gap_confidence(self) -> None:
        chart_path = Path("/charts/song.txt")
        audio_path = Path("/audio/song.wav")
        chart_words = [
            analysis.ChartWord("one", 0, 0.0, 0),
            analysis.ChartWord("two", 1, 0.5, 1),
            analysis.ChartWord("three", 2, 1.0, 2),
        ]
        opening_audio = [analysis.AudioWord("one", 10.0, 10.2, 0)]
        middle_sample, middle_diagnostic = self.make_timing_section(
            "50% (middle)", 5350, chart_start=150,
        )
        end_sample, end_diagnostic = self.make_timing_section(
            "90% (end)", 5370, chart_start=269,
        )
        later_samples = [middle_sample, end_sample]
        later_diagnostics = [middle_diagnostic, end_diagnostic]
        args = self.make_args(bpm=True)
        evaluate_real_matches = analysis.evaluate_matches

        def evaluate_opening_or_later(matches, **kwargs):
            if not matches:
                return 5360.0, -4640.0, "Low", "Opening evidence is weak."
            return evaluate_real_matches(matches, **kwargs)

        with (
            patch.object(
                analysis,
                "parse_chart",
                return_value=(10000, 413.95, chart_words),
            ),
            patch.object(analysis, "detect_unknown_note_types", return_value=[]),
            patch.object(analysis, "find_audio_for_chart", return_value=audio_path),
            patch.object(
                analysis,
                "transcribe_audio_windows",
                return_value=(
                    opening_audio,
                    300.0,
                    "one two three",
                    "en",
                    {},
                    {"opening": "one two three"},
                    object(),
                ),
            ),
            patch.object(analysis, "prepare_audio_words_for_matching", return_value=[]),
            patch.object(analysis, "local_alignment", return_value=[]),
            patch.object(
                analysis,
                "evaluate_matches",
                side_effect=evaluate_opening_or_later,
            ),
            patch.object(
                analysis,
                "collect_later_timing_samples",
                return_value=(later_samples, later_diagnostics, []),
            ),
            patch.object(
                analysis,
                "estimate_bpm_from_samples",
                return_value=(406.7, -7.25, "High", "Stable BPM estimate."),
            ),
        ):
            result = analysis._analyze_chart_with_audio(
                chart_path,
                args,
                transcription_audio_path=Path("/temporary/full-vocals.wav"),
                opening_windows=(60.0, 60.0),
            )

        self.assertEqual(result.confidence, "High")
        self.assertEqual(result.bpm_confidence, "High")
        self.assertEqual(result.bpm_write_block_reason, "")
        report = analysis.format_report(
            [result],
            args,
            include_header=False,
        )
        self.assertIn("Suggested #BPM: 406.700", report)
        self.assertNotIn("BPM suggestion: Diagnostic only", report)

    def test_unresolved_recheck_is_recorded_in_main_and_review_reports(self) -> None:
        result = analysis.Analysis(
            chart_path=Path("/charts/song.txt"),
            audio_path=Path("/audio/song.wav"),
            old_gap_ms=10000,
            bpm=120.0,
            status="Analysis complete",
            suggested_gap_ms=5360,
            correction_ms=-4640,
            confidence="Low",
            reason="Large opening correction was not confirmed.",
            gap_recheck_triggered=True,
            gap_opening_estimate_ms=5360,
            gap_opening_correction_ms=-4640,
            gap_recheck_status=(
                "Could not confirm one later GAP: middle and end offsets "
                "differ by 500 ms, suggesting timing drift."
            ),
            gap_recheck_samples=[
                self.make_sample("50% (middle)", 10000, chart_time=153),
                self.make_sample("90% (end)", 10500, chart_time=272),
            ],
            gap_recheck_evaluations=[
                analysis.GapRecheckEvaluation(
                    label="50% (middle)",
                    suggested_gap_ms=10000,
                    correction_ms=0,
                    confidence="High",
                    reason="Middle section GAP timing is consistent.",
                ),
                analysis.GapRecheckEvaluation(
                    label="90% (end)",
                    suggested_gap_ms=10500,
                    correction_ms=500,
                    confidence="High",
                    reason="End section GAP timing is consistent.",
                ),
            ],
        )

        main_report = analysis.format_report(
            [result],
            self.make_args(),
            include_header=False,
        )
        review_report = analysis.format_review_report_entry(result)

        self.assertIn("Opening GAP estimate: 5360 ms", main_report)
        self.assertIn("suggesting timing drift", main_report)
        self.assertIn("50% (middle)", main_report)
        self.assertIn("90% (end)", main_report)
        self.assertEqual(
            review_report,
            "Audio: /audio/song.wav\n"
            "GAP Correction: -4640 ms (withheld)\n"
            "Confidence: Low (retry indicates timing drift)\n\n",
        )


if __name__ == "__main__":
    unittest.main()
