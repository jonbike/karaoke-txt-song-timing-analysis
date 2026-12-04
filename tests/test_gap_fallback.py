import io
import unittest
from pathlib import Path
from unittest.mock import patch

from karaoke_txt_song_timing_analysis import karaoke_txt_song_timing_analysis as analysis


class GapFallbackTests(unittest.TestCase):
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
            report_level="all",
        )

    @staticmethod
    def make_section(
        label: str,
        offset_ms: float,
        chart_start: float,
        *,
        word_count: int = 12,
    ) -> analysis.BpmSampleDiagnostic:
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
        return analysis.BpmSampleDiagnostic(
            label=label,
            audio_start=chart_start + offset_ms / 1000.0,
            audio_end=chart_start + 45.0 + offset_ms / 1000.0,
            chart_words=[match.chart for match in matches],
            transcription="",
            aligned_words=[match.audio for match in matches],
            matches=matches,
        )

    def validate(self, diagnostics, *, old_gap_ms=10000, max_correction_ms=15000):
        return analysis.validate_gap_with_full_song_samples(
            diagnostics,
            old_gap_ms=old_gap_ms,
            threshold=0.55,
            max_correction_ms=max_correction_ms,
        )

    def test_confirms_a_stable_full_song_gap(self) -> None:
        diagnostics = [
            self.make_section("Opening", 10500, 40),
            self.make_section("GAP 01 (60-105s)", 10500, 80),
            self.make_section("GAP 02 (105-150s)", 10500, 140),
        ]

        suggested, status, samples, evaluations = self.validate(diagnostics)

        self.assertEqual(suggested, 10500)
        self.assertIn("3 agreeing sections", status)
        self.assertIn("High confidence", status)
        self.assertEqual(len(samples), 3)
        self.assertEqual([item.confidence for item in evaluations], [
            "High", "High", "High",
        ])

    def test_rejects_a_full_song_offset_trend_as_possible_bpm_drift(self) -> None:
        diagnostics = [
            self.make_section("GAP 01", 10000, 40),
            self.make_section("GAP 02", 10500, 90),
            self.make_section("GAP 03", 11000, 140),
        ]

        suggested, status, samples, _ = self.validate(diagnostics)

        self.assertIsNone(suggested)
        self.assertEqual(len(samples), 3)
        self.assertIn("timing-offset trend", status)
        self.assertIn("BPM mismatch", status)

    def test_requires_two_reliable_sections_spanning_thirty_seconds(self) -> None:
        one_section = [self.make_section("GAP 01", 10500, 40)]
        two_close_sections = [
            self.make_section("GAP 01", 10500, 40),
            self.make_section("GAP 02", 10500, 60),
        ]

        one_gap, one_status, _, _ = self.validate(one_section)
        short_gap, short_status, _, _ = self.validate(two_close_sections)

        self.assertIsNone(one_gap)
        self.assertIn("only 1 reliable sections", one_status)
        self.assertIsNone(short_gap)
        self.assertIn("span only 20.0s", short_status)

    def test_fallback_does_not_bypass_maximum_gap_correction(self) -> None:
        diagnostics = [
            self.make_section("GAP 01", 30000, 40),
            self.make_section("GAP 02", 30000, 90),
            self.make_section("GAP 03", 30000, 140),
        ]

        suggested, status, _, _ = self.validate(
            diagnostics,
            max_correction_ms=15000,
        )

        self.assertIsNone(suggested)
        self.assertIn("did not pass the normal GAP confidence rules", status)
        self.assertIn("exceeds the allowed limit", status)

    def test_gap_only_low_result_triggers_full_song_sampling_below_three_seconds(self) -> None:
        chart_path = Path("/charts/song.txt")
        audio_path = Path("/audio/song.wav")
        chart_words = [
            analysis.ChartWord(f"word{index}", float(index), index * 0.5, index)
            for index in range(8)
        ]
        diagnostics = [
            self.make_section("GAP 01 (60-105s)", 10500, 60),
            self.make_section("GAP 02 (105-150s)", 10500, 110),
            self.make_section("GAP 03 (150-180s)", 10500, 155),
        ]
        args = self.make_args()
        progress = io.StringIO()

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
                return_value=([], 60.0, "", "en", {}, {"opening": ""}, object()),
            ),
            patch.object(analysis, "prepare_audio_words_for_matching", return_value=[]),
            patch.object(analysis, "local_alignment", return_value=[]),
            patch.object(
                analysis,
                "separate_vocals",
                return_value=Path("/temporary/full-vocals.wav"),
            ) as separate_vocals,
            patch.object(analysis, "probe_audio_duration_seconds", return_value=180.0),
            patch.object(
                analysis,
                "collect_full_song_timing_samples",
                return_value=([], diagnostics, [
                    "GAP fallback analysis covers the full 180.0s track.",
                ]),
            ) as collect_sections,
            patch.object(analysis.sys, "__stdout__", progress),
        ):
            result = analysis._analyze_chart_with_audio(
                chart_path,
                args,
                transcription_audio_path=Path("/temporary/opening-vocals.wav"),
                opening_windows=(60.0, 60.0),
            )

        self.assertTrue(result.gap_fallback_triggered)
        self.assertFalse(result.gap_recheck_triggered)
        self.assertEqual(result.suggested_gap_ms, 10500)
        self.assertEqual(result.confidence, "High")
        separate_vocals.assert_called_once()
        collect_sections.assert_called_once()
        self.assertIn("GAP fallback: normal GAP checks", progress.getvalue())

    def test_unresolved_fallback_is_recorded_in_main_and_review_reports(self) -> None:
        result = analysis.Analysis(
            chart_path=Path("/charts/song.txt"),
            audio_path=Path("/audio/song.wav"),
            old_gap_ms=10000,
            bpm=120.0,
            status="Analysis complete",
            suggested_gap_ms=5360,
            correction_ms=-4640,
            confidence="Low",
            reason="Full-song GAP fallback could not confirm a GAP.",
            gap_fallback_triggered=True,
            gap_fallback_status="Only 1 reliable section; at least 2 are required.",
        )

        main_report = analysis.format_report(
            [result], self.make_args(), include_header=False,
        )
        review_report = analysis.format_review_report_entry(result)

        self.assertIn("GAP fallback (triggered because", main_report)
        self.assertIn("Only 1 reliable section", main_report)
        self.assertEqual(
            review_report,
            "Audio: /audio/song.wav\n"
            "GAP Correction: -4640 ms (withheld)\n"
            "Confidence: Low (full-song fallback could not confirm GAP)\n\n",
        )


if __name__ == "__main__":
    unittest.main()
