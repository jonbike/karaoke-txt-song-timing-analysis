import tempfile
import unittest
from unittest.mock import MagicMock, patch
from pathlib import Path

from karaoke_txt_song_timing_analysis import karaoke_txt_song_timing_analysis as analysis


class BpmEstimationTests(unittest.TestCase):
    def test_beginning_sample_reuse_preserves_bpm_confidence_when_gap_is_low(
        self,
    ) -> None:
        chart_words = [
            analysis.ChartWord(text=f"word{index}", beat=0, seconds=40 + index, index=index)
            for index in range(3)
        ]
        audio_words = [
            analysis.AudioWord(text=f"word{index}", start=10 + index, end=11 + index, index=index)
            for index in range(3)
        ]
        matches = [
            analysis.Match(
                chart=chart_word,
                audio=audio_word,
                similarity=1.0,
                gap_ms=(audio_word.start - chart_word.seconds) * 1000,
            )
            for chart_word, audio_word in zip(chart_words, audio_words)
        ]
        args = analysis.argparse.Namespace(
            audio_opening_seconds=60,
            chart_opening_seconds=60,
            model="small",
            language=None,
            device="cpu",
            compute_type="int8",
            batch_size=4,
            match_threshold=0.55,
            max_correction_ms=15000,
            bpm=True,
            debug=False,
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            chart_path = Path(temporary_directory) / "song.txt"
            chart_path.write_text("#TITLE:Test\n", encoding="utf-8")
            with (
                patch.object(
                    analysis,
                    "parse_chart",
                    return_value=(2000, 120, chart_words),
                ),
                patch.object(analysis, "detect_unknown_note_types", return_value=[]),
                patch.object(analysis, "find_audio_for_chart", return_value=chart_path),
                patch.object(
                    analysis,
                    "evaluate_matches",
                    return_value=(None, None, "Low", "Insufficient GAP evidence."),
                ),
                patch.object(
                    analysis,
                    "transcribe_audio_windows",
                    return_value=(
                        audio_words,
                        180,
                        "opening",
                        "en",
                        {},
                        {"opening": "opening"},
                        object(),
                    ),
                ),
                patch.object(analysis, "prepare_audio_words_for_matching", return_value=[]),
                patch.object(analysis, "local_alignment", return_value=matches),
                patch.object(
                    analysis,
                    "evaluate_bpm_section",
                    return_value=(
                        analysis.BpmSample("Opening", 41, -30000, 3, 0),
                        "Included with High confidence.",
                    ),
                ),
                patch.object(
                    analysis,
                    "collect_full_song_bpm_samples",
                    return_value=([], [], ["Full-song sections collected."]),
                ),
                patch.object(
                    analysis,
                    "estimate_bpm_from_samples",
                    return_value=(121.0, 1.0, "High", "Strong BPM evidence."),
                ),
            ):
                result = analysis._analyze_chart_with_audio(
                    chart_path,
                    args,
                    opening_windows=(60, 60),
                )

        self.assertEqual(len(result.bpm_samples), 1)
        self.assertEqual(result.bpm_samples[0].label, "Opening")
        self.assertEqual(result.bpm_samples[0].match_count, 3)
        self.assertEqual(result.bpm_samples[0].chart_time_seconds, 41)
        self.assertEqual(result.bpm_sample_diagnostics[0].matches, matches)
        self.assertEqual(result.bpm_sample_diagnostics[0].label, "Opening")
        self.assertEqual(result.confidence, "Low")
        self.assertEqual(result.bpm_confidence, "High")
        self.assertEqual(
            result.bpm_write_block_reason,
            "GAP confidence is Low",
        )
        self.assertIn("BPM result is diagnostic only", result.bpm_reason)

    def test_full_song_bpm_windows_cover_track_after_opening(self) -> None:
        windows = analysis.select_full_song_bpm_windows(
            audio_duration=185,
            opening_seconds=60,
        )

        self.assertEqual(
            windows,
            [
                ("BPM 01 (60-105s)", 60, 45),
                ("BPM 02 (105-150s)", 105, 45),
                ("BPM 03 (150-185s)", 150, 35),
            ],
        )

    def test_bpm_section_uses_weighted_gap_offset_and_quality_rules(self) -> None:
        chart_words = [
            analysis.ChartWord(f"word{index}", 0, index * 2.0, index)
            for index in range(2)
        ]
        audio_words = [
            analysis.AudioWord(f"word{index}", 10 + index, 11 + index, index)
            for index in range(2)
        ]
        matches = [
            analysis.Match(
                chart=chart_word,
                audio=audio_word,
                similarity=1.0,
                gap_ms=(audio_word.start - chart_word.seconds) * 1000,
            )
            for chart_word, audio_word in zip(chart_words, audio_words)
        ]

        with patch.object(
            analysis,
            "evaluate_matches",
            return_value=(15000, 0, "High", "Strong contextual evidence."),
        ) as evaluate:
            sample, note = analysis.evaluate_bpm_section(
                "BPM section",
                matches,
                threshold=0.55,
                max_correction_ms=15000,
            )

        self.assertIsNotNone(sample)
        assert sample is not None
        self.assertEqual(sample.offset_ms, 15000)
        self.assertEqual(sample.chart_time_seconds, 1)
        self.assertIn("match-quality confidence High", note)
        self.assertEqual(evaluate.call_args.kwargs["old_gap_ms"], 9500)

    def test_bpm_section_excludes_low_gap_quality(self) -> None:
        chart_word = analysis.ChartWord("hello", 0, 1.0, 0)
        audio_word = analysis.AudioWord("hello", 2.0, 2.5, 0)
        match = analysis.Match(chart_word, audio_word, 1.0, 1000)

        with patch.object(
            analysis,
            "evaluate_matches",
            return_value=(1000, 0, "Low", "Too few phrase groups."),
        ):
            sample, note = analysis.evaluate_bpm_section(
                "Sparse section",
                [match],
                threshold=0.55,
                max_correction_ms=15000,
            )

        self.assertIsNone(sample)
        self.assertIn("Excluded from BPM estimation", note)
        self.assertIn("confidence Low", note)

    def test_transcription_passes_configured_batch_size_to_whisperx(self) -> None:
        whisperx = MagicMock()
        whisperx.load_audio.return_value = [0.0] * (60 * 16000)
        model = whisperx.load_model.return_value
        model.transcribe.return_value = {
            "language": "en",
            "segments": [],
            "text": "hello",
        }

        with patch.dict("sys.modules", {"whisperx": whisperx}):
            opening_result = analysis.transcribe_audio_windows(
                audio_path=Path("/audio/song.wav"),
                model_name="medium",
                language="en",
                device="cuda",
                compute_type="float16",
                batch_size=16,
                opening_seconds=1,
                extra_windows=[],
            )
            analysis.transcribe_audio_windows(
                audio_path=Path("/audio/song.wav"),
                model_name="medium",
                language="en",
                device="cuda",
                compute_type="float16",
                batch_size=16,
                opening_seconds=0,
                extra_windows=[("Middle", 10, 5)],
                model=opening_result[6],
            )

        whisperx.load_model.assert_called_once()
        self.assertEqual(model.transcribe.call_count, 2)
        self.assertTrue(
            all(
                call.kwargs["batch_size"] == 16
                for call in model.transcribe.call_args_list
            )
        )

    def test_three_qualified_samples_can_receive_high_confidence(self) -> None:
        samples = [
            analysis.BpmSample(
                label="Beginning",
                chart_time_seconds=11.60,
                offset_ms=2134,
                match_count=19,
                spread_ms=32,
            ),
            analysis.BpmSample(
                label="Middle",
                chart_time_seconds=89.80,
                offset_ms=2146,
                match_count=41,
                spread_ms=39,
            ),
            analysis.BpmSample(
                label="End",
                chart_time_seconds=151.04,
                offset_ms=2080,
                match_count=36,
                spread_ms=278,
            ),
        ]

        _, _, confidence, _ = analysis.estimate_bpm_from_samples(samples, 168.04)

        self.assertEqual(confidence, "High")

    def test_two_strong_samples_outweigh_conflicting_low_match_sample(self) -> None:
        samples = [
            analysis.BpmSample(
                label="Beginning",
                chart_time_seconds=21.30,
                offset_ms=12674,
                match_count=71,
                spread_ms=44,
            ),
            analysis.BpmSample(
                label="50% (middle)",
                chart_time_seconds=131.45,
                offset_ms=12684,
                match_count=54,
                spread_ms=23,
            ),
            analysis.BpmSample(
                label="90% (end)",
                chart_time_seconds=228.16,
                offset_ms=-7852,
                match_count=4,
                spread_ms=75,
            ),
        ]

        suggested, correction, confidence, reason = (
            analysis.estimate_bpm_from_samples(samples, 120.0)
        )

        self.assertAlmostEqual(suggested, 119.989, places=2)
        self.assertAlmostEqual(correction, -0.011, places=2)
        self.assertEqual(confidence, "High")
        self.assertIn("2 strong samples", reason)
        self.assertIn("Excluded weaker sample(s)", reason)
        self.assertIn("90% (end)", reason)

    def test_two_qualified_samples_can_receive_medium_when_song_ends(self) -> None:
        samples = [
            analysis.BpmSample(
                label="Opening",
                chart_time_seconds=0.0,
                offset_ms=10000,
                match_count=8,
                spread_ms=90,
            ),
            analysis.BpmSample(
                label="BPM 01 (45-90s)",
                chart_time_seconds=34.9,
                offset_ms=10500,
                match_count=9,
                spread_ms=120,
            ),
        ]

        suggested, _correction, confidence, reason = (
            analysis.estimate_bpm_from_samples(samples, 120.0)
        )

        self.assertIsNotNone(suggested)
        self.assertEqual(confidence, "Medium")
        self.assertIn("Only 2 reliable samples were available", reason)
        self.assertIn("cannot independently confirm it", reason)

    def test_two_samples_below_medium_quality_remain_low_confidence(self) -> None:
        samples = [
            analysis.BpmSample("Opening", 0.0, 10000, 3, 800),
            analysis.BpmSample("BPM 01", 35.0, 10500, 3, 850),
        ]

        _suggested, _correction, confidence, reason = (
            analysis.estimate_bpm_from_samples(samples, 120.0)
        )

        self.assertEqual(confidence, "Low")
        self.assertIn("two-sample Medium-confidence criteria", reason)

    def test_conflicting_third_strong_sample_prevents_high_confidence(self) -> None:
        samples = [
            analysis.BpmSample(
                label="Beginning",
                chart_time_seconds=0,
                offset_ms=0,
                match_count=45,
                spread_ms=20,
            ),
            analysis.BpmSample(
                label="Middle",
                chart_time_seconds=70,
                offset_ms=10000,
                match_count=46,
                spread_ms=20,
            ),
            analysis.BpmSample(
                label="End",
                chart_time_seconds=140,
                offset_ms=0,
                match_count=44,
                spread_ms=20,
            ),
        ]

        _, _, confidence, _ = analysis.estimate_bpm_from_samples(samples, 120.0)

        self.assertEqual(confidence, "Low")

    def test_opening_gap_sample_contributes_to_bpm_slope(self) -> None:
        samples = [
            analysis.BpmSample(
                label="Beginning",
                chart_time_seconds=54.441,
                offset_ms=-20801,
                match_count=11,
                spread_ms=1035,
            ),
            analysis.BpmSample(
                label="50% (middle)",
                chart_time_seconds=96.62,
                offset_ms=2128,
                match_count=19,
                spread_ms=40,
            ),
            analysis.BpmSample(
                label="90% (end)",
                chart_time_seconds=184.70,
                offset_ms=2057,
                match_count=10,
                spread_ms=340,
            ),
        ]

        suggested, correction, confidence, reason = (
            analysis.estimate_bpm_from_samples(samples, 340.0)
        )

        self.assertAlmostEqual(suggested, 289.243, places=3)
        self.assertAlmostEqual(correction, -50.757, places=3)
        self.assertEqual(confidence, "Medium")
        self.assertIn("3 reliable samples", reason)

    def test_three_samples_still_need_four_matches_each_for_high_confidence(self) -> None:
        samples = [
            analysis.BpmSample(
                label="Beginning",
                chart_time_seconds=0,
                offset_ms=0,
                match_count=3,
                spread_ms=30,
            ),
            analysis.BpmSample(
                label="Middle",
                chart_time_seconds=70,
                offset_ms=10,
                match_count=4,
                spread_ms=30,
            ),
            analysis.BpmSample(
                label="End",
                chart_time_seconds=140,
                offset_ms=20,
                match_count=4,
                spread_ms=30,
            ),
        ]

        _, _, confidence, _ = analysis.estimate_bpm_from_samples(samples, 168.04)

        self.assertEqual(confidence, "Medium")


if __name__ == "__main__":
    unittest.main()
