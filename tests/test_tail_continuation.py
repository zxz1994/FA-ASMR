# -*- coding: utf-8 -*-
"""Unit tests for Step 1 ear-aware blank-stripped tail continuation."""
import unittest
import numpy as np

from fa_asmr.aligners.align_post import extend_clause_tail_ends, FRAME_SEC


def _make_tok_dict():
    chars = ["-", "a", "i", "u", "e", "o", "n", "k", "s", "t", "m", "r", "*"]
    return {ch: idx for idx, ch in enumerate(chars)}


def _make_silence_emission(T: int, C: int, blank_val: float = -0.695, bg_val: float = -9.5):
    em = np.full((T, C), bg_val, dtype=np.float32)
    em[:, 0] = blank_val
    em[:, -1] = -0.693  # star dim
    return em


class TestTailContinuation(unittest.TestCase):
    def test_extends_held_vowel_under_blank_and_stops_at_silence(self):
        tok_dict = _make_tok_dict()
        T, C = 120, len(tok_dict)
        em_L = _make_silence_emission(T, C)
        em_R = _make_silence_emission(T, C)
        rms_L = np.full(T, -75.0, dtype=np.float32)
        rms_R = np.full(T, -75.0, dtype=np.float32)

        # Clause ends with 1-frame 'a' spike at frame 20 (0.40..0.42s) on Left ear
        a_id = tok_dict["a"]
        em_L[20, 0] = -3.0
        em_L[20, a_id] = -0.8
        rms_L[20] = -25.0

        # Held vowel plateau from frame 21..45 (500ms), buried under blank (-0.72 vs -4.2)
        em_L[21:46, 0] = -0.72
        em_L[21:46, a_id] = -4.2
        rms_L[21:46] = -28.0
        # Frames 46..119 are silence (-75 dB) even if emission were noisy
        em_L[46:60, a_id] = -4.5  # silence RMS must block this

        results = [
            {
                "token": "na",
                "original_start": 0.36,
                "original_end": 0.42,
                "end": "[00:00.42]",
                "line_index": 0,
                "_phone_spans": ((tok_dict["n"], 18, 19), (a_id, 20, 21)),
                "_phone_spans_ref": (0.36, 0.42),
            }
        ]

        stats = extend_clause_tail_ends(
            results=results,
            emission_L=em_L,
            emission_R=em_R,
            rms_l=rms_L,
            rms_r=rms_R,
            tok_dict=tok_dict,
            blank=0,
            ignored_classes=(tok_dict["*"],),
        )
        self.assertEqual(stats["extended_clauses"], 1)
        self.assertAlmostEqual(results[0]["original_end"], 46 * FRAME_SEC, places=4)
        self.assertEqual(results[0]["_phone_spans_ref"][1], results[0]["original_end"])

    def test_refractory_dip_bridges_only_when_plateau_follows(self):
        tok_dict = _make_tok_dict()
        T, C = 100, len(tok_dict)
        e_id = tok_dict["e"]

        # Case A: 2-frame refractory dip then strong 15-frame plateau -> bridges
        em_L = _make_silence_emission(T, C)
        rms_L = np.full(T, -75.0, dtype=np.float32)
        em_L[10, 0] = -3.5
        em_L[10, e_id] = -0.76
        rms_L[10:30] = -20.0
        # Dip on frames 11..12: gap=6.6, still Top-1 non-blank (~60%)
        em_L[11:13, 0] = -0.695
        em_L[11:13, e_id] = -7.30
        em_L[11:13, 1:-1] = np.minimum(em_L[11:13, 1:-1], -10.5)
        em_L[11:13, e_id] = -7.30
        # Strong plateau frames 13..27
        em_L[13:28, 0] = -0.73
        em_L[13:28, e_id] = -3.90

        res_bridge = [{"token": "ne", "original_start": 0.18, "original_end": 0.22, "line_index": 0}]
        stats_a = extend_clause_tail_ends(
            res_bridge, em_L, em_L, rms_L, rms_L, tok_dict, ignored_classes=(tok_dict["*"],)
        )
        self.assertEqual(stats_a["extended_clauses"], 1)
        self.assertAlmostEqual(res_bridge[0]["original_end"], 28 * FRAME_SEC, places=4)

        # Case B: 2-frame dip with NO subsequent strong plateau -> must NOT extend
        em_L2 = _make_silence_emission(T, C)
        rms_L2 = np.full(T, -75.0, dtype=np.float32)
        em_L2[10, 0] = -3.5
        em_L2[10, e_id] = -0.76
        rms_L2[10:20] = -20.0
        em_L2[11:13, 0] = -0.695
        em_L2[11:13, 1:-1] = -10.5
        em_L2[11:13, e_id] = -7.30

        res_nobridge = [{"token": "ne", "original_start": 0.18, "original_end": 0.22, "line_index": 0}]
        stats_b = extend_clause_tail_ends(
            res_nobridge, em_L2, em_L2, rms_L2, rms_L2, tok_dict, ignored_classes=(tok_dict["*"],)
        )
        self.assertEqual(stats_b["extended_clauses"], 0)
        self.assertAlmostEqual(res_nobridge[0]["original_end"], 0.22, places=4)

    def test_stops_before_next_same_speaker_and_allows_opposite_ear_overlap(self):
        tok_dict = _make_tok_dict()
        T, C = 150, len(tok_dict)
        a_id = tok_dict["a"]
        o_id = tok_dict["o"]

        em_L = _make_silence_emission(T, C)
        em_R = _make_silence_emission(T, C)
        rms_L = np.full(T, -75.0, dtype=np.float32)
        rms_R = np.full(T, -75.0, dtype=np.float32)

        # Speaker A speaks 'a' on Left ear at frame 10..11 with real tail through frame 49
        em_L[10, a_id] = -0.8
        em_L[11:50, a_id] = -4.0
        rms_L[10:50] = -25.0

        # Speaker B speaks 'o' on RIGHT ear starting at frame 20 (should NOT block Speaker A on Left ear!)
        em_R[20:30, o_id] = -0.9
        rms_R[20:30] = -22.0

        # Speaker A's NEXT clause starts at frame 40 (0.80s) -> MUST clamp Speaker A's first clause at 0.80 - 0.04 = 0.76s
        em_L[40, o_id] = -0.8

        results = [
            {"token": "a", "original_start": 0.20, "original_end": 0.22, "line_index": 0},
            {"token": "o", "original_start": 0.40, "original_end": 0.60, "line_index": 1},
            {"token": "o", "original_start": 0.80, "original_end": 0.82, "line_index": 2},
        ]
        speakers = [("A",), ("B",), ("A",)]

        stats = extend_clause_tail_ends(
            results,
            em_L,
            em_R,
            rms_L,
            rms_R,
            tok_dict,
            ignored_classes=(tok_dict["*"],),
            clause_speakers=speakers,
        )
        self.assertEqual(stats["extended_clauses"], 1)
        # Extended past B's opposite-ear start (0.40s), clamped strictly before A's next clause (0.80 - 0.04 = 0.76s)
        self.assertAlmostEqual(results[0]["original_end"], 0.76, places=4)

    def test_stops_when_different_phoneme_takes_over_or_non_continuable(self):
        tok_dict = _make_tok_dict()
        T, C = 80, len(tok_dict)
        a_id = tok_dict["a"]
        o_id = tok_dict["o"]
        s_id = tok_dict["s"]

        em_L = _make_silence_emission(T, C)
        rms_L = np.full(T, -75.0, dtype=np.float32)
        rms_L[10:50] = -25.0

        # Clause 0 ends with 'a', holds for frames 11..15, then 'o' takes over at frame 16
        em_L[10, a_id] = -0.8
        em_L[11:16, a_id] = -4.0
        em_L[16:30, o_id] = -3.5
        em_L[16:30, a_id] = -7.0

        # Clause 1 ends with voiceless 's' (not continuable) -> must NOT extend even with plateau
        em_L[40, s_id] = -0.8
        em_L[41:50, s_id] = -3.8

        results = [
            {"token": "a", "original_start": 0.20, "original_end": 0.22, "line_index": 0},
            {"token": "s", "original_start": 0.80, "original_end": 0.82, "line_index": 1},
        ]
        stats = extend_clause_tail_ends(
            results, em_L, em_L, rms_L, rms_L, tok_dict, ignored_classes=(tok_dict["*"],)
        )
        self.assertEqual(stats["extended_clauses"], 1)
        self.assertAlmostEqual(results[0]["original_end"], 16 * FRAME_SEC, places=4)
        self.assertAlmostEqual(results[1]["original_end"], 0.82, places=4)

    def test_shift_invariance_and_trailing_punct_sync(self):
        tok_dict = _make_tok_dict()
        T, C = 80, len(tok_dict)
        a_id = tok_dict["a"]
        em_raw = _make_silence_emission(T, C, blank_val=-0.002, bg_val=-8.8)
        em_raw[10, a_id] = -0.1
        em_raw[11:25, a_id] = -3.5
        em_shifted = em_raw - np.float32(0.693147)
        rms = np.full(T, -75.0, dtype=np.float32)
        rms[10:25] = -25.0

        res1 = [
            {"token": "a", "original_start": 0.20, "original_end": 0.22, "line_index": 0},
            {"token": "*", "original_start": 0.20, "original_end": 0.22, "line_index": 0},
        ]
        res2 = [dict(r) for r in res1]

        extend_clause_tail_ends(res1, em_raw, em_raw, rms, rms, tok_dict, ignored_classes=(tok_dict["*"],))
        extend_clause_tail_ends(res2, em_shifted, em_shifted, rms, rms, tok_dict, ignored_classes=(tok_dict["*"],))

        self.assertAlmostEqual(res1[0]["original_end"], 25 * FRAME_SEC, places=4)
        self.assertAlmostEqual(res1[1]["original_end"], 25 * FRAME_SEC, places=4)
        self.assertAlmostEqual(res1[0]["original_end"], res2[0]["original_end"], places=5)


if __name__ == "__main__":
    unittest.main()
