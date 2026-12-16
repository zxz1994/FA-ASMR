# -*- coding: utf-8 -*-
"""Unit tests for Step 2: unified CTC decoder & acoustic separation barrier (double-n / ono anti-stacking)."""
import unittest
import numpy as np

from fa_asmr.aligners.align_trellis import (
    ConstrainedCTCAligner,
    build_blank_separation_arrays,
    compute_phone_continuing_mask,
)
from fa_asmr.aligners.multispeaker_decoder import MultiSpeakerCTCAligner


class TestUnifiedDecoderAndSeparation(unittest.TestCase):
    def _make_base_emission(self, T: int, C: int = 10):
        # Simulate MMS_FA log_softmax with star at last index
        em = np.full((T, C), -9.5, dtype=np.float32)
        em[:, 0] = -0.695   # blank
        em[:, -1] = -0.693  # star
        return em

    def test_parallel_and_nogil_decoders_match_exactly(self):
        T, C = 80, 10
        em = self._make_base_emission(T, C)
        em[10, 1] = -0.8
        em[15, 2] = -0.9
        em[40, 3] = -0.7
        em[45, 4] = -0.8
        targets = [[1, 2], [3, 4]]
        speech = np.ones(T, dtype=np.uint8)

        a1 = ConstrainedCTCAligner(
            blank=0,
            intra_blank_penalty=0.10,
            min_phonemes_for_penalty=2,
            subclause_blank_penalty=0.0,
            n_pure_continuation_penalty=0.0,
        )
        a2 = MultiSpeakerCTCAligner(
            blank=0,
            intra_blank_penalty=0.10,
            min_phonemes_for_penalty=2,
            subclause_blank_penalty=0.0,
            n_pure_continuation_penalty=0.0,
        )
        s1 = a1(em, targets, speech_frame_mask=speech)
        s2 = a2(em, targets, speech_frame_mask=speech)
        self.assertAlmostEqual(a1._last_viterbi_score, a2._last_viterbi_score, places=4)
        np.testing.assert_array_equal(a1._last_path, a2._last_path)
        self.assertEqual([(x.start, x.end) for row in s1 for x in row], [(x.start, x.end) for row in s2 for x in row])

    def test_double_n_does_not_stick_inside_single_unbroken_vocalization(self):
        """Core user case: two separate 'ん' clauses must NOT both land inside the 1st louder sustained 'ん～～'."""
        T, C = 80, 10
        n_id = 4
        em = self._make_base_emission(T, C)
        speech = np.zeros(T, dtype=np.uint8)

        # 1st louder sustained 'ん～～': frames 10..24 (300ms unbroken!)
        speech[10:25] = 1
        em[10, 0] = -2.5
        em[10, n_id] = -1.0
        # Frames 11..24: sustained tail under blank (stronger than 2nd 'ん'!)
        em[11:25, 0] = -0.72
        em[11:25, n_id] = -2.2

        # Frames 25..49: real pause / silence (speech=0)

        # 2nd softer 'ん～': frames 55..60
        speech[55:61] = 1
        em[55, 0] = -0.85
        em[55, n_id] = -3.0
        em[56:61, 0] = -0.75
        em[56:61, n_id] = -3.8

        targets = [[n_id], [n_id]]
        ono_flags = [1, 1]
        aligner = ConstrainedCTCAligner(
            blank=0,
            intra_blank_penalty=0.0,
            subclause_blank_penalty=0.0,
            n_pure_continuation_penalty=0.0,
        )

        # Baseline WITHOUT separation barrier: both 'ん' stick inside frames 10..24!
        spans_old = aligner(em, targets, speech_frame_mask=speech)
        self.assertLess(spans_old[1][0].start, 25, "Expected naive CTC to stick 2nd 'n' inside 1st sustained 'n'")

        # New WITH acoustic separation barrier: 1st lands at 10, 2nd lands cleanly at 55!
        min_sep, sep_pid = build_blank_separation_arrays(targets, ono_flags, same_phone_sep_frames=5)
        cont_mask = compute_phone_continuing_mask(em, speech_frame_mask=speech, blank=0, ignored_classes=(C - 1,))
        spans_new = aligner(
            em,
            targets,
            speech_frame_mask=speech,
            min_blank_sep_frames=min_sep,
            sep_phoneme_id=sep_pid,
            phone_continuing_mask=cont_mask,
            blank_sep_penalty=2.2,
        )
        self.assertEqual(spans_new[0][0].start, 10)
        self.assertEqual(spans_new[1][0].start, 55)

    def test_move2_zero_gap_ono_compression_blocked(self):
        """Different-phoneme ono pair ('んっ' -> 'ふっ') must not collapse to 0ms via Move 2 when real 2nd burst exists."""
        T, C = 60, 10
        n_id, f_id, u_id = 4, 5, 3
        em = self._make_base_emission(T, C)
        speech = np.ones(T, dtype=np.uint8)

        # Burst 1: 'n' at frame 10, slight bleed of 'f','u' right at frames 11,12
        em[10, n_id] = -1.0
        em[11, f_id] = -2.0
        em[12, u_id] = -2.0
        # Real Burst 2: 'f','u' at frames 30,32 (slightly softer -2.5)
        em[30, f_id] = -2.5
        em[32, u_id] = -2.5

        targets = [[n_id], [f_id, u_id]]
        ono_flags = [1, 1]
        aligner = MultiSpeakerCTCAligner(
            blank=0,
            intra_blank_penalty=0.0,
            subclause_blank_penalty=0.0,
            n_pure_continuation_penalty=0.0,
        )

        # Without separation: Move 2 smashes f right onto frame 11 (0ms gap)
        old = aligner(em, targets, speech_frame_mask=speech)
        self.assertEqual(old[1][0].start, 11)

        # With separation: Move 2 penalized, so 'fu' moves to real burst at frame 30!
        min_sep, sep_pid = build_blank_separation_arrays(targets, ono_flags, ono_pair_sep_frames=4)
        new = aligner(
            em,
            targets,
            speech_frame_mask=speech,
            min_blank_sep_frames=min_sep,
            sep_phoneme_id=sep_pid,
            blank_sep_penalty=2.2,
        )
        self.assertEqual(new[0][0].start, 10)
        self.assertEqual(new[1][0].start, 30)

    def test_normal_fluent_clauses_get_zero_separation_penalty(self):
        targets = [[1, 2, 3, 4, 5], [5, 6, 7, 8, 9]]
        ono_flags = [0, 0]
        min_sep, sep_pid = build_blank_separation_arrays(targets, ono_flags)
        self.assertTrue(np.all(min_sep == 0))
        self.assertTrue(np.all(sep_pid == -1))

    def test_unrecorded_second_n_falls_back_to_skip_arc_instead_of_sticking(self):
        T, C = 60, 10
        n_id = 4
        em = self._make_base_emission(T, C)
        speech = np.zeros(T, dtype=np.uint8)
        speech[10:22] = 1
        em[10, n_id] = -1.0
        em[11:22, n_id] = -2.2
        # No 2nd 'n' anywhere in frames 22..59!

        targets = [[n_id], [n_id]]
        ono_flags = [1, 1]
        aligner = MultiSpeakerCTCAligner(
            blank=0,
            intra_blank_penalty=0.0,
            subclause_blank_penalty=0.0,
            n_pure_continuation_penalty=0.0,
        )
        # States: 0(b0), 1(n1), 2(b1), 3(n2), 4(b2)
        skip_prev = np.full(5, -1, dtype=np.int32)
        skip_pen = np.zeros(5, dtype=np.float32)
        skip_prev[4] = 2      # skip clause 2 (state 2 -> state 4)
        skip_pen[4] = 3.5

        min_sep, sep_pid = build_blank_separation_arrays(targets, ono_flags, same_phone_sep_frames=5)
        cont_mask = compute_phone_continuing_mask(em, speech_frame_mask=speech, blank=0, ignored_classes=(C - 1,))
        aligner(
            em,
            targets,
            speech_frame_mask=speech,
            skip_prev_state=skip_prev,
            skip_penalty=skip_pen,
            min_blank_sep_frames=min_sep,
            sep_phoneme_id=sep_pid,
            phone_continuing_mask=cont_mask,
            blank_sep_penalty=2.2,
        )
        # Token 0 (1st 'n') hit, Token 1 (unrecorded 2nd 'n') cleanly skipped instead of sticking!
        self.assertTrue(bool(aligner._last_hit_mask[0]))
        self.assertFalse(bool(aligner._last_hit_mask[1]))

    def test_skipping_ono_clause_does_not_penalize_immediately_following_clause(self):
        """Regression test (RJ01621731-5): Move 3 skip arc into a separated blank must mark separation satisfied."""
        T, C = 40, 10
        n_id, a_id = 4, 1
        em = self._make_base_emission(T, C)
        speech = np.ones(T, dtype=np.uint8)
        # Clause 0 ('n') is NOT spoken (will be skipped via Move 3).
        # Clause 1 ('a') is spoken right at frame 10!
        em[10, a_id] = -0.8

        targets = [[n_id], [a_id]]
        ono_flags = [1, 1]
        aligner = MultiSpeakerCTCAligner(
            blank=0,
            intra_blank_penalty=0.0,
            subclause_blank_penalty=0.0,
            n_pure_continuation_penalty=0.0,
        )
        # States: 0(b0), 1(n), 2(b1), 3(a), 4(b2)
        skip_prev = np.full(5, -1, dtype=np.int32)
        skip_pen = np.zeros(5, dtype=np.float32)
        skip_prev[2] = 0      # skip clause 0 ('n'): state 0 -> state 2
        skip_pen[2] = 2.0

        min_sep, sep_pid = build_blank_separation_arrays(targets, ono_flags, ono_pair_sep_frames=5)
        spans_no_sep = aligner(em, targets, speech_frame_mask=speech, skip_prev_state=skip_prev, skip_penalty=skip_pen)
        score_no_sep = aligner._last_viterbi_score

        spans_with_sep = aligner(
            em,
            targets,
            speech_frame_mask=speech,
            skip_prev_state=skip_prev,
            skip_penalty=skip_pen,
            min_blank_sep_frames=min_sep,
            sep_phoneme_id=sep_pid,
            blank_sep_penalty=2.2,
        )
        score_with_sep = aligner._last_viterbi_score
        # After skipping clause 0, clause 1 must land at frame 10 with ZERO separation penalty!
        self.assertEqual(spans_with_sep[1][0].start, 10)
        self.assertAlmostEqual(score_with_sep, score_no_sep, places=4)

    def test_mode1_conservative_word_skip_skips_unrecorded_and_keeps_spoken(self):
        """Item 2 regression: ConstrainedCTCAligner (parallel=True) with Mode 1 skip penalty=6.5 skips an unrecorded
        5+ phoneme clause cleanly with zero neighbor drift, while NEVER skipping a genuinely spoken clause."""
        T, C = 120, 10
        em = self._make_base_emission(T, C)
        speech = np.ones(T, dtype=np.uint8)
        # Clause 0 ([1, 2, 3, 4, 5]): spoken at frames 10..20
        for idx, tok in enumerate([1, 2, 3, 4, 5]):
            em[10 + idx * 2, tok] = -0.5
        # Clause 1 ([6, 7, 8, 6, 7, 8]): UNRECORDED (nowhere in audio; em stays -9.5)
        # Clause 2 ([2, 3, 4, 5, 1]): spoken weakly (whispered -3.0) at frames 70..80
        for idx, tok in enumerate([2, 3, 4, 5, 1]):
            em[70 + idx * 2, tok] = -3.0

        targets = [[1, 2, 3, 4, 5], [6, 7, 8, 6, 7, 8], [2, 3, 4, 5, 1]]
        flat_n = sum(len(x) for x in targets)
        states_n = flat_n * 2 + 1
        skip_prev = np.full(states_n, -1, dtype=np.int32)
        skip_pen = np.zeros(states_n, dtype=np.float32)
        cur = 0
        for ln in targets:
            n = len(ln)
            skip_prev[2 * (cur + n)] = 2 * cur
            skip_pen[2 * (cur + n)] = np.float32(n * 6.5)
            cur += n

        aligner = ConstrainedCTCAligner(
            blank=0,
            intra_blank_penalty=0.10,
            subclause_blank_penalty=0.0,
            n_pure_continuation_penalty=0.0,
        )
        spans = aligner(
            em,
            targets,
            speech_frame_mask=speech,
            skip_prev_state=skip_prev,
            skip_penalty=skip_pen,
        )
        hm = aligner._last_hit_mask
        # Clause 0 & Clause 2 MUST be kept at exact frames; Clause 1 MUST be skipped!
        self.assertTrue(bool(np.any(hm[0:5])))
        self.assertFalse(bool(np.any(hm[5:11])))
        self.assertTrue(bool(np.any(hm[11:16])))
        self.assertEqual(spans[0][0].start, 10)
        self.assertEqual(spans[0][-1].start, 18)
        self.assertEqual(spans[2][0].start, 70)
        self.assertEqual(spans[2][-1].start, 78)


if __name__ == "__main__":
    unittest.main()
