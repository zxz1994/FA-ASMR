# -*- coding: utf-8 -*-
"""Unit tests for Step 3 (Option A: single-ear st_mod leak fix + Option C: gated frame voiceprint prior)."""
import unittest
import numpy as np

from fa_asmr.aligners.multispeaker_acoustic import compute_frame_voiceprint_penalties_from_features
from fa_asmr.aligners.multispeaker_schedule import _apply_channel_claims_to_emissions


class TestPerEarAndVoiceprintPrior(unittest.TestCase):
    def test_single_ear_claim_zeroes_vp_penalty_and_preserves_baseline_claims(self):
        T, C = 100, 6
        valid_cls = [1, 2, 3, 4, 5]
        em_L = np.full((T, C), -6.0, dtype=np.float32)
        em_R = np.full((T, C), -6.0, dtype=np.float32)
        em_L[:, 0] = -3.0
        em_R[:, 0] = -3.0
        em_L[20:50, 1] = -0.5
        em_R[20:50, 2] = -0.8

        stereo = em_L.copy()
        stereo[20:50, 1] = -0.55
        stereo[20:50, 2] = -3.50
        base_coop = np.maximum(stereo, np.maximum(em_L, em_R) - np.float32(0.18))
        base_coop[:, 0] = stereo[:, 0]
        vp_pen = np.full(T, 0.40, dtype=np.float32)

        # Single-ear claim (pen_l=1.85, pen_r=0.0): vp_pen must NOT penalize the free Right ear on 20..50
        coop_out, filler = _apply_channel_claims_to_emissions(
            em_L_np=em_L,
            em_R_np=em_R,
            stereo_base_np=stereo,
            base_coop_np=base_coop,
            valid_cls=valid_cls,
            blank_id=0,
            ear_bias=0.0,
            channel_claims=[(0.40, 1.00, 1.85, 0.0)],
            vp_frame_penalty=vp_pen,
            pad_sec=0.0,
        )
        # Free Right ear phoneme stays at baseline both_max (-0.8 - 0.18 = -0.98), untouched by vp_pen
        self.assertAlmostEqual(float(coop_out[30, 2]), -0.98, places=3)
        # Blank untouched because only one ear was claimed
        self.assertAlmostEqual(float(coop_out[30, 0]), -3.0, places=3)
        # Filler lifted on claimed span
        self.assertGreater(float(filler[30]), -1.0)

    def test_unclaimed_and_both_ear_claims_preserve_stereo_and_blank_semantics(self):
        T, C = 80, 6
        valid_cls = [1, 2, 3, 4, 5]
        em_L = np.full((T, C), -2.0, dtype=np.float32)
        em_R = np.full((T, C), -2.2, dtype=np.float32)
        stereo = np.full((T, C), -1.6, dtype=np.float32)
        stereo[:, 0] = -1.0
        base_coop = stereo.copy()

        coop_out, _ = _apply_channel_claims_to_emissions(
            em_L_np=em_L,
            em_R_np=em_R,
            stereo_base_np=stereo,
            base_coop_np=base_coop,
            valid_cls=valid_cls,
            blank_id=0,
            ear_bias=0.0,
            channel_claims=[(0.40, 0.80, 1.65, 1.65)],
            pad_sec=0.0,
        )
        # Unclaimed frame (t=5) keeps exact stereo blend (-1.6)
        self.assertAlmostEqual(float(coop_out[5, 1]), -1.60, places=3)
        # Both-ear claimed frame (t=30) penalizes valid_cls and blank_id
        self.assertAlmostEqual(float(coop_out[30, 1]), -3.25, places=3)
        self.assertAlmostEqual(float(coop_out[30, 0]), -2.65, places=3)

    def test_voiceprint_prior_strict_loo_gate_rejects_unseparable_or_sparse_speakers(self):
        rng = np.random.default_rng(42)
        T, D = 500, 32
        h = rng.normal(0.0, 1.0, (T, D)).astype(np.float32)
        calib = [("A", i * 0.8, i * 0.8 + 0.5) for i in range(6)] + [("B", 5.0 + i * 0.8, 5.0 + i * 0.8 + 0.5) for i in range(6)]
        # Pure random noise -> LOO ~ 50% < 80% -> must turn OFF cleanly
        pens, acc = compute_frame_voiceprint_penalties_from_features(h, calib, min_loo_acc=0.80)
        self.assertEqual(pens, {})
        self.assertLess(acc, 0.80)

        # Too few calibration items (< 5 per speaker) -> must turn OFF even if separable
        h_sep = np.zeros((200, D), dtype=np.float32)
        h_sep[:100, 0] = 5.0
        h_sep[100:, 1] = 5.0
        few_calib = [("A", 0.0, 0.4), ("A", 0.5, 0.9), ("B", 2.0, 2.4), ("B", 2.5, 2.9)]
        pens2, _ = compute_frame_voiceprint_penalties_from_features(h_sep, few_calib, min_calib_per_spk=5)
        self.assertEqual(pens2, {})

    def test_voiceprint_prior_negative_only_deadzone_and_overlap_protection(self):
        T, D = 600, 16
        rng = np.random.default_rng(7)
        h = rng.normal(0.0, 0.05, (T, D)).astype(np.float32)
        vA = np.zeros(D, dtype=np.float32); vA[0] = 1.0
        vB = np.zeros(D, dtype=np.float32); vB[1] = 1.0
        # 0..250: Speaker A solo; 250..350: mixed A+B; 350..600: Speaker B solo
        h[:250] += vA
        h[250:350] += 0.5 * (vA + vB)
        h[350:] += vB
        speech_mask = np.ones(T, dtype=np.uint8)
        speech_mask[550:] = 0  # silence at end

        calib = [("A", i * 0.8, i * 0.8 + 0.5) for i in range(6)] + [
            ("B", 7.2 + i * 0.8, 7.2 + i * 0.8 + 0.5) for i in range(6)
        ]
        pens, acc = compute_frame_voiceprint_penalties_from_features(
            h, calib, speech_frame_mask=speech_mask, min_loo_acc=0.80, max_penalty=0.45
        )
        self.assertGreaterEqual(acc, 0.99)
        self.assertIn("A", pens)
        self.assertIn("B", pens)
        # Negative-only: own frames have 0.0 penalty; other speaker's solo frames have (0, 0.45]
        self.assertAlmostEqual(float(pens["A"][100]), 0.0, places=4)
        self.assertGreater(float(pens["A"][450]), 0.20)
        self.assertLessEqual(float(pens["A"][450]), 0.45 + 1e-5)
        # Mixed overlap region (t=300) falls inside deadzone -> 0.0 penalty
        self.assertAlmostEqual(float(pens["A"][300]), 0.0, places=4)
        self.assertAlmostEqual(float(pens["B"][300]), 0.0, places=4)
        # Silence region (t=580) -> 0.0 penalty
        self.assertAlmostEqual(float(pens["A"][580]), 0.0, places=4)

        # Inside _apply_channel_claims_to_emissions, simultaneous overlap claim (pen=0,0) also zeroes vp penalty
        em = np.full((T, 6), -1.2, dtype=np.float32)
        em[:, 0] = -3.0
        coop_out, _ = _apply_channel_claims_to_emissions(
            em_L_np=em,
            em_R_np=em,
            stereo_base_np=em,
            base_coop_np=em,
            valid_cls=[1, 2, 3, 4, 5],
            blank_id=0,
            ear_bias=0.0,
            channel_claims=[(8.8, 9.2, 0.0, 0.0)],  # frames 440..460 simultaneous overlap
            vp_frame_penalty=pens["A"],
            pad_sec=0.0,
        )
        # Frame 450 is inside simultaneous claim -> vp penalty zeroed -> stays -1.20
        self.assertAlmostEqual(float(coop_out[450, 1]), -1.20, places=3)
        # Frame 400 is outside simultaneous claim (Speaker B solo) -> penalized by pens["A"][400]
        self.assertLess(float(coop_out[400, 1]), -1.40)
        # Blank never modified by vp penalty alone
        self.assertAlmostEqual(float(coop_out[400, 0]), -3.0, places=3)


if __name__ == "__main__":
    unittest.main()
