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

    def test_item3_topk_rescues_multi_clause_jumped_turn_and_avoids_decoy_overlap(self):
        """Item 3: multi-clause jumped short turn block is rescued back into its anchored window,
        and Top-K skips a colliding decoy candidate to pick the clean unaligned landing."""
        import torch
        from fa_asmr.aligners.multispeaker_acoustic import _rescue_out_of_order_short_clauses

        class _FakeTok:
            dictionary = {"-": 0, "a": 1, "i": 2, "u": 3, "e": 4, "o": 5, "h": 6, "p": 7, "t": 8}

            def __call__(self, batch):
                return [[self.dictionary[c] for c in seq if c in self.dictionary] for seq in batch]

        class _FakeVP:
            ready = True

            def margin_for(self, st, en, spk):
                # True speaker A speaks cleanly around 6.0-8.0s; decoy at 2.0-3.5s is speaker B (-0.30);
                # jumped position at 28.0-30.0s is unscripted (-0.15)
                mid = 0.5 * (st + en)
                if spk == "A":
                    if 5.5 <= mid <= 8.5:
                        return 0.35
                    if 1.5 <= mid <= 4.0:
                        return -0.30
                    return -0.15
                return 0.0

        # T = 1800 frames (36.0s at 0.02s/frame)
        T, C = 1800, 9
        em = np.full((T, C), -8.0, dtype=np.float32)
        em[:, 0] = -0.3

        def _paint(seq, f_start, score=-0.4):
            for idx, cid in enumerate(seq):
                em[f_start + idx * 4 : f_start + idx * 4 + 3, cid] = score

        # Clause 0 (B): 1.0-4.0s (frames 50..200) -> also holds a slightly louder decoy of [h,a,i] + [p,o,t,o]
        _paint([6, 1, 2], 100, score=-0.35)
        _paint([7, 5, 8, 5], 125, score=-0.35)
        # True Clause 1+2 (A): 6.0-7.6s (frames 300..380) -> clean non-overlapping spot!
        _paint([6, 1, 2], 300, score=-0.65)
        _paint([7, 5, 8, 5], 330, score=-0.65)
        # Clause 3 (B): 18.0-20.0s (frames 900..1000) -> 19s anchor window (> old 12s limit!)
        # Jumped bad landing at 28.0-30.0s (frames 1400..1500): weak match (-4.5)
        _paint([6, 1, 2], 1400, score=-3.8)
        _paint([7, 5, 8, 5], 1460, score=-5.2)

        em_t = torch.from_numpy(em)
        acoustic_ctx = {
            "tokenizer": _FakeTok(),
            "blank": 0,
            "ignored_classes": (),
            "stereo_emission": em_t.unsqueeze(0),
            "emission_L": em_t.unsqueeze(0),
            "emission_R": em_t.unsqueeze(0),
            "speech_frame_mask": np.ones(T, dtype=np.uint8),
            "head_silence_end": np.zeros(T, dtype=np.int32),
            "mono_rms": np.full(T, -20.0, dtype=np.float32),
            "mono_floor": -60.0,
        }

        def _mk_rows(li, toks, st, en, sc):
            return [{"line_index": li, "token": t, "original_start": st, "original_end": en, "score": sc} for t in toks]

        alignment_tokens = [["a", "i"], ["h", "a", "i"], ["p", "o", "t", "o"], ["e", "o"]]
        line_group = [0, 1, 1, 2]
        ono_flags = [0, 0, 0, 0]
        clause_speakers = [("B",), ("A",), ("A",), ("B",)]
        spk_chains = {"A": [1, 2], "B": [0, 3]}
        per_spk_results = {
            "B": {
                0: _mk_rows(0, ["a", "i"], 1.0, 4.0, -0.8),
                3: _mk_rows(3, ["e", "o"], 18.0, 20.0, -0.8),
            },
            "A": {
                1: _mk_rows(1, ["h", "a", "i"], 28.0, 28.4, -3.8),
                2: _mk_rows(2, ["p", "o", "t", "o"], 29.2, 29.8, -5.2),
            },
        }

        repaired = _rescue_out_of_order_short_clauses(
            spk_chains=spk_chains,
            per_spk_results=per_spk_results,
            alignment_tokens=alignment_tokens,
            line_group=line_group,
            ono_clause_flags=ono_flags,
            acoustic_ctx=acoustic_ctx,
            base_emission_2d=em_t,
            vp_judge=_FakeVP(),
            log=lambda m: None,
            clause_speakers=clause_speakers,
            top_k=3,
        )
        self.assertEqual(repaired, 2)
        st1 = min(r["original_start"] for r in per_spk_results["A"][1])
        en2 = max(r["original_end"] for r in per_spk_results["A"][2])
        # Must pick Candidate 2 (~6.0-7.0s), NOT the colliding decoy at 2.0-3.0s!
        self.assertGreaterEqual(st1, 5.5)
        self.assertLessEqual(en2, 8.0)

        # Real out-of-order protection: if A's jumped position already has very high score (-0.5) & non-opposing VP,
        # it must NOT be moved!
        _paint([6, 1, 2], 1400, score=-0.4)
        _paint([7, 5, 8, 5], 1430, score=-0.4)
        per_spk_results["A"] = {
            1: _mk_rows(1, ["h", "a", "i"], 28.0, 28.24, -0.4),
            2: _mk_rows(2, ["p", "o", "t", "o"], 28.6, 28.92, -0.4),
        }

        class _NeutralVP:
            ready = False

        repaired2 = _rescue_out_of_order_short_clauses(
            spk_chains=spk_chains,
            per_spk_results=per_spk_results,
            alignment_tokens=alignment_tokens,
            line_group=line_group,
            ono_clause_flags=ono_flags,
            acoustic_ctx=acoustic_ctx,
            base_emission_2d=torch.from_numpy(em),
            vp_judge=_NeutralVP(),
            log=lambda m: None,
            clause_speakers=clause_speakers,
            top_k=3,
        )
        self.assertEqual(repaired2, 0)


if __name__ == "__main__":
    unittest.main()
