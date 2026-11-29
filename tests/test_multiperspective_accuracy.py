# -*- coding: utf-8 -*-
"""双视角体检时钟映射（_peer_shift）与区间并集覆盖率回归测试。"""
import unittest

import numpy as np

from fa_asmr.pipeline.audit import build_multiperspective_audit


class TestPerspectiveGapAudit(unittest.TestCase):
    @staticmethod
    def gaps(a_time, b_time, segments, *, active_side="A", peer_times=(), length=2.0):
        gap_start = a_time if active_side == "A" else b_time
        activity = np.zeros(7500, dtype=bool)
        activity[round(gap_start / 0.02):round((gap_start + length) / 0.02):3] = True
        peer = []
        for start, end in peer_times:
            for i in range(5):
                step = (end - start) / 5
                peer.append(dict(original_start=start + i * step,
                                 original_end=start + (i + 1) * step, score=-1.0))
        skipped = [dict(skipped=True, score=-10.0)] * len(peer)
        n = len(peer_times)
        diag = dict(ctc_nb_active=activity, frame_sec=0.02, duration_sec=150)
        rep = build_multiperspective_audit(
            [["ka"] * 5 for _ in range(n)], skipped if active_side == "A" else peer,
            peer if active_side == "A" else skipped, [0] * n, ["spoken"] * n,
            list(range(n)), list(range(n)), diagnostics_a=diag if active_side == "A" else {},
            diagnostics_b=diag if active_side == "B" else {}, sim_segs=segments, delta_sec=0.0,
        )
        return len(rep["unaligned_speech_gaps"])

    def test_offsets_and_wrong_scene_in_both_directions(self):
        for a, b in ((60, 50), (50, 60), (50, 50)):
            segs = [dict(A_st=a - 5, A_en=a + 10, B_st=b - 5, B_en=b + 10, dt_AB=a - b)]
            for side, peer in (("A", b), ("B", a)):
                with self.subTest(a=a, b=b, side=side):
                    self.assertEqual(self.gaps(a, b, segs, active_side=side,
                                               peer_times=[(peer, peer + 2)]), 0)
                    self.assertEqual(self.gaps(a, b, segs, active_side=side,
                                               peer_times=[(peer + 20, peer + 22)]), 1)

    def test_coincident_speech_without_local_sync_is_retained(self):
        for segments in ([], [dict(A_st=10, A_en=25, B_st=10, B_en=25, dt_AB=0)],
                         [dict(A_st=50, A_en=75, dt_AB=0)]):
            self.assertEqual(self.gaps(60, 60, segments, peer_times=[(60, 62)]), 1)

    def test_ambiguous_or_cross_boundary_mapping_keeps_the_gap(self):
        first = dict(A_st=50, A_en=61, B_st=30, B_en=41, dt_AB=20)
        second = dict(A_st=61, A_en=70, B_st=61, B_en=70, dt_AB=0)
        self.assertEqual(self.gaps(60, 60, [first, second], peer_times=[(60, 62)]), 1)
        first.update(A_en=66, B_en=46)
        second.update(A_st=59, B_st=59)
        self.assertEqual(self.gaps(60, 60, [first, second], peer_times=[(40, 42)]), 1)
        self.assertEqual(self.gaps(63, 63, [second], peer_times=[(63, 65)]), 0)
        # 目标侧多对一映射歧义（A[50,70] 与 A[80,100] 都映射到 B[30,50]）不得吞掉告警
        m1 = dict(A_st=50, A_en=70, B_st=30, B_en=50, dt_AB=20)
        m2 = dict(A_st=80, A_en=100, B_st=30, B_en=50, dt_AB=50)
        self.assertEqual(self.gaps(60, 40, [m1, m2], active_side="A", peer_times=[(40, 42)]), 1)
        # 竞争段仅缺一个目标侧边界（B_en 缺失）仍指向同一目标窗口时，同样不得绕过多对一歧义检查
        m2_partial = dict(A_st=80, A_en=100, B_st=39, dt_AB=41)
        self.assertEqual(self.gaps(60, 40, [m1, m2_partial], active_side="A", peer_times=[(40, 42)]), 1)
        # 无关的历史段缺字段不应破坏有效段映射；相交段含非法或溢出 dt_AB 应安全降级为 None（不抛异常、保留告警）
        unrelated_bad = dict(A_st=0, A_en=10, B_st=0, dt_AB=0)
        self.assertEqual(self.gaps(60, 40, [unrelated_bad, m1], active_side="A", peer_times=[(40, 42)]), 0)
        bad_dt = dict(A_st=50, A_en=70, B_st=30, B_en=50, dt_AB="bad")
        self.assertEqual(self.gaps(60, 40, [bad_dt], active_side="A", peer_times=[(40, 42)]), 1)
        overflow_dt = dict(A_st=50, A_en=70, B_st=30, B_en=50, dt_AB=10**400)
        self.assertEqual(self.gaps(60, 40, [overflow_dt], active_side="A", peer_times=[(40, 42)]), 1)

    def test_concurrent_speakers_cover_the_same_seconds(self):
        segs = [dict(A_st=50, A_en=80, B_st=50, B_en=80, dt_AB=0)]
        self.assertEqual(self.gaps(60, 60, segs, length=10, peer_times=[(62, 63)] * 2), 1)
        self.assertEqual(self.gaps(60, 60, segs, length=10, peer_times=[(62, 63), (65, 67)]), 0)

    def test_two_uncovered_views_deduplicate_only_with_matching_clocks(self):
        def diagnostics(start):
            active = np.zeros(2000, dtype=bool)
            active[start:start + 90:3] = True
            return dict(ctc_nb_active=active, frame_sec=0.02, duration_sec=40)

        segment = dict(A_st=15, A_en=25, B_st=5, B_en=15, dt_AB=10)
        for segments, expected in (([segment], ["A"]), ([], ["B", "A"])):
            report = build_multiperspective_audit(
                [], [], [], [], [], [], [], diagnostics_a=diagnostics(1000),
                diagnostics_b=diagnostics(500), sim_segs=segments,
            )
            self.assertEqual([g["perspective"] for g in report["unaligned_speech_gaps"]], expected)


class TestAlignmentMonotonicityAndStep3Ownership(unittest.TestCase):
    def test_tear_block_never_moves_earlier_clause_past_anchor(self):
        import torch
        from fa_asmr.aligners.multispeaker_schedule import _repair_overlapping_clause_blocks

        class _Tok:
            dictionary = {"a": 1, "b": 2, "c": 3, "d": 4}

        # 5000 frames = 100s; 3 semantic clauses for spk A:
        # ci=0 (anchor prev at 5s), ci=1 (torn early at 60s, lg=10), ci=2 (anchor late at 75s, lg=10)
        T, C = 5000, 6
        em = np.full((T, C), -6.0, dtype=np.float32)
        em[:, 0] = -0.1
        # Plant a HUGE decoy peak AFTER anchor ci=2 (at 78s) and a weaker genuine peak BEFORE anchor (at 73s)
        for idx_t, tid in enumerate((1, 2, 3, 4)):
            # Decoy after anchor (78.0s..78.4s)
            f_dec = int(round((78.0 + idx_t * 0.1) / 0.02))
            em[f_dec : f_dec + 5, tid] = -0.05
            # Valid peak before anchor (73.0s..73.4s)
            f_ok = int(round((73.0 + idx_t * 0.1) / 0.02))
            em[f_ok : f_ok + 5, tid] = -0.50

        def _mk(ci, st, en, toks):
            dur = (en - st) / len(toks)
            return [
                {
                    "token": t,
                    "original_start": st + i * dur,
                    "original_end": st + (i + 1) * dur,
                    "score": -1.5,
                    "skipped": False,
                    "line_index": ci,
                }
                for i, t in enumerate(toks)
            ]

        alignment_tokens = [["a", "b", "c", "d"], ["a", "b", "c", "d"], ["a", "b", "c", "d"]]
        line_group = [1, 10, 10]
        ono_flags = [0, 0, 0]
        per_spk = {
            "A": {
                0: _mk(0, 5.0, 6.0, alignment_tokens[0]),
                1: _mk(1, 60.0, 60.4, alignment_tokens[1]),
                2: _mk(2, 75.0, 76.0, alignment_tokens[2]),
            }
        }
        ctx = {"tokenizer": _Tok(), "blank": 0, "ignored_classes": ()}
        _repair_overlapping_clause_blocks(
            spk_chains={"A": [0, 1, 2]},
            per_spk_results=per_spk,
            alignment_tokens=alignment_tokens,
            line_group=line_group,
            ono_clause_flags=ono_flags,
            acoustic_ctx=ctx,
            base_emission_2d=torch.from_numpy(em),
            log=lambda _m: None,
        )
        c1_st = min(r["original_start"] for r in per_spk["A"][1])
        c1_en = max(r["original_end"] for r in per_spk["A"][1])
        c2_st = min(r["original_start"] for r in per_spk["A"][2])
        # ci=1 must relocate to the 73s peak BEFORE anchor ci=2 (75s), never jump to the 78s decoy
        self.assertGreater(c1_st, 70.0)
        self.assertLessEqual(c1_en, c2_st + 0.15)

    def test_coop_cross_view_agreement_separates_away_solo_from_home_close(self):
        from fa_asmr.aligners.multipersp_segments import _coop_cross_view_agreement

        T, V = 1000, 8  # 20s
        rng = np.random.default_rng(42)
        p_src = np.zeros((T, V), dtype=np.float32)
        p_tgt = np.zeros((T, V), dtype=np.float32)
        a_src = np.zeros(T, dtype=bool)
        a_tgt = np.zeros(T, dtype=bool)

        # 2.0s..6.0s: AWAY solo -> both mics observe identical active phoneme stream
        f0, f1 = 100, 300
        v_shared = rng.uniform(0.1, 1.0, size=(f1 - f0, V)).astype(np.float32)
        v_shared /= np.linalg.norm(v_shared, axis=1, keepdims=True)
        p_src[f0:f1] = v_shared
        p_tgt[f0:f1] = v_shared
        a_src[f0:f1] = True
        a_tgt[f0:f1] = True

        # 10.0s..14.0s: HOME close-mic interrupts -> target mic has orthogonal phonemes
        g0, g1 = 500, 700
        p_src[g0:g1, 0] = 1.0
        p_tgt[g0:g1, 1] = 1.0
        a_src[g0:g1] = True
        a_tgt[g0:g1] = True

        c_solo = _coop_cross_view_agreement(p_src, a_src, p_tgt, a_tgt, 3.5, 4.1, 0.0)
        c_home = _coop_cross_view_agreement(p_src, a_src, p_tgt, a_tgt, 11.5, 12.1, 0.0)
        self.assertGreater(c_solo, 0.90)
        self.assertLess(c_home, 0.10)

    def test_refine_home_segments_respects_cross_view_ownership_not_blind_solo(self):
        from unittest.mock import patch
        import torch
        from fa_asmr.aligners.multipersp_segments import refine_home_segments

        class _Tok:
            dictionary = {"a": 1, "b": 2, "c": 3}

        class _BlindSoloChecker:
            # Simulates the exact Track 4 B bug: blindly returns False on away solo (10..20s)
            # and True on home close-mic (22..26s).
            def is_clearly_solo(self, st_s, en_s):
                return st_s >= 21.0

        T, C = 1600, 4  # 32s
        coop = np.full((T, C), -4.0, dtype=np.float32)
        coop[:, 0] = -0.1
        # Away solo speech at 10..12s (strong on 'a','b','c' -> -3.6) and HOME close-mic at 23..25s (-1.5)
        coop[500:600, 1:4] = -3.6
        coop[1150:1250, 1:4] = -1.5

        captured_em = {}

        def _fake_align(sub_indices, custom_emission_2d, **_kw):
            captured_em["em"] = custom_emission_2d.detach().cpu().numpy().copy()
            # Relocate ci=0 (unspoken, -6.5 at 22.0..22.5s) and ci=1 (clear -1.5 at 23.0..24.5s)
            # Mean = -4.0 < -3.50, yet strictly better than old mean (-4.10) and clears away solo.
            return {
                0: [{"token": "a", "original_start": 22.0, "original_end": 22.5, "score": -6.5, "skipped": False, "line_index": 0}],
                1: [{"token": "b", "original_start": 23.0, "original_end": 24.5, "score": -1.5, "skipped": False, "line_index": 1}],
            }

        probe = {
            "H": {
                0: [{"token": "a", "original_start": 10.2, "original_end": 10.8, "score": -4.2, "skipped": False, "line_index": 0}],
                1: [{"token": "b", "original_start": 11.0, "original_end": 11.8, "score": -4.0, "skipped": False, "line_index": 1}],
                2: [{"token": "c", "original_start": 26.0, "original_end": 27.0, "score": -1.2, "skipped": False, "line_index": 2}],
            }
        }
        # 4-tuple away hits: 10..12s has high cross-view agreement (0.72 -> away solo),
        # 23..25s has low cross-view agreement (0.40 -> HOME close-mic, must NOT be penalized!)
        away_hits = [
            (10.0, 12.0, -1.2, 0.72),
            (23.0, 25.0, -1.5, 0.40),
        ]
        ctx = {
            "tokenizer": _Tok(),
            "blank": 0,
            "ignored_classes": (),
            "emission_L": torch.from_numpy(coop).unsqueeze(0),
            "emission_R": torch.from_numpy(coop).unsqueeze(0),
        }
        with patch("fa_asmr.aligners.multipersp_segments._align_subset_clauses", side_effect=_fake_align):
            out = refine_home_segments(
                active_home_spks=["H"],
                spk_home_clauses={"H": [0, 1, 2]},
                spk_all_clauses={"H": [0, 1, 2]},
                probe_target=probe,
                away_raw_hits=away_hits,
                alignment_tokens=[["a"], ["b"], ["c"]],
                line_group=[0, 1, 2],
                ono_clause_flags=[0, 0, 0],
                clause_surfaces=["a", "b", "c"],
                clause_speakers=[("H",), ("H",), ("H",)],
                ctx_target=ctx,
                coop_target=torch.from_numpy(coop),
                solo_checker=_BlindSoloChecker(),
            )

        # 1) Away solo (10..12s, frames 500..600) MUST be penalized despite _BlindSoloChecker returning False
        self.assertLess(float(captured_em["em"][550, 1]), -5.0)
        # 2) Home close-mic (23..25s, frames 1150..1250) MUST NOT be penalized despite _BlindSoloChecker returning True
        self.assertAlmostEqual(float(captured_em["em"][1200, 1]), -1.5, places=4)
        # 3) Relocation MUST be accepted even though unspoken ci=0 pulled mean_new to -4.0 (< -3.50)
        self.assertAlmostEqual(out["H"][1][0]["original_start"], 23.0, places=2)


class TestProjectionStep1ViterbiAndStep4HMM(unittest.TestCase):
    def test_viterbi_refine_sim_segs_resolves_overlapping_dts_at_splice(self):
        from fa_asmr.aligners.multipersp_acoustic import _viterbi_refine_sim_segs

        # Synthetic 120s A and 80s B (50 Hz):
        # B[0..40s] matches A[10..50s] (dt_AB = +10.0s)
        # B[40..80s] matches A[70..110s] (dt_AB = +30.0s)
        rng = np.random.default_rng(7)
        T_A, T_B, D = 6000, 4000, 16
        feat_A = rng.standard_normal((T_A, D)).astype(np.float32)
        feat_B = rng.standard_normal((T_B, D)).astype(np.float32)
        feat_B[0:2000] = feat_A[500:2500]
        feat_B[2000:4000] = feat_A[3500:5500]
        ph_A = np.full((T_A, 4), -1.0, dtype=np.float32)
        ph_B = np.full((T_B, 4), -1.0, dtype=np.float32)

        # Feed overlapping raw FFT clusters covering B[0..50] and B[30..80]
        raw_segs = [
            {"A_st": 10.0, "A_en": 60.0, "B_st": 0.0, "B_en": 50.0, "dt_AB": 10.0, "weight": 200.0, "count": 8},
            {"A_st": 60.0, "A_en": 110.0, "B_st": 30.0, "B_en": 80.0, "dt_AB": 30.0, "weight": 200.0, "count": 8},
        ]
        segs = _viterbi_refine_sim_segs(feat_A, ph_A, feat_B, ph_B, raw_segs)
        self.assertEqual(len(segs), 2)
        segs_by_b = sorted(segs, key=lambda s: s["B_st"])
        self.assertAlmostEqual(segs_by_b[0]["dt_AB"], 10.0, places=1)
        self.assertAlmostEqual(segs_by_b[1]["dt_AB"], 30.0, places=1)
        # Strictly non-overlapping on B timeline and splice snapped near B=40s
        self.assertLessEqual(segs_by_b[0]["B_en"], segs_by_b[1]["B_st"] + 1e-6)
        self.assertAlmostEqual(segs_by_b[0]["B_en"], 40.0, delta=2.0)

    def test_viterbi_refine_sim_segs_marks_unsynced_tail_absent(self):
        from fa_asmr.aligners.multipersp_acoustic import _viterbi_refine_sim_segs

        rng = np.random.default_rng(11)
        T_A, T_B, D = 5000, 5000, 16  # 100s
        feat_A = rng.standard_normal((T_A, D)).astype(np.float32)
        feat_B = rng.standard_normal((T_B, D)).astype(np.float32)
        # Only first 40s synced (dt=0); last 60s completely unrelated
        feat_B[0:2000] = feat_A[0:2000]
        ph_A = np.full((T_A, 4), -1.0, dtype=np.float32)
        ph_B = np.full((T_B, 4), -1.0, dtype=np.float32)
        raw_segs = [{"A_st": 0.0, "A_en": 45.0, "B_st": 0.0, "B_en": 45.0, "dt_AB": 0.0, "weight": 150.0, "count": 6}]
        segs = _viterbi_refine_sim_segs(feat_A, ph_A, feat_B, ph_B, raw_segs)
        self.assertEqual(len(segs), 1)
        self.assertLess(segs[0]["B_en"], 46.0)

    def test_decode_audible_hmm_inherits_through_masking_and_rejects_isolated_ghosts(self):
        from fa_asmr.aligners.multipersp_segments import _decode_audible_hmm

        # 1) Same-room scene: strong unmasked anchors flanking masked (0.0) clauses -> all AUDIBLE
        lls_same_room = [2.0, 0.0, 0.0, 0.0, 1.8, 0.0, 2.2]
        gaps = [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        self.assertEqual(_decode_audible_hmm(lls_same_room, gaps), [True] * 7)

        # 2) Purely masked segment with ZERO positive anchors -> stays MUTED (no hallucination)
        self.assertEqual(_decode_audible_hmm([0.0] * 6, [0.0] + [1.0] * 5), [False] * 6)

        # 3) Muted scene with 1 isolated weak ghost (+1.0) surrounded by silent clauses (-2.5) -> all MUTED
        lls_ghost = [-2.5, -2.5, 1.0, -2.5, -2.5]
        self.assertEqual(_decode_audible_hmm(lls_ghost, [0.0, 1.0, 1.0, 1.0, 1.0]), [False] * 5)

        # 4) Scene transitions AUDIBLE -> MUTED cleanly when away speaker is muted for the second half
        lls_switch = [2.0, 2.0, 0.0, 2.0, -2.5, -2.5, -2.5, -2.5]
        res_sw = _decode_audible_hmm(lls_switch, [0.0] + [1.0] * 7)
        self.assertEqual(res_sw[:4], [True, True, True, True])
        self.assertEqual(res_sw[4:], [False, False, False, False])

        # 5) 45s+ gap resets prior so old AUDIBLE scene cannot leak into an unverified masked scene
        lls_gap = [2.5, 2.5, 0.0, 0.0, 0.0]
        gaps_long = [0.0, 1.0, 60.0, 1.0, 1.0]
        self.assertEqual(_decode_audible_hmm(lls_gap, gaps_long), [True, True, False, False, False])

    def test_candidate_dts_at_time_does_not_extrapolate_650s(self):
        from fa_asmr.aligners.multipersp_segments import _candidate_dts_at_time

        segs = [{"A_st": 100.0, "A_en": 200.0, "B_st": 100.0, "B_en": 200.0, "dt_AB": 0.0}]
        self.assertEqual(_candidate_dts_at_time(150.0, segs, 1.0), [0.0])
        self.assertEqual(_candidate_dts_at_time(202.0, segs, 1.0), [0.0])
        self.assertEqual(_candidate_dts_at_time(250.0, segs, 1.0), [])

    def test_detect_unilateral_unsynced_clauses_identifies_other_side_exclusive_cut(self):
        from fa_asmr.aligners.multipersp_segments import _detect_unilateral_unsynced_clauses

        # SimSegs leave B=[200..300] completely UNSYNCED (B-exclusive cut)
        sim_segs = [
            {"A_st": 0.0, "A_en": 200.0, "B_st": 0.0, "B_en": 200.0, "dt_AB": 0.0},
            {"A_st": 200.0, "A_en": 400.0, "B_st": 300.0, "B_en": 500.0, "dt_AB": -100.0},
        ]
        c_list = list(range(18))
        tokens_all = [["aa", "bb"] for _ in c_list]
        onos_all = [0] * len(c_list)
        onos_all[5] = 1  # interleaved ono inside B-exclusive gap

        def _mk(st, sc):
            return [
                {"token": "aa", "score": sc, "original_start": st, "original_end": st + 0.5, "skipped": False},
                {"token": "bb", "score": sc, "original_start": st + 0.5, "original_end": st + 1.0, "skipped": False},
            ]

        probe_A = {}
        probe_B = {}
        for k in range(5):
            # Synced before cut: A clear, B muffled
            probe_A[k] = _mk(50.0 + k * 5.0, -1.5)
            probe_B[k] = _mk(50.0 + k * 5.0, -4.5)
        for k in range(5, 12):
            # Inside B-exclusive UNSYNCED [200..300]: B clear, A forced bad
            probe_A[k] = _mk(205.0 + (k - 5) * 4.0, -5.2)
            probe_B[k] = _mk(220.0 + (k - 5) * 6.0, -1.8)
        for k in range(12, 18):
            # Synced after cut: B in [300..500]
            probe_A[k] = _mk(250.0 + (k - 12) * 5.0, -5.0)
            probe_B[k] = _mk(320.0 + (k - 12) * 5.0, -4.2)

        excl = _detect_unilateral_unsynced_clauses(
            c_list, probe_A, probe_B, "B", sim_segs, tokens_all, onos_all
        )
        self.assertEqual(excl, list(range(5, 12)))
        # Empty sim_segs must never mark clauses unilateral
        self.assertEqual(
            _detect_unilateral_unsynced_clauses(c_list, probe_A, probe_B, "B", [], tokens_all, onos_all),
            [],
        )

    def test_step2_subthresh_not_hijacked_by_minor_opposite_island(self):
        from fa_asmr.aligners.multipersp_segments import segment_and_assign_home

        # 80 clauses: [0..39] clear A, [40..47] clear B-only island (8 clauses),
        # [48..63] SUBTHRESH (both weak), [64..79] clear A.
        n_c = 80
        c_list = list(range(n_c))
        tokens_all = [["aa", "bb"] for _ in c_list]
        onos_all = [0] * n_c
        clause_tid_seqs = {ci: [1, 2] for ci in c_list}

        def _mk(st, sc):
            return [
                {"token": "aa", "score": sc, "original_start": st, "original_end": st + 0.5, "skipped": False},
                {"token": "bb", "score": sc, "original_start": st + 0.5, "original_end": st + 1.0, "skipped": False},
            ]

        probe_A, probe_B = {}, {}
        for k in range(n_c):
            t = 10.0 + k * 2.0
            if k < 40 or k >= 64:
                probe_A[k] = _mk(t, -1.6)
                probe_B[k] = _mk(t, -5.2)
            elif 40 <= k < 48:
                # Clear B-only unilateral island with large margin (>=1.35)
                probe_A[k] = _mk(t, -5.5)
                probe_B[k] = _mk(t + 50.0, -1.5)
            else:
                # SUBTHRESH zone (both weak, slightly noisy)
                probe_A[k] = _mk(t, -4.6)
                probe_B[k] = _mk(t + 50.0, -4.5)

        T = 15000
        norm_p = np.zeros((T, 4), dtype=np.float32)
        act = np.zeros(T, dtype=bool)
        coop = np.full((T, 4), -5.0, dtype=np.float32)
        sim_segs = [
            {"A_st": 0.0, "A_en": 90.0, "B_st": 0.0, "B_en": 90.0, "dt_AB": 0.0},
            {"A_st": 100.0, "A_en": 200.0, "B_st": 150.0, "B_en": 250.0, "dt_AB": -50.0},
        ]
        sides, _ = segment_and_assign_home(
            "Mio", c_list, probe_A, probe_B, tokens_all, onos_all,
            clause_tid_seqs, norm_p, act, norm_p, act, coop, coop, sim_segs,
        )
        # B-only island stays B, while SUBTHRESH zone [48..63] must NOT be hijacked to B
        self.assertTrue(all(sides[k] == "A" for k in range(48, 64)))
        self.assertTrue(all(sides[k] == "A" for k in range(0, 40)))
        self.assertTrue(all(sides[k] == "A" for k in range(64, 80)))

    def test_v8_decoupled_hmm_preserves_both_clear_sides_even_when_unsynced(self):
        from fa_asmr.aligners.multipersp_segments import segment_and_assign_home

        # Pause-edited scene (like 音轨8 03:13..03:57): both A & B are clear (-1.6 / -1.5),
        # yet dt_AB drifts steadily (-10s..-60s) outside any sim_seg (not sync_ok).
        # Decoupled per-side HMM must keep BOTH sides (SHARED) and never force A-vs-B!
        n_c = 24
        c_list = list(range(n_c))
        tokens_all = [["aa", "bb"] for _ in c_list]
        onos_all = [0] * n_c
        clause_tid_seqs = {ci: [1, 2] for ci in c_list}

        def _mk(st, sc):
            return [
                {"token": "aa", "score": sc, "original_start": st, "original_end": st + 0.5, "skipped": False},
                {"token": "bb", "score": sc, "original_start": st + 0.5, "original_end": st + 1.0, "skipped": False},
            ]

        probe_A = {k: _mk(100.0 + k * 2.0, -1.6) for k in range(n_c)}
        probe_B = {k: _mk(110.0 + k * 4.5, -1.5) for k in range(n_c)}
        T = 15000
        norm_p = np.zeros((T, 4), dtype=np.float32)
        act = np.zeros(T, dtype=bool)
        coop = np.full((T, 4), -5.0, dtype=np.float32)
        sim_segs = [{"A_st": 0.0, "A_en": 80.0, "B_st": 0.0, "B_en": 80.0, "dt_AB": 0.0}]

        sides, _ = segment_and_assign_home(
            "Mio", c_list, probe_A, probe_B, tokens_all, onos_all,
            clause_tid_seqs, norm_p, act, norm_p, act, coop, coop, sim_segs,
        )
        self.assertEqual(sides, ["SHARED"] * n_c)

    def test_v8_decoupled_hmm_yields_to_other_when_self_steals_other_speaker(self):
        from fa_asmr.aligners.multipersp_segments import segment_and_assign_home

        # Side A has a clear-looking alignment (-2.2), EXCEPT it overlaps another speaker's
        # stronger close-mic speech (-1.2) without sync -> stolen_A forces A to BORROW_B.
        n_c = 12
        c_list = list(range(n_c))
        oth_list = list(range(n_c, 2 * n_c))
        tokens_all = [["aa", "bb"] for _ in range(2 * n_c)]
        onos_all = [0] * (2 * n_c)
        clause_tid_seqs = {ci: [1, 2] for ci in range(2 * n_c)}

        def _mk(st, sc):
            return [
                {"token": "aa", "score": sc, "original_start": st, "original_end": st + 0.5, "skipped": False},
                {"token": "bb", "score": sc, "original_start": st + 0.5, "original_end": st + 1.0, "skipped": False},
            ]

        probe_A_mio = {k: _mk(20.0 + k * 2.0, -2.2) for k in c_list}
        probe_A_fut = {n_c + k: _mk(20.0 + k * 2.0, -1.2) for k in range(n_c)}
        probe_B_mio = {k: _mk(80.0 + k * 2.0, -1.5) for k in c_list}
        probe_B_fut = {n_c + k: _mk(10.0 + k * 2.0, -4.5) for k in range(n_c)}

        T = 8000
        norm_p = np.zeros((T, 4), dtype=np.float32)
        act = np.zeros(T, dtype=bool)
        coop = np.full((T, 4), -5.0, dtype=np.float32)
        sim_segs = [{"A_st": 0.0, "A_en": 150.0, "B_st": 0.0, "B_en": 150.0, "dt_AB": 0.0}]

        sides, _ = segment_and_assign_home(
            "Mio", c_list, probe_A_mio, probe_B_mio, tokens_all, onos_all,
            clause_tid_seqs, norm_p, act, norm_p, act, coop, coop, sim_segs,
            all_probe_A={"Mio": probe_A_mio, "Futaba": probe_A_fut},
            all_probe_B={"Mio": probe_B_mio, "Futaba": probe_B_fut},
        )
        self.assertEqual(sides, ["B"] * n_c)

    def test_detect_unilateral_unsynced_extends_contiguous_contradicting_tail(self):
        from fa_asmr.aligners.multipersp_segments import _detect_unilateral_unsynced_clauses

        # B=[200..250] is UNSYNCED (B-exclusive cut); B=[250..270] is covered by another stem's
        # sim_seg (dt=-110s), while k=10..12 continue the same B monologue (gap<=3s), score badly on A
        # (<= -3.85), and contradict dt=-110s. k=13 actually obeys dt=-110s so extension must stop!
        sim_segs = [
            {"A_st": 0.0, "A_en": 200.0, "B_st": 0.0, "B_en": 200.0, "dt_AB": 0.0},
            {"A_st": 140.0, "A_en": 160.0, "B_st": 250.0, "B_en": 270.0, "dt_AB": -110.0},
        ]
        c_list = list(range(14))
        tokens_all = [["aa", "bb"] for _ in c_list]
        onos_all = [0] * len(c_list)

        def _mk(st, sc):
            return [
                {"token": "aa", "score": sc, "original_start": st, "original_end": st + 0.5, "skipped": False},
                {"token": "bb", "score": sc, "original_start": st + 0.5, "original_end": st + 1.0, "skipped": False},
            ]

        probe_A, probe_B = {}, {}
        for k in range(5):
            probe_A[k] = _mk(50.0 + k * 5.0, -1.5)
            probe_B[k] = _mk(50.0 + k * 5.0, -4.5)
        for k in range(5, 10):
            # Inside UNSYNCED B=[230..248]
            probe_A[k] = _mk(190.0 + (k - 5) * 2.0, -5.2)
            probe_B[k] = _mk(230.0 + (k - 5) * 4.0, -1.8)
        for k in range(10, 13):
            # Contiguous tail entering B=[250..260] (gap=3s), bad on A and contradicting dt=-110 (tA-tB ≈ -50)
            probe_A[k] = _mk(202.0 + (k - 10) * 2.0, -4.8)
            probe_B[k] = _mk(250.0 + (k - 10) * 3.0, -1.9)
        # k=13 obeys dt=-110s (A=151, B=261) -> must NOT be excluded!
        probe_A[13] = _mk(151.0, -4.5)
        probe_B[13] = _mk(261.0, -2.0)

        excl = _detect_unilateral_unsynced_clauses(
            c_list, probe_A, probe_B, "B", sim_segs, tokens_all, onos_all
        )
        self.assertEqual(excl, list(range(5, 13)))

    def test_align_away_speaker_by_dt_respects_exclude_clauses(self):
        from fa_asmr.aligners.multipersp_segments import align_away_speaker_by_dt

        class _Tok:
            dictionary = {"a": 1, "b": 2}

        T, C = 1000, 4
        em = np.full((T, C), -0.5, dtype=np.float32)
        em[:, 0] = -4.0
        adv = np.full((T, C), 6.0, dtype=np.float32)
        norm_p = np.full((T, 3), 1.0 / np.sqrt(3.0), dtype=np.float32)
        act = np.ones(T, dtype=bool)
        fg = np.zeros(T, dtype=np.float32)
        fgc = np.zeros((T, C), dtype=np.float32)
        ctx = {"tokenizer": _Tok(), "blank": 0, "ignored_classes": ()}

        probe_B = {
            0: [{"token": "a", "original_start": 4.0, "original_end": 4.5, "score": -1.0, "skipped": False},
                {"token": "b", "original_start": 4.5, "original_end": 5.0, "score": -1.0, "skipped": False}],
            1: [{"token": "a", "original_start": 6.0, "original_end": 6.5, "score": -1.0, "skipped": False},
                {"token": "b", "original_start": 6.5, "original_end": 7.0, "score": -1.0, "skipped": False}],
        }
        sim_segs = [{"A_st": 0.0, "A_en": 20.0, "B_st": 0.0, "B_en": 20.0, "dt_AB": 0.0}]
        out_map, _ = align_away_speaker_by_dt(
            [0, 1], "A", probe_B, sim_segs, ctx, [em], adv,
            norm_p, act, [(norm_p, act)], fg, fgc,
            [["a", "b"], ["a", "b"]], [0, 0], ["ab", "ab"], {0: [1, 2], 1: [1, 2]},
            is_final_pass=True, exclude_clauses={0, 1},
        )
        self.assertEqual(set(out_map.keys()), {0, 1})
        self.assertTrue(all(r["skipped"] for r in out_map[0]))
        self.assertTrue(all(r["skipped"] for r in out_map[1]))


class TestPerSpeakerDtUtteranceHMMAndSharedRepair(unittest.TestCase):
    def test_tail_window_keeps_zmap_in_source_order_without_duplicate_votes(self):
        import torch
        from fa_asmr.aligners.multipersp_dt import compute_exact_local_zmap

        rng = np.random.default_rng(31)
        for last_active, tail_start in ((313, 138), (325, 150)):
            with self.subTest(last_active=last_active):
                active = np.zeros(550, dtype=np.float32)
                active[50:last_active + 1] = 1.0
                source = rng.standard_normal((len(active), 4)).astype(np.float32) * active[:, None]
                target = np.pad(source, ((25, 25), (0, 0)))
                starts, scores, width = compute_exact_local_zmap(
                    source, active, [target], win_sec=4.0, step_sec=1.0, device=torch.device("cpu"),
                )

                regular = [s for s in range(0, len(active) - width + 1, 50)
                           if active[s:s + width].sum() >= 25]
                self.assertEqual(starts, sorted(set(regular + [tail_start])))
                np.testing.assert_array_equal(scores.argmax(axis=1), np.array(starts) + 25)

    def test_final_projection_rechecks_target_exclusions_but_keeps_source_exclusions(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        import torch

        from fa_asmr.aligners import multipersp_pipeline as mp

        tokens = [["a", "b"] for _ in range(10)]
        emission = torch.full((1, 1500, 3), -1.0)
        ctx = {
            "tokenizer": SimpleNamespace(dictionary={"a": 1, "b": 2}),
            "emission_L": emission,
            "emission_R": emission,
            "stereo_emission": emission,
        }

        def aligned(ci, score):
            return [
                {"token": t, "score": score, "line_index": ci,
                 "original_start": 2 * ci + 1 + j * 0.5,
                 "original_end": 2 * ci + 1 + (j + 1) * 0.5}
                for j, t in enumerate(tokens[ci])
            ]

        def align_subset(*, sub_indices, **kwargs):
            score = -2.0 if len(sub_indices) == len(tokens) else -1.0
            return {ci: aligned(ci, score) for ci in sub_indices}

        def project(clauses, *args, exclude_clauses, **kwargs):
            return {
                ci: [{"token": t, "skipped": True} for t in tokens[ci]]
                if ci in exclude_clauses else aligned(ci, -1.0)
                for ci in clauses
            }, []

        sync = {"A_st": 0.0, "A_en": 30.0, "B_st": 0.0, "B_en": 30.0, "dt_AB": 0.0}
        role_sync = {"src_st": 0.0, "src_en": 30.0, "dt": 0.0, "z_coh": 5.0}
        with (
            patch.object(mp, "ensure_numba_warmed_up"),
            patch.object(mp, "_align_subset_clauses", side_effect=align_subset),
            patch.object(mp, "detect_clean_audio_segments", return_value=[sync]),
            patch.object(mp, "_detect_unilateral_unsynced_clauses", side_effect=([0], [1])),
            patch.object(mp, "segment_and_assign_home", return_value=(["B", "A"] + ["SHARED"] * 8, [])),
            patch.object(mp, "solve_per_speaker_dt", return_value=[role_sync]),
            patch.object(mp, "build_target_fft_cache", return_value=([], [], 0)),
            patch.object(mp, "repair_shared_synchrony", return_value={}),
            patch.object(mp, "project_away_speaker_utterance_hmm", side_effect=project) as projection,
        ):
            _, _, meta = mp.run_multiperspective_pipeline(
                tokens, list(range(10)), [0] * 10, ["S"] * 10, ctx, dict(ctx),
            )

        exclusions = {
            (call.args[0][0], call.kwargs["is_final_pass"]): call.kwargs["exclude_clauses"]
            for call in projection.call_args_list
        }
        self.assertEqual(exclusions, {(0, False): {0, 1}, (1, False): {0, 1},
                                      (0, True): {1}, (1, True): {0}})
        self.assertFalse(meta["flat_A"][0].get("skipped", False))
        self.assertFalse(meta["flat_B"][2].get("skipped", False))

    def test_filter_subsumed_target_segments_drops_interior_phantom_keeps_adjacent_splice(self):
        from fa_asmr.aligners.multipersp_dt import filter_subsumed_target_segments

        # 1) Phantom weak segment (tgt=[402..487], z=6.2) 100% strictly contained in strong seg (tgt=[151..506], z=10.7)
        # 2) Adjacent legitimate edit splice (tgt=[494..579], z=7.2 vs tgt=[455..545], z=7.3) only 60% overlap -> KEEP!
        segs_sub = [
            {"src_st": 405.0, "src_en": 760.0, "dt": -253.96, "z_coh": 10.7},
            {"src_st": 740.0, "src_en": 825.0, "dt": -338.22, "z_coh": 6.2},
        ]
        res_sub = filter_subsumed_target_segments(segs_sub)
        self.assertEqual(len(res_sub), 1)
        self.assertAlmostEqual(res_sub[0]["dt"], -253.96, places=2)

        segs_adj = [
            {"src_st": 335.0, "src_en": 425.0, "dt": 120.28, "z_coh": 7.3},
            {"src_st": 605.0, "src_en": 690.0, "dt": -110.58, "z_coh": 7.2},
        ]
        res_adj = filter_subsumed_target_segments(segs_adj)
        self.assertEqual(len(res_adj), 2)

    def test_per_speaker_dt_separates_concurrent_speakers_and_rejects_bleed(self):
        import torch
        from fa_asmr.aligners.multipersp_dt import (
            build_dual_speaker_templates,
            doubly_center_emission,
            solve_per_speaker_dt,
        )

        # Synthetic 140s (7000 frames @ 50Hz), V=12 phoneme classes (0=blank, 1..12=phonemes):
        # - Speaker A ("SpkA") speaks at src=[10..65s], appears on tgt shifted by dt=+20.0s (tgt=[30..85s])
        # - Speaker B ("SpkB") speaks at src=[10..65s] with a DIFFERENT phoneme stream, appears on tgt at dt=+45.0s (tgt=[55..110s])
        # - Bleed test: SpkB's audio leaks at 0.3x into src during SpkA's frames, yet SpkA's H_1hot must ONLY lock onto +20.0s!
        rng = np.random.default_rng(123)
        T, C = 7000, 13
        valid_cls = list(range(1, C))
        tok_dict = {chr(ord("a") + i): i + 1 for i in range(C - 1)}

        coop_src = np.full((T, C), -8.0, dtype=np.float32)
        coop_tgt = np.full((T, C), -8.0, dtype=np.float32)
        coop_src[:, 0] = -0.2
        coop_tgt[:, 0] = -0.2

        # Plant distinct random phoneme sequences for SpkA (at dt=+20s) and SpkB (at dt=+45s)
        probe_src = {"SpkA": {}, "SpkB": {}}
        spk_to_clauses = {"SpkA": [], "SpkB": []}
        ono_flags = []
        ci = 0
        for sec in range(10, 62, 2):
            f0 = int(sec / 0.02)
            # SpkA: 1.2s clause (60 frames), 6 distinct random phonemes
            toks_a = []
            for j in range(6):
                p_id = int(rng.integers(1, C))
                ch = chr(ord("a") + p_id - 1)
                s0, s1 = f0 + j * 10, f0 + (j + 1) * 10
                coop_src[s0:s1, p_id] = -0.4
                coop_tgt[s0 + 1000 : s1 + 1000, p_id] = -0.8  # dt = +20.0s (+1000 frames)
                toks_a.append({
                    "token": ch, "score": -1.0, "skipped": False, "line_index": ci,
                    "original_start": s0 * 0.02, "original_end": s1 * 0.02,
                })
            probe_src["SpkA"][ci] = toks_a
            spk_to_clauses["SpkA"].append(ci)
            ono_flags.append(0)
            ci += 1

            # SpkB: different phoneme sequence at +0.6s offset, shifted by dt=+45.0s (+2250 frames) on tgt!
            toks_b = []
            for j in range(6):
                p_id = int(rng.integers(1, C))
                ch = chr(ord("a") + p_id - 1)
                s0, s1 = f0 + 5 + j * 10, f0 + 5 + (j + 1) * 10
                coop_src[s0:s1, p_id] = np.maximum(coop_src[s0:s1, p_id], -0.6)
                coop_tgt[s0 + 2250 : s1 + 2250, p_id] = np.maximum(coop_tgt[s0 + 2250 : s1 + 2250, p_id], -0.8)
                toks_b.append({
                    "token": ch, "score": -1.0, "skipped": False, "line_index": ci,
                    "original_start": s0 * 0.02, "original_end": s1 * 0.02,
                })
            probe_src["SpkB"][ci] = toks_b
            spk_to_clauses["SpkB"].append(ci)
            ono_flags.append(0)
            ci += 1

        # Add gentle background noise to tgt so null variance is non-degenerate
        coop_tgt[:, 1:] += rng.normal(0.0, 0.3, size=(T, C - 1)).astype(np.float32)
        E_tgt = [doubly_center_emission(coop_tgt, valid_cls, -20.0)]

        Hh_A, H1_A, act_A = build_dual_speaker_templates(
            coop_src, probe_src, spk_to_clauses, "SpkA", tok_dict, ono_flags, valid_cls
        )
        segs_A = solve_per_speaker_dt(Hh_A, H1_A, act_A, E_tgt, device=torch.device("cpu"))
        self.assertGreaterEqual(len(segs_A), 1)
        self.assertAlmostEqual(segs_A[0]["dt"], 20.0, delta=0.20)
        # SpkA must NEVER absorb SpkB's +45.0s lag!
        self.assertFalse(any(abs(s["dt"] - 45.0) <= 1.0 for s in segs_A))

        Hh_B, H1_B, act_B = build_dual_speaker_templates(
            coop_src, probe_src, spk_to_clauses, "SpkB", tok_dict, ono_flags, valid_cls
        )
        segs_B = solve_per_speaker_dt(Hh_B, H1_B, act_B, E_tgt, device=torch.device("cpu"))
        self.assertGreaterEqual(len(segs_B), 1)
        self.assertAlmostEqual(segs_B[0]["dt"], 45.0, delta=0.20)
        self.assertFalse(any(abs(s["dt"] - 20.0) <= 1.0 for s in segs_B))

    def test_utterance_hmm_projection_anchor_gate_target_exclusivity_and_backward_jump(self):
        import torch
        from fa_asmr.aligners.multipersp_dt import (
            build_dual_speaker_templates,
            build_target_fft_cache,
            doubly_center_emission,
        )
        from fa_asmr.aligners.multipersp_segments import project_away_speaker_utterance_hmm

        class _Tok:
            dictionary = {chr(ord("a") + i): i + 1 for i in range(10)}

        rng = np.random.default_rng(77)
        T, C = 5000, 11  # 100s
        valid_cls = list(range(1, C))
        tok_dict = _Tok.dictionary

        coop_src = np.full((T, C), -8.0, dtype=np.float32)
        coop_tgt = np.full((T, C), -8.0, dtype=np.float32)
        coop_src[:, 0] = -0.2
        coop_tgt[:, 0] = -0.2
        coop_tgt[:, 1:] += rng.normal(0.0, 0.35, size=(T, C - 1)).astype(np.float32)

        # Build 3 away utterances on src:
        # - ci=0 at src=[10..12s]: AUDIBLE on seg0 (dt=+20.0 -> tgt=[30..32s])
        # - ci=1 at src=[40..42s]: AUDIBLE on seg1 (dt=-20.0 -> tgt=[20..22s]) -- legitimate backward jump on tgt!
        # - ci=2 at src=[75..77s]: COMPLETELY MUTED on tgt (only noise at dt=0 -> must be rejected by anchor peak gate!)
        probe_src = {"S": {}}
        toks_all, surfs_all, tids_map = [], [], {}
        placements = [(10.0, +20.0, True), (40.0, -20.0, True), (75.0, 0.0, False)]
        for ci, (t0, dt_v, audible) in enumerate(placements):
            f0 = int(t0 / 0.02)
            chs = [chr(ord("a") + int(rng.integers(0, 10))) for _ in range(8)]
            t_items = []
            for j, ch in enumerate(chs):
                pid = tok_dict[ch]
                s0, s1 = f0 + j * 10, f0 + (j + 1) * 10
                coop_src[s0:s1, pid] = -0.3
                if audible:
                    sh = int(round(dt_v / 0.02))
                    coop_tgt[s0 + sh : s1 + sh, pid] = -0.5
                t_items.append({
                    "token": ch, "score": -1.0, "skipped": False, "line_index": ci,
                    "original_start": s0 * 0.02, "original_end": s1 * 0.02,
                })
            probe_src["S"][ci] = t_items
            toks_all.append(chs)
            surfs_all.append("".join(chs))
            tids_map[ci] = [tok_dict[c] for c in chs]

        E_tgt = [doubly_center_emission(coop_tgt, valid_cls, -20.0)]
        Hh, H1, _ = build_dual_speaker_templates(
            coop_src, probe_src, {"S": [0, 1, 2]}, "S", tok_dict, [0, 0, 0], valid_cls
        )
        Ft, Fsq, nfft = build_target_fft_cache(E_tgt, device=torch.device("cpu"))

        segs_spk = [
            {"src_st": 5.0, "src_en": 20.0, "dt": +20.0, "z_coh": 10.0, "dt_curve": []},
            {"src_st": 35.0, "src_en": 50.0, "dt": -20.0, "z_coh": 10.0, "dt_curve": []},
            {"src_st": 70.0, "src_en": 85.0, "dt": 0.0, "z_coh": 6.0, "dt_curve": []},
        ]
        ctx_t = {"tokenizer": _Tok(), "tokenizer_dict": tok_dict, "blank": 0, "ignored_classes": ()}
        adv_t = np.full((T, C), 5.0, dtype=np.float32)
        norm_p = np.zeros((T, C - 1), dtype=np.float32)
        act_m = np.ones(T, dtype=bool)
        fg = np.zeros(T, dtype=np.float32)
        fgc = np.zeros((T, C), dtype=np.float32)

        out_map, _ = project_away_speaker_utterance_hmm(
            c_away=[0, 1, 2], probe_home_spk=probe_src["S"], segs_spk=segs_spk,
            H_hyb=Hh, H_1hot=H1, F_tgts=Ft, F_tgts_sq=Fsq, n_fft=nfft,
            ctx_target=ctx_t, channels_target=[coop_tgt], adv_target=adv_t,
            norm_p_home=norm_p, act_home=act_m, norm_t0=norm_p, act_t0=act_m,
            fg_mask=fg, fg_char_mask=fgc, toks_all=toks_all, onos_all=[0, 0, 0],
            surfaces_all=surfs_all, clause_tid_seqs=tids_map, line_group=[0, 1, 2],
            is_final_pass=True,
        )
        # ci=0 kept at ~30s, ci=1 kept at ~20s (backward jump preserved!), ci=2 muted -> skipped!
        self.assertFalse(out_map[0][0].get("skipped", False))
        self.assertAlmostEqual(out_map[0][0]["original_start"], 30.0, delta=0.5)
        self.assertFalse(out_map[1][0].get("skipped", False))
        self.assertAlmostEqual(out_map[1][0]["original_start"], 20.0, delta=0.5)
        self.assertTrue(all(r.get("skipped", False) for r in out_map[2]))

    def test_shared_synchrony_repair_fixes_drifted_drops_unilateral_cut_and_guards_clear(self):
        from fa_asmr.aligners.multipersp_segments import repair_shared_synchrony

        class _Tok:
            dictionary = {"a": 1, "b": 2, "c": 3, "d": 4}

        T, C = 3000, 5  # 60s
        em_A = np.full((T, C), -7.0, dtype=np.float32)
        em_B = np.full((T, C), -7.0, dtype=np.float32)
        em_A[:, 0] = -0.2
        em_B[:, 0] = -0.2
        # True clock dt_AB = 0.0s (B -> A: dt = 0.0, A -> B: dt = 0.0):
        # - ci=0 (synced anchor at 5..6s on both A & B)
        # - ci=1 (drifted on A: A put at 12..13s garbage -5.5; B clean at 20..21s -1.2 AND A actually has phonemes at 20..21s!)
        # - ci=2 (synced anchor at 25..26s on both A & B)
        # - ci=3 (unilateral cut on A: A collapsed at 32..33s -6.5, B clean at 40..41s -1.5, A has NO phonemes at 40..41s -> DROP_CUT_A!)
        # - ci=4 (synced anchor at 48..49s)
        for t_s in (5.0, 20.0, 25.0, 48.0):
            f0 = int(t_s / 0.02)
            for j, tid in enumerate((1, 2, 3, 4)):
                em_A[f0 + j * 12 : f0 + (j + 1) * 12, tid] = -0.4
                em_B[f0 + j * 12 : f0 + (j + 1) * 12, tid] = -0.4
        # ci=3 exists ONLY on B at 40.0s (absent on A!)
        f40 = int(40.0 / 0.02)
        for j, tid in enumerate((1, 2, 3, 4)):
            em_B[f40 + j * 12 : f40 + (j + 1) * 12, tid] = -0.4

        def _mk(ci, st, sc):
            return [
                {"token": ch, "score": sc, "skipped": False, "line_index": ci,
                 "original_start": st + i * 0.25, "original_end": st + (i + 1) * 0.25}
                for i, ch in enumerate(("a", "b", "c", "d"))
            ]

        ref_A = {"S": {0: _mk(0, 5.0, -1.0), 1: _mk(1, 12.0, -5.5), 2: _mk(2, 25.0, -1.0), 3: _mk(3, 32.0, -6.5), 4: _mk(4, 48.0, -1.0)}}
        ref_B = {"S": {0: _mk(0, 5.0, -1.0), 1: _mk(1, 20.0, -1.2), 2: _mk(2, 25.0, -1.0), 3: _mk(3, 40.0, -1.5), 4: _mk(4, 48.0, -1.0)}}
        per_spk_dt = {
            ("S", "A"): [{"src_st": 0.0, "src_en": 60.0, "dt": 0.0, "z_coh": 10.0, "dt_curve": []}],
            ("S", "B"): [{"src_st": 0.0, "src_en": 60.0, "dt": 0.0, "z_coh": 10.0, "dt_curve": []}],
        }
        ctx = {"tokenizer": _Tok(), "tokenizer_dict": _Tok.dictionary, "blank": 0, "ignored_classes": ()}
        adv = np.full((T, C), 5.0, dtype=np.float32)
        toks = [["a", "b", "c", "d"] for _ in range(5)]
        stats = repair_shared_synchrony(
            spk_to_clauses={"S": [0, 1, 2, 3, 4]},
            spk_sides={"S": ["SHARED"] * 5},
            refined_A=ref_A, refined_B=ref_B,
            per_spk_dt=per_spk_dt, per_spk_fft={},
            ctx_A=ctx, ctx_B=ctx, ch_A=[em_A], ch_B=[em_B], adv_A=adv, adv_B=adv,
            alignment_tokens=toks, line_group=list(range(5)), ono_clause_flags=[0] * 5,
            clause_surfaces=["abcd"] * 5, clause_speakers=[("S",)] * 5,
            clause_tid_seqs={i: [1, 2, 3, 4] for i in range(5)},
        )
        # ci=1 repaired on A to ~20.0s; ci=3 dropped as unilateral cut on A while B stays intact at 40.0s!
        self.assertEqual(stats["fixed_A"], 1)
        self.assertEqual(stats["dropped_A"], 1)
        self.assertAlmostEqual(ref_A["S"][1][0]["original_start"], 20.0, delta=0.5)
        self.assertTrue(all(r.get("skipped", False) for r in ref_A["S"][3]))
        self.assertFalse(ref_B["S"][3][0].get("skipped", False))
        self.assertAlmostEqual(ref_B["S"][3][0]["original_start"], 40.0, delta=0.2)

    def test_shared_repair_uses_local_tokens_inside_a_stretched_projection(self):
        from fa_asmr.aligners.multipersp_segments import repair_shared_synchrony

        tokens = list("abcd")
        dictionary = dict(zip(tokens, range(1, 5)))
        ctx = {"tokenizer_dict": dictionary, "blank": 0}
        emission = np.full((1000, 5), -7.0, dtype=np.float32)
        emission[:, 0] = -0.2
        for offset, token in enumerate(tokens):
            start = 500 + 12 * offset
            emission[start:start + 12, dictionary[token]] = -0.4
        advantage = np.full_like(emission, 5.0)
        segment = {"src_st": 0.0, "src_en": 20.0, "dt": 0.0, "dt_curve": []}

        def timing(start, step, score):
            return {"S": {0: [
                {"token": token, "line_index": 0, "score": score,
                 "original_start": start + i * step, "original_end": start + (i + 1) * step}
                for i, token in enumerate(tokens)
            ]}}

        for target, peer in (("A", "B"), ("B", "A")):
            with self.subTest(target=target):
                # The peer spans 10..17 s. The target contains all four phones at 10..10.96 s.
                tracks = {target: timing(7.0, 0.25, -5.0), peer: timing(10.0, 1.75, -1.0)}
                repair_shared_synchrony(
                    spk_to_clauses={"S": [0]}, spk_sides={"S": ["SHARED"]},
                    refined_A=tracks["A"], refined_B=tracks["B"],
                    per_spk_dt={("S", "A"): [segment], ("S", "B"): [segment]}, per_spk_fft={},
                    ctx_A=ctx, ctx_B=ctx, ch_A=[emission], ch_B=[emission],
                    adv_A=advantage, adv_B=advantage, alignment_tokens=[tokens],
                    line_group=[0], ono_clause_flags=[0], clause_surfaces=["abcd"],
                    clause_speakers=[("S",)], clause_tid_seqs={0: [1, 2, 3, 4]},
                )
                repaired = tracks[target]["S"][0]
                self.assertEqual([item["token"] for item in repaired], tokens)
                for i, item in enumerate(repaired):
                    self.assertAlmostEqual(item["original_start"], 10.0 + i * 0.24, delta=0.24)
                    self.assertAlmostEqual(item["original_end"], 10.0 + (i + 1) * 0.24, delta=0.24)

    def test_refine_home_segments_blocks_cross_run_backward_steal(self):
        """Regression test for 8302_t4_A 08:24 vs 08:51: when a speaker's HOME clauses
        are split across a unilateral cut into Run 0 and Run 1, refining Run 1's leading
        collision block must NEVER expand w_lo backwards past Run 0's end or steal Run 0's frames."""
        import torch
        from fa_asmr.aligners.multipersp_segments import refine_home_segments
        from fa_asmr.aligners.multispeaker_acoustic import _clause_summary

        class _Tok:
            dictionary = {"a": 1, "i": 2, "u": 3, "e": 4, "o": 5}
            def __call__(self, toks):
                if isinstance(toks, str):
                    return [self.dictionary.get(c, 0) for c in toks]
                return [[self.dictionary.get(c, 0) for c in t] for t in toks]

        T, C = 2500, 6  # 50s
        em = np.full((T, C), -7.0, dtype=np.float32)
        em[:, 0] = -0.2
        # Strong voice for Run 0 (ci=0) at 10.0..12.0s (matches 'a i u e' loudly!)
        for j, tid in enumerate((1, 2, 3, 4)):
            f0 = int((10.0 + j * 0.5) / 0.02)
            em[f0 : f0 + 20, tid] = -0.2
        # Weaker muffled voice for Run 1 (ci=2) at 20.0..22.0s and anchor (ci=3) at 35.0..37.0s
        for j, tid in enumerate((1, 2, 3, 4)):
            f0 = int((20.0 + j * 0.5) / 0.02)
            em[f0 : f0 + 20, tid] = -3.8
            f1 = int((35.0 + j * 0.5) / 0.02)
            em[f1 : f1 + 20, tid] = -0.5

        def _mk(ci, st, sc):
            return [
                {"token": ch, "score": sc, "skipped": False, "line_index": ci,
                 "original_start": st + i * 0.5, "original_end": st + (i + 1) * 0.5}
                for i, ch in enumerate(("a", "i", "u", "e"))
            ]

        # Speaker S has clauses [0, 1, 2, 3]; ci=1 is cut (NOT in spk_home_clauses -> splits Run 0=[0], Run 1=[2, 3])
        # Run 1 starts at 20.0s (within 15s of Run 0 at 10..12s!), and collides with away_hits at 19.5..22.5s!
        probe_S = {
            0: _mk(0, 10.0, -0.5),
            1: [{"token": ch, "score": 0.0, "skipped": True, "line_index": 1} for ch in ("a", "i", "u", "e")],
            2: _mk(2, 20.0, -4.5),
            3: _mk(3, 35.0, -0.6),
        }
        em_t = torch.from_numpy(em)
        tok = _Tok()
        ctx = {
            "emission": em_t.unsqueeze(0),
            "emission_L": em_t.unsqueeze(0),
            "emission_R": em_t.unsqueeze(0),
            "tokenizer": tok,
            "tokenizer_dict": tok.dictionary,
            "blank": 0,
            "ignored_classes": (),
            "dur_sec": T * 0.02,
            "total_frames": T,
            "head_silence_end": np.zeros(T, dtype=np.int32),
            "speech_frame_mask": None,
            "mono_rms": np.full(T, -20.0, dtype=np.float32),
            "mono_floor": -60.0,
        }

        class _NoSolo:
            def is_solo(self, st, en):
                return False

        out = refine_home_segments(
            active_home_spks=["S"],
            spk_home_clauses={"S": [0, 2, 3]},
            spk_all_clauses={"S": [0, 1, 2, 3]},
            probe_target={"S": probe_S},
            away_raw_hits=[(19.5, 22.5, -1.5, 0.85)],  # strong away collision right on ci=2!
            alignment_tokens=[["a", "i", "u", "e"]] * 4,
            line_group=[0, 1, 2, 3],
            ono_clause_flags=[0, 0, 0, 0],
            clause_surfaces=["aiue"] * 4,
            clause_speakers=[("S",)] * 4,
            ctx_target=ctx,
            coop_target=em_t,
            solo_checker=_NoSolo(),
        )
        inf0 = _clause_summary(out["S"][0])
        inf2 = _clause_summary(out["S"][2])
        # ci=2 must NOT jump backwards into Run 0 (10..12s)!
        self.assertGreaterEqual(inf2["st"], inf0["en"] - 0.05)

    def test_away_borderline_audit_export_tiers_caps_and_excludes_absent(self):
        """Verify build_multiperspective_audit reports borderline away candidates with
        strict exclusion of definitely-absent/dual-skipped items, tiered high/normal priority,
        per-side high cluster cap, and target-time neighbor context in priority_review."""
        from fa_asmr.pipeline.audit import build_multiperspective_audit

        def _mk_toks(ci, st, en, sc=-1.2, skipped=False):
            if skipped:
                return [{"token": t, "score": 0.0, "skipped": True, "line_index": ci} for t in ("a", "i", "u", "e")]
            return [
                {"token": t, "score": sc, "skipped": False, "line_index": ci,
                 "original_start": st + k * (en - st) / 4.0,
                 "original_end": st + (k + 1) * (en - st) / 4.0}
                for k, t in enumerate(("a", "i", "u", "e"))
            ]

        # 6 clauses:
        # ci=0 (Mio home on A at 10..12s, skipped on B)
        # ci=1 (Futaba away on A: skipped on A, aligned on B -> strong borderline z=1.45 at A=15..17s -> HIGH!)
        # ci=2 (Futaba away on A: skipped on A, aligned on B -> strong borderline z=1.10 at A=40..42s -> HIGH or capped!)
        # ci=3 (Futaba away on A: skipped on A, aligned on B -> weak isolated z=0.55 at A=70..72s -> NORMAL!)
        # ci=4 (Futaba skipped on BOTH A & B -> already skipped_semantic, must NOT duplicate as away_borderline!)
        # ci=5 (Mio home on A at 18..20s, skipped on B -> gives after-context for ci=1!)
        toks_all = [["a", "i", "u", "e"] for _ in range(6)]
        res_a = (
            _mk_toks(0, 10.0, 12.0)
            + _mk_toks(1, 0.0, 0.0, skipped=True)
            + _mk_toks(2, 0.0, 0.0, skipped=True)
            + _mk_toks(3, 0.0, 0.0, skipped=True)
            + _mk_toks(4, 0.0, 0.0, skipped=True)
            + _mk_toks(5, 18.0, 20.0)
        )
        res_b = (
            _mk_toks(0, 0.0, 0.0, skipped=True)
            + _mk_toks(1, 15.0, 17.0)
            + _mk_toks(2, 40.0, 42.0)
            + _mk_toks(3, 70.0, 72.0)
            + _mk_toks(4, 0.0, 0.0, skipped=True)
            + _mk_toks(5, 0.0, 0.0, skipped=True)
        )
        away_bl = {
            "A": [
                {"clause_indices": [1], "clause_index": 1, "start": 15.0, "end": 17.0, "z_eff": 1.45, "z_h": 1.5, "z_1": 1.4, "fov": 0.10, "dt": 0.0, "seg_z_coh": 12.0, "drop_reason": "run_peak_gate", "speaker": "双葉", "perspective": "A"},
                {"clause_indices": [2], "clause_index": 2, "start": 40.0, "end": 42.0, "z_eff": 1.10, "z_h": 1.1, "z_1": 1.1, "fov": 0.05, "dt": 0.0, "seg_z_coh": 12.0, "drop_reason": "run_peak_gate", "speaker": "双葉", "perspective": "A"},
                {"clause_indices": [3], "clause_index": 3, "start": 70.0, "end": 72.0, "z_eff": 0.55, "z_h": 0.55, "z_1": 0.55, "fov": 0.05, "dt": 0.0, "seg_z_coh": 12.0, "drop_reason": "borderline_z", "speaker": "双葉", "perspective": "A"},
                {"clause_indices": [4], "clause_index": 4, "start": 90.0, "end": 92.0, "z_eff": 1.80, "z_h": 1.8, "z_1": 1.8, "fov": 0.0, "dt": 0.0, "seg_z_coh": 12.0, "drop_reason": "run_peak_gate", "speaker": "双葉", "perspective": "A"},
            ],
            "B": [],
        }
        rep = build_multiperspective_audit(
            alignment_tokens=toks_all,
            alignment_results_a=res_a,
            alignment_results_b=res_b,
            ono_clause_flags=[0] * 6,
            clause_surfaces=["みお前", "ふたば強1", "ふたば強2", "ふたば弱", "両側欠落", "みお後"],
            clause_speakers=[("澪",), ("双葉",), ("双葉",), ("双葉",), ("双葉",), ("澪",)],
            clause_line_nos=[1, 2, 3, 4, 5, 6],
            away_borderline=away_bl,
            max_high_away_clusters_per_side=1,  # cap to top-1 high cluster (ci=1 wins over ci=2!)
        )
        bl_sus = [s for s in rep["suspect_clauses"] if "away_borderline_audible" in s["reasons"]]
        self.assertEqual(rep["away_borderline_count"], 3)  # ci=4 excluded (both skipped)
        self.assertEqual(rep["away_borderline_high_count"], 1)  # capped at 1 -> ci=1 only!
        by_ci = {s["clause_index"]: s for s in bl_sus}
        self.assertEqual(by_ci[1]["priority"], "high")
        self.assertEqual(by_ci[2]["priority"], "normal")  # demoted by per-side cap
        self.assertEqual(by_ci[3]["priority"], "normal")  # weak isolated
        self.assertNotIn(4, by_ci)
        # Check priority_review carries away_info + target-time context (ci=0 before, ci=5 after)!
        pr_bl = [p for p in rep["priority_review"] if "away_borderline_audible" in p.get("reasons", ())]
        self.assertEqual(len(pr_bl), 1)
        self.assertEqual(pr_bl[0]["clause_index"], 1)
        self.assertEqual(pr_bl[0]["away_info"]["z_eff"], 1.45)
        self.assertTrue(any("みお前" in c for c in pr_bl[0].get("context_before", ())))
        self.assertTrue(any("みお後" in c for c in pr_bl[0].get("context_after", ())))

    def test_export_audit_clips_dual_perspective_fair_cap(self):
        """Dual-perspective export_audit_clips must keep total <= max_clips_per_kind
        while guaranteeing Perspective B a fair share (never starved by A)."""
        import os
        import tempfile
        import soundfile as sf
        from fa_asmr.pipeline.audit import export_audit_clips

        with tempfile.TemporaryDirectory() as td:
            sr = 16000
            wav_a = os.path.join(td, "track_A.wav")
            wav_b = os.path.join(td, "track_B.wav")
            sig = np.zeros((sr * 120, 2), dtype=np.float32)
            sf.write(wav_a, sig, sr)
            sf.write(wav_b, sig, sr)

            # A has 8 separated suspect windows; B has 6 separated suspect windows; cap=6 -> 3 A + 3 B!
            suspects = [
                {"clause_index": i, "line": i + 1, "speaker": "A", "text": "x", "start": float(i * 12 + 2), "end": float(i * 12 + 4), "perspective": "A", "priority": "high"}
                for i in range(8)
            ] + [
                {"clause_index": 100 + i, "line": 101 + i, "speaker": "B", "text": "y", "start": float(i * 12 + 2), "end": float(i * 12 + 4), "perspective": "B", "priority": "high"}
                for i in range(6)
            ]
            rep = {"suspect_clauses": suspects, "unaligned_speech_gaps": [], "priority_review": []}
            n = export_audit_clips(
                wav_a, rep, os.path.join(td, "clips"),
                max_clips_per_kind=6, audio_path_b=wav_b, priority_only=True, compact_clips=True,
            )
            self.assertEqual(n, 6)
            clips = rep["review_clips"]
            self.assertEqual(sum(1 for c in clips if c["perspective"] == "A"), 3)
            self.assertEqual(sum(1 for c in clips if c["perspective"] == "B"), 3)


if __name__ == "__main__":
    unittest.main()
