import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fa_asmr.aligners import multipersp_segments as seg
from fa_asmr.aligners.speaker_ownership import Candidate, choose_pair, local_ear, resolve_competition, shared_peaks
from fa_asmr.aligners.multipersp_ownership import conflicting_clock


class JointTests(unittest.TestCase):
    def test_early_voice_resolves_repetition_without_moving_a_chorus(self):
        def decode(i, lo, hi):
            return probe(12, -1.1) if lo < 12 < hi else []

        def evidence(i, row):
            return dict(mean_l=-1., mean_r=-1., diff=0., coverage=1., valid_phonemes=2)

        def margin(st, en, sp):
            return .3 if (st == 10) == (sp == "a") else -.3

        for order in ("ab", "ba"):
            for ready in (True, False):
                rows = {s: {int(s == "b"):probe(10, -1)} for s in order}
                judge = SimpleNamespace(ready=ready, margin_for=margin)
                resolve_competition(rows, [("a",),("b",)], [["na"],["na"]], [0,0],
                                    [0,1], evidence, decode, lambda *_: True, judge)
                self.assertEqual(rows["a"][0][0]["original_start"], 10)
                self.assertEqual(rows["b"][1][0]["original_start"], 12 if ready else 10)
                rows["a"][2] = rows["b"][2] = probe(12, -1)
                rows["b"][1] = probe(10, -1)
                resolve_competition(rows, [("a",),("b",),("a","b")], [["na"]]*3, [0]*3,
                                    [0,1,2], evidence, decode, lambda *_: True, judge)
                self.assertEqual(rows["b"][1][0]["original_start"], 10)

    def test_distinct_active_phones_are_not_duplicate_occupancy(self):
        row = [dict(_phone_spans=[(1,1,3),(2,3,5)])]
        self.assertTrue(shared_peaks(row, row))
        self.assertFalse(shared_peaks(row, [dict(_phone_spans=[(1,1,3),(2,5,6)])]))
        self.assertFalse(shared_peaks(row, [dict(_phone_spans=[(2,1,3),(1,3,5)])]))

    def test_displaced_syllable_requires_clean_bracket_and_strong_conflict(self):
        for chorus in (True,False):
            rows = {"a":{0:probe(1,-1),1:probe(8,-1)}, "b":{2:probe(1.2,-3),3:probe(10,-1)}}
            rows["b"][2][0]["original_end"] = 1.24
            tags = [("a",), ("a",), ("a","b") if chorus else ("b",), ("b",)]
            def decode(i, lo, hi):
                self.assertEqual((i,lo,hi), (2,9,10))
                return [dict(original_start=9.3, original_end=9.36, score=-4.9)]
            def evidence(i, row):
                sc = -2.9 if row[0]["original_start"] == 9.3 else -1.
                return dict(mean_l=sc,mean_r=sc,diff=0.,coverage=1.,valid_phonemes=2)
            resolve_competition(rows,tags,[["ka","na"],["ta"],["na"],["ka"]],[0]*4,[0,0,1,1],
                                evidence,decode,lambda *_:True,SimpleNamespace(ready=False))
            self.assertEqual(rows["b"][2][0]["original_start"], 1.2 if chorus else 9.3)

    def test_joint_assignment_independent_of_speaker_order(self):
        a = [Candidate(10, 10.7, -1, voice=.3), Candidate(11, 11.7, -1.1, voice=-.3)]
        b = [Candidate(10, 10.7, -1, voice=-.3), Candidate(11, 11.7, -1.1, voice=.3)]
        self.assertEqual(choose_pair(a, b), (0, 1))
        self.assertEqual(choose_pair(b, a), (1, 0))
        self.assertEqual(choose_pair(a, a), (0, 0))

    def test_opposite_ear_overlap_and_missing_evidence(self):
        a = [Candidate(1, 1.4, -1, ear=2)]
        b = [Candidate(1, 1.4, -1, ear=-2), Candidate(2, 2.6, -1)]
        self.assertEqual(choose_pair(a, b), (0, 0))
        self.assertEqual(choose_pair(a, [Candidate(1, 1.4, -1), b[1]]), (0, 0))

    def test_ear_requires_consistent_nearby_solos(self):
        self.assertEqual(local_ear(10, [(1, 2), (20, -2)]), 0)
        self.assertEqual(local_ear(10, [(1, 2), (60, 1)]), 0)
        for sign in (1, -1):
            self.assertEqual(local_ear(10, [(1, 2*sign), (14, sign)]), sign)

    def test_non_identical_solo_head_overlap_trimmed_by_overlap_voiceprint(self):
        """v2.8 Problem 2: non-identical same-ear solo collision where speaker B's long clause pulls its head
        onto speaker A's solo utterance is cleanly trimmed via chain-bounded escape candidate + overlap-zone VP."""
        # A[0]: 10.0-12.0s (solo A, vp=+0.48)
        # B[1]: 10.4-16.5s (head overlaps A[0] on 10.4-12.0s where VP for B is -0.48, real B starts at 12.5s!)
        rows = {
            "a": {0: [dict(original_start=10.0, original_end=12.0, score=-1.4)]},
            "b": {1: [dict(original_start=10.4, original_end=16.5, score=-1.3)]},
        }
        tags = [("a",), ("b",)]

        def decode(ci, lo, hi):
            if ci == 1 and lo >= 12.0 and hi >= 16.5:
                return [dict(original_start=12.5, original_end=16.5, score=-1.0)]
            return []

        def evidence(ci, row):
            sc = row[0]["score"]
            return dict(mean_l=sc, mean_r=sc, diff=0.1 if ci == 0 else -0.1, coverage=0.85, valid_phonemes=4)

        def margin(st, en, sp):
            if sp == "a":
                return 0.48 if en <= 12.1 else -0.35
            # For B: full span 10.4-16.5 looks mildly positive (+0.35), but overlap zone 10.4-12.0 is -0.48!
            if st >= 12.2:
                return 0.50
            if en <= 12.1:
                return -0.48
            return 0.35

        judge = SimpleNamespace(ready=True, margin_for=margin)
        stat = resolve_competition(
            rows, tags, [["o", "n", "a"], ["o", "n", "i", "i", "s", "a", "n"]],
            [0, 0], [0, 1], evidence, decode, lambda *_: True, judge,
        )
        self.assertEqual(stat["compared"], 1)
        self.assertEqual(len(stat["changes"]), 1)
        self.assertEqual(rows["a"][0][0]["original_start"], 10.0)
        self.assertEqual(rows["b"][1][0]["original_start"], 12.5)
        self.assertEqual(rows["b"][1][0]["original_end"], 16.5)


def probe(t, score, skipped=False):
    return [dict(original_start=t, original_end=t+1, score=score, skipped=skipped)]


class PerspectiveTests(unittest.TestCase):
    def test_clock_feedback_needs_inversion_and_both_neighbors(self):
        def row(start, end):
            return [dict(original_start=start, original_end=end, score=-1.5)]
        src = {0:row(5,5.5), 1:row(8,8.6), 2:row(9,10)}
        dst = {0:row(10,10.5), 1:row(8,8.5), 2:row(14,15)}
        candidate = row(13.1,13.6)
        def valid():
            return seg._verified_clock_inversion([0,1,2], src, dst, 5., candidate)
        self.assertTrue(valid())
        dst[2] = row(15,16)
        self.assertFalse(valid())
        dst[2] = row(14,15)
        dst[1] = row(11,12)
        self.assertFalse(valid())
        dst[1] = row(8,8.5)
        candidate[0]["original_start"] = 12.
        self.assertFalse(valid())

    def test_only_bidirectional_clock_conflict_is_reported(self):
        def clock(t):
            return [dict(src_st=0, src_en=120, dt=t, z_coh=11.)]
        clocks = {("X","A"):clock(30), ("X","B"):clock(-30), ("Y","A"):clock(5)}
        self.assertIsNone(conflicting_clock(clocks, "X", 60, 65))
        clocks["Y","B"] = clock(-5)
        self.assertEqual(conflicting_clock(clocks, "X", 60, 65), "Y")
        self.assertIsNone(conflicting_clock(clocks, "X", 60, 90))
        self.assertIsNone(conflicting_clock(clocks, "X", 160, 165))

    def test_fast_scene_change_requires_sustained_contrast(self):
        for count in (1, 4):
            n = 12 + count
            switch = set(range(6,6+count))
            p = np.full((4000,5), -5.)
            m = np.zeros(len(p), bool)
            a = {i:probe(i*2,-6 if i in switch else -1) for i in range(n)}
            b = {i:probe(i*2,-1 if i in switch else -6) for i in range(n)}
            sides, _ = seg.segment_and_assign_home(
                "X", list(range(n)), a,b, [["ka","na"]]*n, [0]*n,
                {i:[1,2,3,4] for i in a}, p,m,p,m,p,p,[])
            self.assertEqual(sides, ["B" if count == 4 and i in switch else "A" for i in a])

    def route(self, a, b, scenes=(), other=None, phones=4):
        p = np.zeros((2000, 5))
        m = np.zeros(len(p), bool)
        evidence = {}
        sides, records = seg.segment_and_assign_home(
            "X", [0], {0:a}, {0:b}, [["ha", "na"]]*3, [0]*3, {0:list(range(1, phones+1))},
            p, m, p, m, p-5, p-5, scenes, all_probe_A={"X":{0:a}, "Y":other or {}},
            evidence_out=evidence)
        return sides, records[0], evidence[0]

    def test_same_coverage_counted_once(self):
        row = [dict(original_start=10.1, original_end=10.34, score=-.8)]
        self.assertEqual(self.route(probe(10,-1.4), probe(12,-1.4), other={1:row,2:row})[0], ["SHARED"])

    def test_anchor_requires_both_clear_and_enough_phones(self):
        scenes = [dict(A_st=0,A_en=20,B_st=0,B_en=22,dt_AB=dt) for dt in (0., -2.)]
        with patch.object(seg, "_active_phoneme_sim", side_effect=lambda *a, **kw: .8 if abs(a[5])==2 else .01):
            for order in (scenes, scenes[::-1]):
                _, rec, ev = self.route(probe(10,-1), probe(12,-1), order)
                self.assertEqual(rec["dt_med"], -2.)
                self.assertTrue(ev["anchor"])
            _, rec, ev = self.route(probe(10,-1), probe(12,-1), scenes, phones=2)
            self.assertFalse(ev["anchor"])
            self.assertIsNone(rec["dt_med"])
            for skipped, status in [(True, "undetected"), (False, "weak")]:
                _, rec, ev = self.route(probe(10,-5,skipped), probe(12,-5,skipped), scenes)
                self.assertFalse(rec["raw_clear"])
                self.assertEqual(ev["A"], status)
                self.assertFalse(ev["anchor"])
