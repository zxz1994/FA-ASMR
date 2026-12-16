"""双视角的同步、分段与混合版本配对回归。"""
import itertools
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from fa_asmr.aligners import multipersp_segments as ms
from fa_asmr.pipeline.pairing import auto_pair_files
from fa_asmr_cli import _looks_like_multi_persp_batch


def tokens(ci, start, score=-1.0):
    return [
        dict(token=ch, line_index=ci, score=score, skipped=False,
             original_start=start + i * .1, original_end=start + (i + 1) * .1)
        for i, ch in enumerate("abcd")
    ]


class SharedRepairTests(unittest.TestCase):
    def test_projection_cannot_cross_clear_home_before_shared_run(self):
        for swap in (False, True):
            starts, _ = self.repair([(20., -1.), (22., -5.), (23., -5.)],
                                    [(9., -5.), (10., -3.), (11., -3.)],
                                    swap=swap, home_first=True)
            self.assertEqual(starts, [20., 22., 23.])

    def repair(self, target, peer, confirmed=(), swap=False, reverse=True, separate=False, short=(),
               home_first=False):
        a = {i: tokens(i, *v) for i, v in enumerate(target)}
        b = {i: tokens(i, *v) for i, v in enumerate(peer)}
        for i in short:
            a[i], b[i] = a[i][:2], b[i][:2]
        left, right = ("B", "A") if swap else ("A", "B")
        tracks = {left: {"S": a}, right: {"S": b}}
        seg = dict(src_st=0., src_en=50., dt=0., dt_curve=[], z_coh=10.)
        dt = {("S", right): [seg]}
        if separate:
            dt[("S", right)] = [dict(seg, src_en=21.), dict(seg, src_st=22.)]
        if reverse:
            dt[("S", left)] = [seg]
        n = len(a)
        em = np.zeros((2500, 5), np.float32)

        def verify(toks, ctx, ch, adv, st, en, *args, **kwargs):
            if ctx["side"] == left and st in confirmed:
                return dict(matched=True, sc_bal=-1.5, start_sec=st, end_sec=en,
                            tokens=tokens(0, st, -1.5))
            return dict(matched=False)

        with patch.object(ms, "slice_ctc_verify_clause", side_effect=verify):
            stats = ms.repair_shared_synchrony(
                {"S": list(a)}, {"S": [left if home_first else "SHARED"] + ["SHARED"] * (n-1)},
                tracks["A"], tracks["B"], dt, {},
                {"side": "A"}, {"side": "B"}, [em], [em], em, em,
                [[t["token"] for t in a[i]] for i in a], list(range(n)), [0] * n, ["テスト"] * n,
                [("S",)] * n, {i: list(range(1, len(a[i]) + 1)) for i in a})
        return [ms._clause_summary(a[i])["st"] for i in a], stats["fixed_" + left]

    def test_two_verified_clauses_blocked_by_weak_sync(self):
        for swap in (False, True):
            starts, count = self.repair(
                [(20., -5.), (24., -5.), (25., -5.)],
                [(18., -4.), (19., -1.), (21., -1.)], (19., 21.), swap)
            self.assertEqual(starts, [18., 19., 21.])
            self.assertEqual(count, 3)

    def test_one_way_projection_between_consistent_neighbors(self):
        for swap in (False, True):
            starts, count = self.repair(
                [(30., -4.8), (32., -2.), (34., -4.8), (36., -4.8)],
                [(10., -2.), (12., -3.), (14., -2.), (16., -2.)],
                swap=swap, reverse=False, short=(1,))
            self.assertEqual(starts, [10., 12., 14., 16.])
            self.assertEqual(count, 4)

    def test_one_way_neighbors_do_not_override_clear_long_clause(self):
        starts, count = self.repair(
            [(30., -4.8), (32., -1.), (34., -4.8), (36., -4.8)],
            [(10., -2.), (12., -3.), (14., -2.), (16., -2.)], reverse=False)
        self.assertEqual(starts[1], 32.)
        self.assertEqual(count, 3)

    def test_verified_repair_does_not_move_strong_sync_boundary(self):
        starts, _ = self.repair(
            [(20., -1.), (24., -5.), (25., -5.)],
            [(18., -1.), (19., -1.), (21., -1.)], (19., 21.))
        self.assertEqual(starts[0], 20.)

    def test_do_not_override_isolated_clear_detection(self):
        starts, _ = self.repair([(30., -2.), (32., -4.8)], [(20., -3.), (23., -1.)],
                                confirmed=(23.,), separate=True)
        self.assertEqual(starts, [30., 23.])

    def test_single_unverified_projection_preserves_viable_target(self):
        for swap in (False, True):
            starts, count = self.repair([(24., -3.28)], [(20., -1.)], swap=swap)
            self.assertEqual((starts, count), ([24.], 0))


class SharedJumpTests(unittest.TestCase):
    def test_continuous_shared_drift_needs_two_clocks_and_weak_peer(self):
        for case in ("ok", "reverse", "heard", "clock", "peer", "missing", "excluded"):
            with self.subTest(case=case):
                a = {i: tokens(i, t, -8. if i in (2, 3) else -5. if i in (6, 7, 8) else -1.)
                     for i, t in enumerate((5., 6., 7., 8., 9., 10., 11., 12., 13., 16.))}
                b = {i: tokens(i, t, -1. if i in (0, 1, 9) else -6.)
                     for i, t in enumerate((5.5, 6.5, 8., 9., 10., 10.4, 10.82, 11.5, 12., 16.5))}
                if case == "peer":
                    b[4] = tokens(4, 10.)
                rev = case == "reverse"
                clocks = [[dict(src_st=0., src_en=30., dt=d)] for d in (.5, -.5 if case != "clock" else 2.)]
                def joint(n, indices, start, end, dt):
                    return {i: (tokens(i, 8.5+i), tokens(i, 9.+i)) for i in indices}
                def verify(n, ci, st, en):
                    if ci in (2, 3, 8):
                        return dict(matched=True, sc_bal=-1. if case == "heard" and ci == 2 else -6.)
                    return dict(matched=case != "missing", sc_bal=-1., adv=8., start_sec=st, end_sec=en)
                count = ms._repair_shared_jump(
                    list(a), ["SHARED"]*10, [b, a] if rev else [a, b], clocks[::-1] if rev else clocks,
                    [0, 0, 1, 1, 2, 2, 3, 3, 4, 5], [0]*10, {i: [1]*7 for i in a},
                    {3} if case == "excluded" else set(), joint, verify)
                ok = case in ("ok", "reverse", "heard", "excluded")
                self.assertEqual(count, int(ok))
                self.assertEqual(ms._clause_summary(b[4])["st"], 9.5 if ok else 10.)
                self.assertEqual(ms._clause_summary(a[8])["skipped"], ok)
                self.assertEqual(ms._clause_summary(a[2])["skipped"], case in ("ok", "reverse"))

    def test_missing_line_before_shared_turn_requires_two_sided_silence(self):
        for mode in ("missing", "heard", "weak_anchor", "excluded", "shift", "no_evidence"):
            with self.subTest(mode=mode):
                a = {i: tokens(i, 10.+i, -9. if i in (2, 3) else -1.) for i in range(5)}
                b = {i: ms._make_skipped_clause_tokens("abcd", i) for i in a}
                b[0] = tokens(0, 10.5)
                b[2] = tokens(2, 12.5, -9.)
                if mode == "weak_anchor":
                    a[1] = tokens(1, 11., -4.)
                def verify(n, i, st, en):
                    if mode == "no_evidence":
                        return {"matched": False}
                    score = -1. if i == 1 or (mode == "heard" and i == 2 and n == 1) else -7.
                    return dict(matched=True, sc_bal=score, adv=8., start_sec=st, end_sec=en)
                ms._repair_jump_prefix(
                    [0, 1, 2, 3, 4], 4, {i: "A" for i in a}, [a, b],
                    [0, 0, 1, 1, 2], {i: [1]*10 for i in a}, {2} if mode == "excluded" else set(),
                    0, 2. if mode == "shift" else .5, verify)
                self.assertEqual(ms._clause_summary(b[1])["skipped"], mode != "missing")
                self.assertEqual(ms._clause_summary(a[3])["skipped"], mode == "missing")
                self.assertEqual(ms._clause_summary(b[2])["skipped"], mode == "missing")

    def test_realign_only_inside_reciprocal_clock_and_clear_anchors(self):
        for mode in ("ok", "clock", "weak", "missing", "protected", "short", "excluded", "reverse", "audible"):
            with self.subTest(mode=mode):
                a = {i: tokens(i, t, -5. if 2 <= i <= 4 else -1.)
                     for i,t in enumerate((8., 10., 5., 6., 7., 18.))}
                b = {i: tokens(i, t, -5. if 2 <= i <= 4 else -1.)
                     for i,t in enumerate((3., 4., 5.5, 6.5, 7.5, 18.5))}
                b[0] = ms._make_skipped_clause_tokens("abcd", 0)
                if mode == "protected":
                    b[3] = tokens(3, 6.5)
                ids = {i: [1] * (2 if mode == "short" else 7) for i in a}
                ids[4] = [1] * 18
                def clock(dt):
                    return [dict(src_st=0., src_en=40., dt=dt)]
                def joint(n, indices, start, end, delta):
                    self.assertEqual(n, int(rev))
                    self.assertEqual(indices, [2, 3])
                    return {i: (tokens(i, 14.+i), tokens(i, 14.5+i))
                            for i in indices if not (mode == "missing" and i == 3)}
                def verify(side, ci, st, en):
                    if ci == 4 and mode != "audible":
                        return dict(matched=True, sc_bal=-6.)
                    return dict(matched=True, sc_bal=-6. if mode == "weak" else -1.,
                                adv=8., start_sec=st, end_sec=en)
                rev = mode == "reverse"
                tracks = [b, a] if rev else [a, b]
                clocks = [clock(.5), clock(-.5 if mode != "clock" else 2.)]
                ms._repair_shared_jump(
                    list(a), ["B" if rev else "A"] + ["SHARED"]*5, tracks, clocks[::-1] if rev else clocks,
                    [0, 0, 1, 1, 2, 3], [0]*6, ids, {0} if mode == "excluded" else set(),
                    joint, verify)
                accepted = mode in ("ok", "reverse")
                self.assertEqual(ms._clause_summary(a[2])["st"], 16. if accepted else 5.)
                self.assertEqual(ms._clause_summary(b[1])["st"], 10.5 if accepted else 4.)
                self.assertEqual(ms._clause_summary(b[0])["skipped"], not accepted)
                self.assertEqual(ms._clause_summary(a[4])["skipped"], accepted)
                self.assertEqual(ms._clause_summary(b[5])["st"], 18.5)


class AwayProbeTests(unittest.TestCase):
    def test_weaker_guest_requires_verified_neighbor_and_frame_agreement(self):
        scene = dict(A_st=0., A_en=40., B_st=0., B_en=40., dt_AB=2.)
        for case in ("ok", "no_anchor", "shift", "weak", "excluded", "other_line"):
            with self.subTest(case=case):
                h = {0: tokens(0, 10.), 1: tokens(1, 12.)}
                g = {0: tokens(0, 8.), 1: tokens(1, 10.08 if case == "shift" else 10., -2.85)}
                out = {i: ms._make_skipped_clause_tokens("abcd", i) for i in (1, 0)}
                def verify(ci, st, en):
                    return dict(matched=True, sc_bal=-5. if ci and case == "weak" else -2.,
                                adv=7., start_sec=st, end_sec=en)
                ms._recover_clock_gaps(out, "B", h, g, [scene], [], [0, 0], {0: [1]*10, 1: [1]*12},
                                       {0} if case == "no_anchor" else {1} if case == "excluded" else set(),
                                       verify, [0, int(case == "other_line")])
                self.assertEqual(ms._clause_summary(out[1])["skipped"], case != "ok")

    def test_guest_end_tolerance_is_inclusive_at_eleven_frames(self):
        for end, expected in ((788.72, True), (788.70, False)):
            home = {0: tokens(0, 787.10)}
            guest = {0: tokens(0, 787.12)}
            home[0][-1]["original_end"] = 788.76
            guest[0][-1]["original_end"] = 788.94
            out = {0: ms._make_skipped_clause_tokens("abcd", 0)}
            scene = dict(A_st=540., A_en=990., B_st=540., B_en=990., dt_AB=0.)
            def verify(ci, st, en):
                return dict(matched=True, sc_bal=-2.3, adv=7., start_sec=787.12, end_sec=end)
            ms._recover_clock_gaps(out, "B", home, guest, [scene], [], [0], {0: [1]*10}, set(), verify)
            self.assertEqual(not ms._clause_summary(out[0])["skipped"], expected)

    def test_isolated_guest_in_uncovered_scene_needs_local_audio(self):
        scene = dict(A_st=70., A_en=120., B_st=60., B_en=110., dt_AB=10.)
        for mode in ("tail", "no_clock", "covered", "weak", "short", "excluded",
                     "other_time", "ambiguous", "collision", "ono", "other_end"):
            with self.subTest(mode=mode):
                h = {0: tokens(0, 100.), 1: tokens(1, 105.)}
                g = {0: tokens(0, 90., -1.7)}
                if mode == "other_end":
                    g[0][-1]["original_end"] += .4
                out = {0: ms._make_skipped_clause_tokens("abcd", 0)}
                if mode == "collision":
                    out[1] = tokens(1, 90.1)
                def verify(ci, start, end):
                    self.assertAlmostEqual(start, 90.)
                    return dict(matched=True, sc_bal=-5. if mode == "weak" else -1.6,
                                adv=7., start_sec=91. if mode == "other_time" else 90., end_sec=90.4)
                ms._recover_clock_gaps(
                    out, "B", h, g, [scene] * (2 if mode == "ambiguous" else 1),
                    [] if mode == "no_clock" else [dict(src_st=0., src_en=120. if mode == "covered" else 45.)],
                    [int(mode == "ono"), 0], {0: [1] * (2 if mode == "short" else 9), 1: [1]*9},
                    {0} if mode == "excluded" else set(), verify)
                if mode in ("tail", "no_clock"):
                    self.assertEqual(out[0], g[0])
                    self.assertIsNot(out[0][0], g[0][0])
                else:
                    self.assertTrue(ms._clause_summary(out[0])["skipped"])

    def recover(self, *, swap=False, gap=0., shift=0., split=False, excluded=(),
                short=False, weak=False, ono=False, one_line=False):
        home = {i: tokens(i, t + (gap if i == 2 else 0.)) for i, t in enumerate((5., 8., 10.))}
        offset = 2. if swap else -2.
        guest = {i: tokens(i, ts[0]["original_start"] + offset + (shift if i == 1 else 0.),
                           -5. if weak and i == 1 else -1.5) for i, ts in home.items()}
        scene = dict(A_st=2., A_en=32., B_st=0., B_en=30., dt_AB=2.)
        scenes = [dict(scene, A_en=9., B_en=7.), dict(scene, A_st=9., B_st=7.)] if split else [scene]
        result = ms._verified_away_probes(
            list(home), "A" if swap else "B", home, guest, scenes, [0, int(ono), 0],
            [0, 0, 0] if one_line else [0, 1, 1], {i: list(range(2 if short else 6)) for i in home},
            set(excluded))
        if result:
            self.assertEqual(result, guest)
            result[0][0]["_mp_home"] = False
            self.assertNotIn("_mp_home", guest[0][0])
        return list(result)

    def test_local_run_with_no_speaker_clock_uses_guest_timing(self):
        for swap in (True, False):
            self.assertEqual(self.recover(swap=swap, shift=.06), [0, 1, 2])

    def test_no_borrowing_across_breaks_or_from_weak_probes(self):
        for opts in (dict(gap=14.), dict(shift=.9), dict(split=True), dict(excluded=(1,)),
                     dict(short=True), dict(weak=True), dict(ono=True), dict(one_line=True)):
            with self.subTest(opts=opts):
                self.assertEqual(self.recover(**opts), [])

    def test_local_followup_requires_both_clauses_and_clear_foreground(self):
        home = {i: tokens(i, t) for i, t in enumerate((4., 7., 10., 14., 17.))}
        guest = {i: tokens(i, t) for i, t in enumerate((2., 5., 8.))}
        scene = dict(A_st=2., A_en=32., B_st=0., B_en=30., dt_AB=2.)
        for mode in ("ok", "weak", "overlap", "reversed", "excluded"):
            def verify(ci, start, end):
                t = 13.5 if ci == 3 else (13. if mode == "reversed" else 15.)
                return dict(matched=True, sc_bal=-6. if mode == "weak" and ci == 4 else -1.5,
                            adv=7., fg_overlap=.8 if mode == "overlap" else 0.,
                            tokens=tokens(ci, t), start_sec=t, end_sec=t+.4)

            with self.subTest(mode=mode):
                out = ms._verified_away_probes(
                    list(home), "B", home, guest, [scene], [0]*5, [0, 1, 1, 2, 2],
                    {i: list(range(6)) for i in home}, {4} if mode == "excluded" else set(), verify)
                self.assertEqual(list(out), list(home) if mode == "ok" else list(guest))
                if mode == "ok":
                    self.assertEqual(ms._clause_summary(out[3])["st"], 13.5)


class SharedCutPrefixTests(unittest.TestCase):
    """同一行后半被单侧剪走，前半的弱匹配却落在同步容差内。"""

    def test_weak_sync_before_cut_requires_two_distinct_confirmed_offsets(self):
        for case in ("cut", "heard", "strong", "no_clock", "same_offset", "missing"):
            with self.subTest(case=case):
                src = {i: tokens(i, t) for i, t in enumerate((7., 10., 12., 13., 18.))}
                dst = {i: tokens(i, t, -7. if 1 <= i <= 2 else -1.)
                       for i, t in enumerate((8., 11.5, 12.1, 12.6, 14.))}
                if case == "strong":
                    dst[1] = tokens(1, 11.5)
                if case == "same_offset":
                    dst[4] = tokens(4, 19.)
                clocks = [dict(src_st=0., src_en=15., dt=1.), dict(src_st=9., src_en=25., dt=-4.)]
                def absent(i, dt):
                    return not (case == "heard" and i == 2 and dt == 1.)
                ids = ms._weak_cut_prefix(
                    list(range(5)), 3, {0, 1, 2, 4}, src, dst,
                    [] if case == "no_clock" else clocks, [0, 1, 2, 2, 3],
                    [0, 0, 0, 0, int(case == "missing")], absent)
                self.assertEqual(ids, [1, 2] if case == "cut" else [])

    def run_case(self, swap=False, *, same_line=True, host=10., score=-7., shift=1.6,
                 waveform=False, verified=False, clock_conflict=False, cut=True):
        left, right = ("B", "A") if swap else ("A", "B")
        target = {0: tokens(0, 10., score), 1: tokens(1, 19. if cut else 13., -6.)}
        source = {0: tokens(0, 10. + shift), 1: tokens(1, 13.)}
        tracks = {left: {"S": target, "T": {2: tokens(2, host)}}, right: {"S": source}}
        seg = dict(src_st=0., src_en=30., dt=0., dt_curve=[])
        clocks = {("S", right): [seg]}
        if clock_conflict:
            clocks["S", right].append(dict(seg, dt=-shift))
        em = np.zeros((1500, 5), np.float32)
        ctx = {"_stereo_wav": np.zeros((2, 480000), np.float32)}

        def verify(words, context, channels, adv, st, en, *args, **kwargs):
            if verified and st < 12.:
                return dict(matched=True, sc_bal=-2., start_sec=st, end_sec=en, tokens=tokens(0, st))
            return dict(matched=False)

        with patch.object(ms, "slice_ctc_verify_clause", side_effect=verify), \
             patch.object(ms, "_waveform_matches", return_value=waveform):
            stats = ms.repair_shared_synchrony(
                {"S": [0, 1], "T": [2]}, {"S": ["SHARED"] * 2, "T": [left]},
                tracks["A"], tracks["B"], clocks, {}, ctx, ctx, [em], [em], em, em,
                [list("abcd")] * 3, [0, 0 if same_line else 1, 2], [0] * 3, None,
                [("S",), ("S",), ("T",)], {i: [1, 2, 3, 4] for i in range(3)})
        self.assertFalse(any(t["skipped"] for row in source.values() for t in row))
        self.assertEqual(stats["dropped_" + right], 0)
        self.assertEqual(stats["dropped_" + left], sum(ms._clause_summary(v)["skipped"] for v in target.values()))
        return [i for i in target if ms._clause_summary(target[i])["skipped"]]

    def test_cut_removes_false_prefix_in_other_speakers_voice(self):
        for swap in (False, True):
            with self.subTest(swap=swap):
                self.assertEqual(self.run_case(swap), [0, 1])

    def test_keep_prefix_if_evidence_is_incomplete(self):
        for opts in (dict(same_line=False), dict(host=10.2), dict(score=-2.),
                     dict(shift=.1), dict(waveform=True), dict(verified=True),
                     dict(clock_conflict=True)):
            with self.subTest(opts=opts):
                self.assertEqual(self.run_case(**opts), [1])
        self.assertEqual(self.run_case(cut=False), [])


class SharedRepeatTests(unittest.TestCase):
    def run_case(self, *, swap=False, missing=None, split=False, strong=False, cut=False,
                 duplicate=True, next_start=9., reverse_clock=0.):
        words = [list("abcd"), list("efgh"), list("abcd" if duplicate else "ijkl"), list("mnop")]
        tracks = [{i: tokens(i, t, -4.9 if i in (1, 2) and not strong else -2.)
                   for i, t in enumerate((6., 2., 6., next_start))},
                  {i: tokens(i, t, -3.) for i, t in enumerate((6., 7., 8., 9.))}]
        for tr in tracks:
            for i, row in tr.items():
                for token, word in zip(row, words[i]):
                    token["token"] = word
        curves = [[dict(src_st=0., src_en=10., dt=reverse_clock)],
                  [dict(src_st=0., src_en=7.5 if cut else 10., dt=0.)]]
        if swap:
            tracks.reverse()
            curves.reverse()
        wav = np.zeros((2, 160000), np.float32)
        with patch.object(ms, "_waveform_matches", side_effect=lambda a, b, st, en, dt: round(st) != missing):
            counts = ms._repair_shared_boundaries(
                list(range(4)), ["SHARED"] * 4, tracks, curves, [wav, wav], [None, None],
                words, {i: [1, 2, 3, 4] for i in range(4)}, [0] * 4, [0, 0, int(split), 1])
        self.assertEqual([ms._clause_summary(ts)["st"] for ts in tracks[1-int(swap)].values()], [6., 7., 8., 9.])
        return counts, [ms._clause_summary(ts)["st"] for ts in tracks[int(swap)].values()][:3]

    def test_restore_repeated_phrase_and_middle_together(self):
        for swap in (False, True):
            self.assertEqual(self.run_case(swap=swap), ((0, 2) if swap else (2, 0), [6., 7., 8.]))

    def test_leave_ambiguous_repeats_untouched(self):
        for opts in (dict(missing=6), dict(missing=7), dict(missing=8), dict(strong=True),
                     dict(split=True), dict(cut=True), dict(duplicate=False), dict(next_start=8.2),
                     dict(reverse_clock=.4)):
            with self.subTest(opts=opts):
                self.assertEqual(self.run_case(**opts), ((0, 0), [6., 2., 6.]))


class SharedOverlapTests(unittest.TestCase):
    """短句与另一角色长句抢同一段音素，原来的两轨时差仍然完全一致。"""

    def run_case(self, *, blocked=False, partial=False, missing=False, drift=0., cut=False,
                 weak=False, swap=False, silent=False, old_drift=0., crossing=False):
        words = [list("abcdef"), list("ghijklmn"), ["go", "me"], list("ab")]
        if crossing:
            words[2], words[3] = words[3], words[2]
        speakers = [("reader",), ("reader",), ("guest",), ("guest",)]
        groups = {"reader": [0, 1], "guest": [2, 3]}
        maps = []
        curves = {}
        for side, shift in zip("AB", (0., 2.) if swap else (2., 0.)):
            spans = [(7., 9.), (10., 12.), (9.9 if partial else 10.4, 10.8),
                     (9.3, 9.85) if blocked else (13., 13.5)]
            if crossing:
                spans[2], spans[3] = (9.75, 9.95), spans[2]
            elif side == "B" and old_drift:
                spans[2] = (10.4 + old_drift, 10.8 + old_drift)
            track = {}
            for role, indices in groups.items():
                track[role] = {}
                for i in indices:
                    st, en = spans[i]
                    edges = np.linspace(st + shift, en + shift, len(words[i]) + 1)
                    track[role][i] = [dict(token=w, line_index=i, original_start=edges[j],
                                          original_end=edges[j + 1], score=-1.5)
                                      for j, w in enumerate(words[i])]
                curves[role, side] = [dict(src_st=(10. if cut else 0.) + shift,
                                           src_en=20., dt=2. - 2 * shift, dt_curve=[])]
            maps.append(track)

        def verify(toks, ctx, ch, adv, start, end, *args, **kwargs):
            if missing and ctx["side"] == "B":
                return {"matched": False}
            t = 9.5 + ctx["shift"] + (drift if ctx["side"] == "B" else 0.)
            self.assertLessEqual(start, t)
            self.assertGreaterEqual(end, t + .2)
            return dict(matched=True, start_sec=t, end_sec=t + .2, sc_bal=-4. if weak else -2.7,
                        adv=6., tokens=[dict(token=w, original_start=t + j * .1,
                                            original_end=t + (j + 1) * .1, score=-2.5)
                                        for j, w in enumerate(toks)])

        em = np.zeros((1000, 20), np.float32)
        flags = [0, 0, int(silent), 0]
        shifts = (0., 2.) if swap else (2., 0.)
        with patch.object(ms, "slice_ctc_verify_clause", side_effect=verify):
            ms.repair_shared_synchrony(
                groups, {s: ["SHARED"] * 2 for s in groups}, *maps, curves, {},
                dict(side="A", shift=shifts[0]), dict(side="B", shift=shifts[1]),
                [em], [em], em, em, words, list(range(4)), flags, ["前", "後", "ごめっ", "先"],
                speakers, {i: list(range(1, len("".join(w)) + 1)) for i, w in enumerate(words)})
        return maps, words, speakers, shifts

    def test_original_must_also_agree_across_views(self):
        maps, _, _, _ = self.run_case(old_drift=.32)
        self.assertAlmostEqual(maps[0]["guest"][2][0]["original_start"], 12.4)
        self.assertAlmostEqual(maps[1]["guest"][2][0]["original_start"], 10.72)

    def test_do_not_move_before_previous_line_even_without_overlap(self):
        maps, _, _, shifts = self.run_case(crossing=True)
        for track, shift in zip(maps, shifts):
            t = track["guest"][3][0]
            self.assertAlmostEqual(t["original_start"], 10.4 + shift)
            self.assertEqual(t["_shared_overlap"]["blocking_clause"], 2)

    def test_nearby_gap_requires_both_views_and_preserves_token_identity(self):
        for swap in (False, True):
            maps, _, _, shifts = self.run_case(swap=swap)
            for track, shift in zip(maps, shifts):
                hit = track["guest"][2]
                self.assertAlmostEqual(hit[0]["original_start"], 9.5 + shift)
                self.assertEqual([t["line_index"] for t in hit], [2, 2])
                self.assertEqual([t["token"] for t in hit], ["go", "me"])
                self.assertEqual(track["reader"][1][0]["original_start"], 10. + shift)

    def test_no_move_for_partial_overlap_weak_one_sided_or_cross_cut(self):
        for kwargs in [dict(partial=True), dict(weak=True), dict(missing=True),
                       dict(cut=True), dict(drift=.22), dict(silent=True)]:
            with self.subTest(**kwargs):
                maps, _, _, shifts = self.run_case(**kwargs)
                for track, shift in zip(maps, shifts):
                    t = track["guest"][2][0]
                    self.assertAlmostEqual(t["original_start"], shift + (9.9 if kwargs.get("partial") else 10.4))
                    self.assertNotIn("_shared_overlap", t)

    def test_do_not_jump_over_neighbor_send_candidate_to_audit(self):
        from fa_asmr.pipeline.audit import build_multiperspective_audit
        maps, words, speakers, shifts = self.run_case(blocked=True)
        for track, shift in zip(maps, shifts):
            self.assertAlmostEqual(track["guest"][2][0]["original_start"], 10.4 + shift)
        flat = [[t for i, (s,) in enumerate(speakers) for t in track[s][i]] for track in maps]
        audit = build_multiperspective_audit(
            words, *flat, [0] * 4, ["前", "後", "ごめっ", "先"], speakers, [1, 2, 3, 4])
        hits = [x for x in audit["priority_review"] if "shared_overlap_conflict" in x["reasons"]]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["clause_index"], 2)
        info = hits[0]["shared_overlap"]
        self.assertEqual(info["blocking_clause"], 3)
        self.assertEqual(info["other_clause"], 1)
        self.assertEqual(info["candidate_start"], 11.5 if hits[0]["perspective"] == "A" else 9.5)

    def test_auditing_a_jump_keeps_neighbors_scoring_better_on_other_side(self):
        from fa_asmr.pipeline.audit import build_multiperspective_audit

        # A 侧两句相隔不到两秒。前一句在 B 得分更高，不能因此判后一条孤立。
        starts = [1., 29., 30.8, 31., 61.]
        speakers = [("guest",), ("guest",), ("reader",), ("guest",), ("guest",)]
        a = [t for i, st in enumerate(starts) for t in tokens(i, st)]
        b = [t for i, st in enumerate(starts) for t in tokens(i, st + 2., -.8 if i == 1 else -2.)]
        args = ([0] * 5, ["前", "ごめっ", "話", "ありがと", "後"], speakers, list(range(5)))
        for left, right in ((a, b), (b, a)):
            report = build_multiperspective_audit([list("abcd")] * 5, left, right, *args)
            self.assertFalse(any(x["clause_index"] == 3 and "isolated_speaker_jump" in x["reasons"]
                                 for x in report["suspect_clauses"]))

    def test_review_clip_includes_alternative_without_moving_original(self):
        import tempfile
        import soundfile as sf
        from fa_asmr.pipeline.audit import export_audit_clips

        item = dict(start=2.5, end=2.9, priority="high", clause_index=2,
                    shared_overlap=dict(candidate_start=1.3, candidate_end=1.6))
        report = dict(suspect_clauses=[item], priority_review=[])
        with tempfile.TemporaryDirectory() as td:
            wav = str(Path(td) / "voice.wav")
            sf.write(wav, np.zeros(64000, np.float32), 16000)
            export_audit_clips(wav, report, td, pad_sec=.2)
            self.assertEqual(report["review_clips"][0]["start"], 1.1)
            self.assertEqual(item["start"], 2.5)


class SharedPairTests(unittest.TestCase):
    """前一句被吸到另一人的长句开头，恰好挡住后一句的真实起点。"""

    def pair(self, case=""):
        groups = {"guest": [0, 1, 4], "reader": [2, 3]}
        words = [list("abcd"), ["mi", "o", "sa", "n"], list("abcdef"), list("abcdef"), ["na", "ni"]]
        if case in ("borrowed", "distinct"):
            groups["reader"].insert(0, 5)
            words.append(list("miosan" if case == "borrowed" else "abcdef"))
        ids = {i: list(range(1, len("".join(w)) + 1)) for i, w in enumerate(words)}
        sides = {sp: ["SHARED"] * len(g) for sp, g in groups.items()}
        tracks, channels, curves = [], [], {}
        for side, shift in zip("AB", (2., 0.)):
            spans = [(1., 2.), (12.9, 13.5), (10., 12.), (13., 15.), (13.8, 14.2)]
            if len(words) > 5:
                spans.append((4., 4.72))
            track = {}
            for sp, indices in groups.items():
                track[sp] = {}
                for i in indices:
                    edges = np.linspace(*spans[i], len(words[i]) + 1) + shift
                    track[sp][i] = [dict(token=w, line_index=i, original_start=edges[k],
                                         original_end=edges[k + 1], score=-1.5)
                                    for k, w in enumerate(words[i])]
                curves[sp, side] = [dict(src_st=6. if case == "cut" else 0., src_en=20.,
                                         dt=2. - 2 * shift, dt_curve=[])]
            if case != "clear":
                track["guest"][1][0]["score"] = -6.
            tracks.append(track)
            # 不模拟立体声检索，直接构造两个耳道的音素分数。
            em = np.full((3, 1000, 10), -10., np.float32)
            ear = 2 if case == "right" else 1
            for st in ([4., 8.] if case == "repeat" else [4.]):
                frames = int((st + shift) * 50) + np.arange(6) * 6
                if side == "B" and case == "drift":
                    frames[2:] += 8
                if side != "B" or case != "missing":
                    em[ear, frames, ids[1]] = -1.3
            if case == "center":
                em[2] = em[1]
            channels.append(em[:1] if case == "mono" else em)

        def verify(toks, shift, *args, **kwargs):
            st = 12.6 + shift
            return dict(matched=True, start_sec=st, end_sec=st + .32, sc_bal=-1.4, adv=5.,
                        tokens=[dict(token=w, original_start=st + .16 * k,
                                     original_end=st + .16 * (k + 1), score=-1.4)
                                for k, w in enumerate(toks)])

        with patch.object(ms, "slice_ctc_verify_clause", side_effect=verify):
            count = ms._recover_masked_shared(groups, sides, tracks, curves, [2., 0.],
                                              channels, [None, None], words, [0] * len(words), ids)
        return count, tracks

    def test_moves_both_clauses_on_both_views(self):
        for case in ("left", "right", "distinct"):
            count, tracks = self.pair(case)
            self.assertEqual(count, 2)
            for track, shift in zip(tracks, (2., 0.)):
                first, second = track["guest"][1], track["guest"][4]
                self.assertEqual([t["token"] for t in first], ["mi", "o", "sa", "n"])
                self.assertTrue(all(t["line_index"] == 1 for t in first))
                self.assertAlmostEqual(first[0]["original_start"], 4. + shift)
                self.assertAlmostEqual(first[-1]["original_end"], 4.62 + shift)
                self.assertAlmostEqual(second[0]["original_start"], 12.6 + shift)
                self.assertNotIn("_shared_overlap", second[0])
                self.assertAlmostEqual(track["reader"][3][0]["original_start"], 13. + shift)

    def test_rejects_entire_pair_on_ambiguous_or_incomplete_evidence(self):
        for case in ("repeat", "mono", "center", "cut", "missing", "clear", "drift", "borrowed"):
            with self.subTest(case=case):
                count, tracks = self.pair(case)
                self.assertEqual(count, 0)
                for track, shift in zip(tracks, (2., 0.)):
                    first, second = track["guest"][1], track["guest"][4]
                    self.assertAlmostEqual(first[0]["original_start"], 12.9 + shift)
                    self.assertAlmostEqual(second[0]["original_start"], 13.8 + shift)
                    self.assertEqual(second[0]["_shared_overlap"]["blocking_clause"], 1)


class SharedWaveformTests(unittest.TestCase):
    """共享台词有两种边界错误，拖音只对上中段，或长句句尾滑到另一人身上。"""

    def run_case(self, case="", reverse=False):
        rng = np.random.default_rng(321)
        waves = [np.zeros((2, 8 * 16000), np.float32) for _ in range(2)]
        emissions = [np.full((400, 10), -10., np.float32) for _ in range(2)]
        words = [list("abcde"), ["eeeee"], list("abcde"), list("abcde")]
        shifts = [0., 1.]
        curves = [[dict(src_st=0., src_en=8., dt=dt, dt_curve=[])] for dt in (1., -1.)]
        tids = {i: [1, 2, 3, 4, 5] for i in range(4)}
        tids[1] = [3] * 5
        tracks = []
        for n, shift in enumerate(shifts):
            times = [(0.1, .6), (2.3, 2.5) if n == 0 else (.9, 1.1), (3.1, 3.7),
                     (4., 5. if n == 0 else 5.8)]
            track = {}
            for i, (st, en) in enumerate(times):
                edges = np.linspace(st, en, len(words[i]) + 1) + shift
                if i == 3 and n:
                    edges[1:3] = [5.22, 5.4]
                track[i] = [dict(token=w, original_start=edges[k], original_end=edges[k+1],
                                 score=-3.5 if i == 3 and n else -1., line_index=i)
                            for k, w in enumerate(words[i])]
            tracks.append(track)
        for start, end in [(2., 2.8), (4., 5.)]:
            a, b = round(start*16000), round(end*16000)
            sound = rng.normal(0, .04, (2, b-a)).astype(np.float32)
            waves[0][:, a:b] = sound
            waves[1][:, a+16042:b+16042] = sound * .5
            if case == "different_tail":
                waves[1][:, b+13042:b+16042] = rng.normal(0, .02, (2, 3000))
        emissions[0][102:140, 3] = -3.8
        flags = [0] * 4
        sides = ["SHARED"] * 4
        if case == "ono":
            flags[1] = 1
        if case == "cut":
            curves[1][0]["src_st"] = 7.
            curves[0] = []
        if case == "no_wave":
            waves[0] = None
        if case == "one_side":
            sides[1] = sides[3] = "A"
        if case == "no_vowel":
            emissions[0][:, 3] = -9.
        if case == "no_pause":
            waves[0][:, :32000] = .05
        if case == "clear_tail":
            for tok in tracks[1][3]:
                tok["score"] = -1.
        if case == "cross_cut":
            curves[0][0]["src_en"] = 4.3
        if reverse:
            for seq in (tracks, curves, waves, emissions):
                seq.reverse()
        counts = ms._repair_shared_boundaries(list(range(4)), sides, tracks, curves, waves,
                                             emissions, words, tids, flags)
        return (counts[::-1], tracks[::-1]) if reverse else (counts, tracks)

    def test_recover_onset_and_shorter_tail_preserving_aligned_prefix(self):
        for rev in (False, True):
            counts, (a, b) = self.run_case(reverse=rev)
            self.assertEqual(counts, (1, 2))
            for track, start in ((a, 2.), (b, 3.)):
                self.assertAlmostEqual(track[1][0]["original_start"], start)
                self.assertAlmostEqual(track[1][0]["original_end"], start + .8)
            self.assertAlmostEqual(b[3][0]["original_end"], 5.22)
            self.assertAlmostEqual(b[3][-1]["original_end"], 6.)
            self.assertEqual([t["token"] for t in b[3]], list("abcde"))

    def test_require_waveform_support_throughout_both_utterances(self):
        for case in ("different_tail", "cut", "no_wave", "one_side"):
            with self.subTest(case=case):
                counts, (a, b) = self.run_case(case)
                self.assertEqual(counts, (0, 0))
                self.assertAlmostEqual(a[1][0]["original_start"], 2.3)
                self.assertAlmostEqual(b[1][0]["original_start"], 1.9)
                self.assertAlmostEqual(b[3][-1]["original_end"], 6.8)

    def test_vowel_requires_semantic_line_pause_and_sustained_phone(self):
        for case in ("ono", "no_pause", "no_vowel"):
            with self.subTest(case=case):
                self.assertEqual(self.run_case(case)[0], (0, 1))

    def test_keep_clear_or_cross_cut_tail(self):
        for case in ("clear_tail", "cross_cut"):
            with self.subTest(case=case):
                self.assertEqual(self.run_case(case)[0], (1, 1))


class SharedOnoTests(unittest.TestCase):
    def recover(self, case="", swap=False):
        groups = {"one": [0, 2, 3], "two": [1]}
        sides = {s: ["SHARED"] * len(indices) for s, indices in groups.items()}
        words = [["ka"], ["eeeee"], ["aaaa", "n"], ["hi"]]
        ids = {0: [4, 1], 1: [2] * 5, 2: [1] * 4 + [3], 3: [5, 6]}
        waves = [np.zeros((2, 80000), np.float32) for _ in range(2)]
        emissions = [np.full((250, 8), -10., np.float32) for _ in range(2)]
        tracks, curves = [], {}
        rng = np.random.default_rng(151)
        sound = rng.normal(0., .04, (2, 16000))
        for n, side in enumerate("AB"):
            shift = n * .1
            start = 32000 + n * 1600
            waves[n][:, start:start+16000] = sound
            emission = emissions[n]
            emission[100+n*5:144+n*5, 1] = -3.
            emission[144+n*5:149+n*5, 3] = -3.
            def item(w, st, en, skipped=False):
                return dict(token=w, original_start=st + shift, original_end=en + shift,
                            score=-3. if w in ("aaaa", "n") else -1., skipped=skipped)
            overlap = n == 1 or case == "both"
            tracks.append({"one": {0: [item("ka", .2, 1.)],
                                   2: [item("aaaa", 2.4, 2.88, not n), item("n", 2.88, 2.98, not n)],
                                   3: [item("hi", 3.35, 4.)]},
                           "two": {1: [item("eeeee", 2.2, 3.) if overlap else item("eeeee", .7, 1.5)]}})
            curves["one", side] = [dict(src_st=0., src_en=5., dt=.1 - 2*shift, dt_curve=[])]
            curves["two", side] = [dict(src_st=0., src_en=5., dt=(1.6 if not n else -1.6), dt_curve=[])]
        if case == "silent":
            waves[0].fill(0)
        if case == "different":
            waves[0][:] = rng.normal(0., .04, waves[0].shape)
        if case == "no_nasal":
            emissions[0][:, 3] = -10.
        if case == "different_vowel":
            emissions[0][:, 1] = -10.
        if case == "cut":
            curves["one", "A"][0]["src_en"] = 2.6
        if case == "away":
            sides["one"][1] = "A"
        if case == "collision":
            tracks[0]["one"][3][0]["original_start"] = 2.65
        if case == "missing_peer":
            tracks[0]["two"][1][0]["skipped"] = True
        if case == "same_offset":
            tracks[1]["two"][1][0].update(original_start=2.96, original_end=3.3)
            tracks[0]["two"][1][0].update(original_start=3.02, original_end=3.36)
        if case == "bad_clock":
            curves["one", "A"][0]["dt"] = .5
        if case == "wrong_shape":
            words[2] = ["ka", "n"]
        if swap:
            waves.reverse()
            emissions.reverse()
            tracks.reverse()
            curves = {(s, "AB"[1-"AB".index(side)]): c for (s, side), c in curves.items()}
        count = ms._recover_shared_ono(groups, sides, tracks, curves, waves, emissions, words,
                                       ids, [0, 0, 1, 0])
        return count, tracks[::-1] if swap else tracks

    def test_recover_only_with_both_views(self):
        for swap in (False, True):
            count, tracks = self.recover(swap=swap)
            self.assertEqual(count, 1)
            for n, track in enumerate(tracks):
                line = track["one"][2]
                self.assertEqual([t["token"] for t in line], ["aaaa", "n"])
                self.assertTrue(all(t["stage"] == "shared_ono_waveform" for t in line))
                self.assertAlmostEqual(line[0]["original_start"], 2. + .1*n)
                self.assertAlmostEqual(line[1]["original_end"], 2.98 + .1*n)

    def test_leave_unconfirmed_ono_untouched(self):
        for case in ("both", "silent", "different", "no_nasal", "different_vowel", "cut", "away",
                     "collision", "missing_peer", "same_offset", "bad_clock", "wrong_shape"):
            with self.subTest(case=case):
                count, tracks = self.recover(case)
                self.assertEqual(count, 0)
                self.assertTrue(tracks[0]["one"][2][0]["skipped"])
                self.assertNotIn("stage", tracks[1]["one"][2][0])

    def test_overlap_filter_requires_verification_for_each_token(self):
        from fa_asmr.aligners.multispeaker_post import post_process_and_merge_streams
        from fa_asmr.text.clause import F

        for verified in (0, 1, 2):
            with self.subTest(verified=verified):
                rl, ar, mapping = [], [], {}
                for sp, word, pron, start, end in (
                    ("one", "あぁ～", "aaaa", 2., 2.85), ("one", "ん", "n", 2.85, 2.98),
                    ("one", "、", "", 0., 0.), ("one", "待って", "matte", 3.2, 4.),
                    ("one", "\n", "", 0., 0.), ("two", "えー", "eeeee", 2.1, 3.1),
                    ("two", "\n", "", 0., 0.),
                ):
                    item = {"orig": word, "pron": pron, "type": 3 if pron else 0, F.SPK: (sp,)}
                    if pron:
                        mapping[len(ar)] = len(rl)
                        item.update(start=ms._format_time(start), end=ms._format_time(end))
                        ar.append(dict(original_start=start, original_end=end, score=-3.,
                                       stage="shared_ono_waveform" if len(ar) < verified else "global_ctc"))
                    rl.append(item)
                _, independent = post_process_and_merge_streams(
                    rl, ar, mapping, [[0, 1], [2]], True, False, False, 20, 1.5, 40, 2.5,
                    return_independent_rl=True)
                text = "".join(t["orig"] for t in independent if not t.get(F.ONO_DROPPED))
                self.assertIn("待って", text)
                self.assertIn("えー", text)
                self.assertEqual("あぁ～ん" in text, verified == 2)


class SegmentBoundaryTests(unittest.TestCase):
    def test_synced_clause_breaks_exclusion_cluster(self):
        for side in ("A", "B"):
            source = {i: tokens(i, t) for i, t in enumerate([1, 2, 20, 40, 41])}
            target = {i: source[i] if i == 2 else [] for i in source}
            cuts = ms._detect_unilateral_unsynced_clauses(
                list(source), target, source, side,
                [dict(A_st=10, A_en=30, B_st=10, B_en=30, dt_AB=0)],
                [list("abcd")] * 5, [0] * 5)
            self.assertEqual(cuts, [])

    def test_peak_gate_respects_decode_gap(self):
        em = np.zeros((5000, 5), np.float32)
        ctx = dict(tokenizer_dict=dict(a=1, b=2, c=3, d=4), blank=0)
        for gap, z, keep in [(45., 1.99, True), (46., 1.99, False), (80., 2.01, True)]:
            with self.subTest(gap=gap, z=z), patch.object(
                ms, "batch_utterance_local_dt_z_fft", return_value=[4., z]
            ), patch.object(ms, "slice_ctc_verify_clause", return_value={"matched": False}):
                result, _ = ms.project_away_speaker_utterance_hmm(
                    [0, 1], {0: tokens(0, 5.), 1: tokens(1, 5.4 + gap)},
                    [dict(src_st=1., src_en=98., dt=0., dt_curve=[])],
                    em, em, [], [], 0, ctx, [em], em, None, None, None, None, None, None,
                    [list("abcd")] * 2, [0, 0], ["ありがとう"] * 2,
                    {0: [1, 2, 3, 4], 1: [1, 2, 3, 4]}, [0, 1])
                self.assertEqual(not ms._clause_summary(result[1])["skipped"], keep)


class VersionPairingTests(unittest.TestCase):
    def test_nested_concentrated_mix_is_not_a_duplicate_of_the_main_track(self):
        files = ["声_A.wav", "声_B.wav", "声.txt", "集中版/声_A.wav", "集中版/声_B.wav"]
        pairs, rest = auto_pair_files(files, "multi_persp")
        self.assertEqual(len(pairs), 1)
        self.assertEqual(Path(pairs[0]["audio"]).parent, Path.cwd())
        self.assertEqual(Path(pairs[0]["audio_b"]).parent, Path.cwd())
        self.assertEqual(len(rest), 2)

    def test_duplicate_scripts_do_not_win_by_input_order(self):
        files = ["声_A.wav", "声_B.wav", "原稿/声.txt", "修订/声.txt"]
        pairs, rest = auto_pair_files(files, "multi_persp")
        self.assertEqual((pairs, len(rest)), ([], 4))

    def test_numbered_titles_do_not_collapse_into_one_group(self):
        files = ["01_甲.txt", "01_乙.txt", "01_甲_A.wav", "01_甲_B.wav", "01_乙_A.wav", "01_乙_B.wav"]
        pairs, rest = auto_pair_files(files, "multi_persp")
        self.assertEqual((len(pairs), rest), (2, []))
        for p in pairs:
            self.assertEqual(Path(p["audio"]).stem, p["name"] + "_A")
            self.assertEqual(Path(p["audio_b"]).stem, p["name"] + "_B")

    def test_short_script_uses_unique_track_number_not_title_similarity(self):
        files = ["track2.txt", "track1.txt", "track3.txt",
                 "音轨2「很长很长的第二话标题」【主人公視点】.flac",
                 "音轨2「很长很长的第二话标题」【友人視点】.flac",
                 "track1-1「第一话的长标题」【主角视角】.flac",
                 "track1-2「第一话的长标题」【友人视角】.flac",
                 "track30_A.wav", "track30_B.wav"]
        pairs, rest = auto_pair_files(files, "multi_persp")
        self.assertEqual({p["name"] for p in pairs}, {"track1", "track2"})
        self.assertEqual(len(rest), 3)
        for pair in pairs:
            self.assertIsNotNone(pair["audio_b"])
            self.assertIn(pair["name"][-1], Path(pair["audio"]).name)

    def test_no_track_number_guess_when_two_titles_share_the_number(self):
        files = ["track1.txt"] + [f"音轨1「{name}」_{side}.wav"
                                  for name in ("短", "第二个更长的标题") for side in "AB"]
        pairs, rest = auto_pair_files(files, "multi_persp")
        self.assertEqual((pairs, len(rest)), ([], 5))

    def test_normal_views_win_regardless_of_order(self):
        for suffixes in [
            ["（主人公视角）", "（同伴视角）", "（主人公_专注收听Ver）", "（同伴_专注收听Ver）"],
            ["_主人公視点", "_夫視点", "_主人公視点_集中Ver"],
            ["‗主角視角", "_男教練視角", "‗主角視角‗集中版", "_男教練視角_集中版"],
            ["【主人公視點】", "【同伴視點】"],
        ]:
            files = ["Track4" + s + ".flac" for s in suffixes]
            self.assertTrue(_looks_like_multi_persp_batch(files))
            for perm in itertools.permutations(files):
                pairs, rest = auto_pair_files(list(perm) + ["Track4.txt"], "multi_persp")
                self.assertEqual(len(pairs), 1)
                self.assertEqual([Path(pairs[0][k]).name for k in ("audio", "audio_b")], files[:2])
                self.assertEqual(len(rest), len(files) - 2)

    def test_same_view_and_variant_do_not_make_two_views(self):
        files = ["声_主人公視点.wav", "声_主人公視点_集中Ver.wav"]
        self.assertFalse(_looks_like_multi_persp_batch(files))
        pairs, rest = auto_pair_files(files + ["声.txt"], "multi_persp")
        self.assertFalse(pairs[0].get("audio_b"))
        self.assertEqual(len(rest), 1)

    def test_conflicting_versions_are_left_unmatched(self):
        files = ["声_主人公視点.wav", "声_主人公視点.flac", "声_夫視点.wav"]
        pairs, rest = auto_pair_files(files + ["声.txt"], "multi_persp")
        self.assertEqual(pairs, [])
        self.assertEqual(len(rest), 4)
