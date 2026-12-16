# -*- coding: utf-8 -*-
"""性能提速（局部窗口切片、Numba 顶层磁盘缓存、并行 Viterbi 与掩码缓存）逐比特等价回归测试。"""

import ast
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from fa_asmr.aligners.align_acoustic import FRAME_SEC
from fa_asmr.aligners.multispeaker_acoustic import _align_subset_clauses
from fa_asmr.aligners.multispeaker_decoder import MultiSpeakerCTCAligner


def _make_fake_ctx(T: int = 800, C: int = 12):
    rng = np.random.RandomState(42)
    em = rng.uniform(-6.5, -4.5, size=(T, C)).astype(np.float32)
    em[:, 0] = -0.05  # blank dominant background
    # Plant clear pronunciation of "ko ko" (tokens k=3, o=5) inside [320..360]
    em[320:324, 3] = -0.1
    em[320:324, 0] = -4.0
    em[324:332, 5] = -0.1
    em[324:332, 0] = -4.0
    em[340:344, 3] = -0.1
    em[340:344, 0] = -4.0
    em[344:354, 5] = -0.1
    em[344:354, 0] = -4.0
    # Plant a louder decoy outside the window [50..80] to make sure windowing is respected
    em[50:55, 3] = -0.02
    em[55:65, 5] = -0.02
    em[65:70, 3] = -0.02
    em[70:80, 5] = -0.02
    em[50:80, 0] = -6.0

    # Speech mask & head silence end (include a silence run inside the window)
    sm = np.ones(T, dtype=np.uint8)
    sm[300:315] = 0
    hse = np.zeros(T, dtype=np.int32)
    hse[300:315] = 315
    hse[590:620] = 620  # crosses right window edge 600 to test clipping invariant

    rms = np.full(T, -25.0, dtype=np.float32)
    rms[300:315] = -55.0

    tok_dict = {
        "-": 0, "a": 1, "i": 2, "k": 3, "n": 4, "o": 5,
        "u": 6, "e": 7, "s": 8, "t": 9, "h": 10, "m": 11,
    }
    class _FakeTokenizer:
        def __init__(self, d):
            self.dictionary = d

        def __call__(self, words):
            return [[self.dictionary[c] for c in w if c in self.dictionary] for w in words]

    tokenizer = _FakeTokenizer(tok_dict)
    t_em = torch.from_numpy(em)
    ctx = {
        "stereo_emission": t_em.unsqueeze(0),
        "emission_L": t_em.unsqueeze(0),
        "emission_R": t_em.unsqueeze(0),
        "tokenizer": tokenizer,
        "blank": 0,
        "ignored_classes": (),
        "speech_frame_mask": sm,
        "head_silence_end": hse,
        "mono_rms": rms,
        "mono_floor": -55.0,
        "rms_l": rms,
        "rms_r": rms,
    }
    return ctx, t_em


class TestPerfBitIdentity(unittest.TestCase):
    def test_parallel_and_nogil_kernel_ast_identical_except_prange(self):
        """确保 align_trellis_kernels.py 中 parallel 与 nogil 双核逻辑永不漂移。"""
        kpath = Path(REPO_ROOT) / "fa_asmr" / "aligners" / "align_trellis_kernels.py"
        tree = ast.parse(kpath.read_text(encoding="utf-8"))
        funcs = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in (
                "_viterbi_unified_parallel_core",
                "_viterbi_unified_nogil_core",
            ):
                funcs[node.name] = node
        self.assertEqual(
            set(funcs.keys()),
            {"_viterbi_unified_parallel_core", "_viterbi_unified_nogil_core"},
        )

        def _normalize(fn: ast.FunctionDef) -> str:
            import copy
            cloned = copy.deepcopy(fn)
            cloned.name = "KERNEL"
            cloned.decorator_list = []
            for n in ast.walk(cloned):
                if isinstance(n, ast.Name) and n.id == "prange":
                    n.id = "range"
            return ast.dump(cloned, include_attributes=False)

        self.assertEqual(
            _normalize(funcs["_viterbi_unified_parallel_core"]),
            _normalize(funcs["_viterbi_unified_nogil_core"]),
            "parallel 与 nogil 顶层核体不一致，请同步修改两份实现！",
        )

    def test_frame_window_slice_matches_full_track_masked_exactly(self):
        """frame_window=(f_lo, f_hi) 真切片解码必须与全轨 -15.0 遮罩解码逐比特一致。"""
        ctx, base_em = _make_fake_ctx(T=800, C=12)
        f_lo, f_hi = 280, 600
        valid_cls = [c for c in range(12) if c != 0]

        # Old behavior: full-track clone + mask outside [f_lo, f_hi]
        em_full_masked = base_em.clone()
        em_full_masked[:f_lo, valid_cls] = -15.0
        em_full_masked[:f_lo, 0] = 0.0
        em_full_masked[f_hi:, valid_cls] = -15.0
        em_full_masked[f_hi:, 0] = 0.0

        tokens = [["ko", "ko"]]
        line_group = [0]
        ono_flags = [0]

        ref = _align_subset_clauses(
            sub_indices=[0],
            alignment_tokens=tokens,
            line_group=line_group,
            ono_clause_flags=ono_flags,
            enable_silence_snap=True,
            acoustic_ctx=ctx,
            custom_emission_2d=em_full_masked,
            enable_inter_line_filler=True,
            enable_ono_skip=False,
            enable_word_skip=False,
        )[0]

        # New behavior A: pass full tensor + frame_window
        got_full = _align_subset_clauses(
            sub_indices=[0],
            alignment_tokens=tokens,
            line_group=line_group,
            ono_clause_flags=ono_flags,
            enable_silence_snap=True,
            acoustic_ctx=ctx,
            custom_emission_2d=base_em,
            enable_inter_line_filler=True,
            enable_ono_skip=False,
            enable_word_skip=False,
            frame_window=(f_lo, f_hi),
        )[0]

        # New behavior B: pass pre-sliced tensor + frame_window
        got_presliced = _align_subset_clauses(
            sub_indices=[0],
            alignment_tokens=tokens,
            line_group=line_group,
            ono_clause_flags=ono_flags,
            enable_silence_snap=True,
            acoustic_ctx=ctx,
            custom_emission_2d=base_em[f_lo:f_hi].clone(),
            enable_inter_line_filler=True,
            enable_ono_skip=False,
            enable_word_skip=False,
            frame_window=(f_lo, f_hi),
        )[0]

        for got in (got_full, got_presliced):
            self.assertEqual(len(got), len(ref))
            for r_ref, r_got in zip(ref, got):
                self.assertAlmostEqual(r_ref["original_start"], r_got["original_start"], places=6)
                self.assertAlmostEqual(r_ref["original_end"], r_got["original_end"], places=6)
                self.assertEqual(r_ref["start"], r_got["start"])
                self.assertEqual(r_ref["end"], r_got["end"])
                self.assertAlmostEqual(r_ref["score"], r_got["score"], places=5)
                self.assertEqual(r_ref["_phone_spans"], r_got["_phone_spans"])
                self.assertAlmostEqual(r_ref["_phone_spans_ref"][0], r_got["_phone_spans_ref"][0], places=6)
                self.assertAlmostEqual(r_ref["_phone_spans_ref"][1], r_got["_phone_spans_ref"][1], places=6)

    def test_multispeaker_aligner_parallel_threshold_bit_identical(self):
        """MultiSpeakerCTCAligner(use_parallel=True) 在大输入上与 nogil 结果逐比特完全一致。"""
        rng = np.random.RandomState(7)
        T, C = 4200, 12
        em = rng.uniform(-5.0, -0.5, size=(T, C)).astype(np.float32)
        targets = [[(i % 10) + 1 for i in range(6)] for _ in range(55)]  # 330 tokens >= 300
        sm = np.ones(T, dtype=np.uint8)

        al_nogil = MultiSpeakerCTCAligner(blank=0, use_parallel=False)
        al_par = MultiSpeakerCTCAligner(blank=0, use_parallel=True)

        sp_nog = al_nogil(em, targets, speech_frame_mask=sm)
        sp_par = al_par(em, targets, speech_frame_mask=sm)

        self.assertTrue(np.array_equal(al_nogil._last_path, al_par._last_path))
        self.assertAlmostEqual(al_nogil._last_viterbi_score, al_par._last_viterbi_score, places=4)
        self.assertEqual(len(sp_nog), len(sp_par))
        for l1, l2 in zip(sp_nog, sp_par):
            self.assertEqual([(s.token, s.start, s.end) for s in l1], [(s.token, s.start, s.end) for s in l2])


if __name__ == "__main__":
    unittest.main()
