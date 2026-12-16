# -*- coding: utf-8 -*-
"""Step 4 单元测试：CTC 多读音并行分支（DAG Viterbi + 多音字词表 + 覆写尊重）。"""
from __future__ import annotations

import unittest
import numpy as np

from fa_asmr.aligners.align_trellis import ConstrainedCTCAligner
from fa_asmr.aligners.multispeaker_decoder import MultiSpeakerCTCAligner
from fa_asmr.aligners.polyphone_lexicon import (
    build_flat_alt_branches,
    extract_clause_alt_prons,
    lookup_polyphone_alt,
)


def _make_emission(frame_plan, num_classes=12, hi=-0.05, lo=-8.0):
    """按 [(class_id, n_frames), ...] 构造合成 log-prob 发射矩阵。"""
    total = sum(n for _, n in frame_plan)
    em = np.full((total, num_classes), lo, dtype=np.float32)
    t = 0
    for cid, n in frame_plan:
        em[t : t + n, cid] = hi
        t += n
    return em


class _FakeTokenizer:
    dictionary = {
        "-": 0,
        "a": 1, "i": 2, "e": 3, "n": 4, "o": 5, "u": 6,
        "t": 7, "s": 8, "r": 9, "m": 10, "k": 11, "d": 12,
        "h": 13, "y": 14, "w": 15,
    }

    def __call__(self, batch):
        return [[self.dictionary[c] for c in seq if c in self.dictionary] for seq in batch]


class TestPolyphoneBranches(unittest.TestCase):
    def test_baseline_bit_identical_without_alt_branches(self):
        """未传入 alt_branches 时，ConstrainedCTCAligner 与 MultiSpeakerCTCAligner 行为完全一致。"""
        em = _make_emission([(0, 4), (1, 4), (2, 4), (0, 3), (3, 4), (4, 4), (0, 4)], num_classes=10)
        targets = [[1, 2], [3, 4]]

        a1 = ConstrainedCTCAligner(blank=0, intra_blank_penalty=0.10, subclause_blank_penalty=0.0)
        s_none = a1(em, targets, alt_branches=None)
        p_none = a1._last_path.copy()
        sc_none = a1._last_viterbi_score

        s_empty = a1(em, targets, alt_branches=[])
        np.testing.assert_array_equal(p_none, a1._last_path)
        self.assertAlmostEqual(sc_none, a1._last_viterbi_score, places=5)
        self.assertEqual([(x.start, x.end) for x in s_none[0]], [(x.start, x.end) for x in s_empty[0]])
        self.assertEqual([(x.start, x.end) for x in s_none[1]], [(x.start, x.end) for x in s_empty[1]])

    def test_longer_alt_branch_wins_when_audio_speaks_alt(self):
        """主读音 す=[8,6] 被错标，音频实际念 こす=[11,5,8,6]：DAG 应切到备选并准确映射后续帧。"""
        # 目标句: prefix=[1] + word(主=[8,6], 备=[11,5,8,6]) + suffix=[7,3]
        em_kosu = _make_emission([
            (0, 3),
            (1, 4),           # prefix 'a' at [3, 7)
            (11, 4), (5, 4), (8, 4), (6, 4),  # 'kosu' at [7, 23)
            (7, 4), (3, 4),   # suffix 'te' at [23, 31)
            (0, 3),
        ], num_classes=16)
        targets = [[1, 8, 6, 7, 3]]
        alts = [{
            "tok_start": 1, "tok_end": 3, "alt_ids": [11, 5, 8, 6],
            "penalty": 0.35, "clause_idx": 0, "surface": "擦", "primary": "す", "alt": "こす",
        }]

        aligner = ConstrainedCTCAligner(blank=0, intra_blank_penalty=0.10, subclause_blank_penalty=0.0)
        spans = aligner(em_kosu, targets, alt_branches=alts)[0]

        # 备选分支应胜出
        self.assertEqual(len(aligner._last_chosen_alts), 1)
        self.assertEqual(aligner._last_chosen_alts[0]["alt"], "こす")
        # 备选词覆盖 [7, 23)，且后续 suffix 't','e' 绝不能因 np.sort 发生帧偏移！
        self.assertEqual(spans[0].start, 3)
        self.assertEqual(spans[0].end, 7)
        self.assertEqual(spans[1].start, 7)
        self.assertEqual(spans[2].end, 23)
        self.assertGreater(spans[1].score, -0.5)
        self.assertEqual(spans[3].start, 23)
        self.assertEqual(spans[3].end, 27)
        self.assertEqual(spans[4].start, 27)
        self.assertEqual(spans[4].end, 31)

        # 反例：若音频真的念 す=[8,6]，应保留主读音
        em_su = _make_emission([
            (0, 3), (1, 4), (8, 4), (6, 4), (7, 4), (3, 4), (0, 3)
        ], num_classes=16)
        spans_su = aligner(em_su, targets, alt_branches=alts)[0]
        self.assertEqual(len(aligner._last_chosen_alts), 0)
        self.assertEqual(spans_su[1].start, 7)
        self.assertEqual(spans_su[2].end, 15)
        self.assertEqual(spans_su[3].start, 15)

    def test_shorter_alt_clear_switch_vs_whispered_guard(self):
        """较短备选（如 わたし→あたし）：清晰念 あたし 时切换，低置信耳语 わたし 时不靠 blank 偷跑。"""
        # 主: w a t a s h i = [15, 1, 7, 1, 8, 13, 2] (7)
        # 备:   a t a s h i = [    1, 7, 1, 8, 13, 2] (6)
        # shorter_alt_guard -> eff_pen = 0.60 + 1.50 = 2.10
        targets = [[15, 1, 7, 1, 8, 13, 2]]
        alts = [{
            "tok_start": 0, "tok_end": 7, "alt_ids": [1, 7, 1, 8, 13, 2],
            "penalty": 2.10, "clause_idx": 0, "surface": "私", "primary": "わたし", "alt": "あたし",
        }]
        aligner = MultiSpeakerCTCAligner(blank=0, intra_blank_penalty=0.10, subclause_blank_penalty=0.0)

        # Case A: 音频清晰念 あたし（完全没有 w=15）
        em_atashi = _make_emission([
            (0, 3), (1, 4), (7, 4), (1, 4), (8, 4), (13, 4), (2, 4), (0, 3)
        ], num_classes=16)
        spans_a = aligner(em_atashi, targets, alt_branches=alts)[0]
        self.assertEqual(len(aligner._last_chosen_alts), 1)
        self.assertEqual(spans_a[0].start, 3)
        self.assertEqual(spans_a[-1].end, 27)
        self.assertGreater(spans_a[0].score, -0.5)

        # Case B: 低音量耳语 わたし（w 帧上 blank=-0.4, w=-1.4；差仅 1.0 < 2.10 守卫）
        em_whisper = _make_emission([
            (0, 3), (15, 1), (1, 4), (7, 4), (1, 4), (8, 4), (13, 4), (2, 4), (0, 3)
        ], num_classes=16)
        em_whisper[3, 0] = -0.4
        em_whisper[3, 15] = -1.4
        aligner(em_whisper, targets, alt_branches=alts)
        self.assertEqual(len(aligner._last_chosen_alts), 0)

    def test_branch_at_frame0_and_track_end_and_adjacent_branches(self):
        """测试句首第0帧起跳、全轨最末词结尾（无尾随 blank）、以及相邻双分支。"""
        # 相邻双分支: word1(主=[12,3] で, 备=[12,1] だ) + word2(主=[7,5] と, 备=[14,1] や)
        em = _make_emission([
            (12, 4), (1, 4),  # だ from frame 0!
            (0, 2),           # 2-frame blank between adjacent branches
            (14, 4), (1, 4),  # や ending at very last frame (no trailing blank)!
        ], num_classes=16)
        targets = [[12, 3, 7, 5]]
        alts = [
            {"tok_start": 0, "tok_end": 2, "alt_ids": [12, 1], "penalty": 0.4, "clause_idx": 0, "surface": "出", "primary": "で", "alt": "だ"},
            {"tok_start": 2, "tok_end": 4, "alt_ids": [14, 1], "penalty": 0.4, "clause_idx": 0, "surface": "止", "primary": "と", "alt": "や"},
        ]
        aligner = ConstrainedCTCAligner(blank=0, intra_blank_penalty=0.0, subclause_blank_penalty=0.0)
        spans = aligner(em, targets, alt_branches=alts)[0]
        self.assertEqual(len(aligner._last_chosen_alts), 2)
        self.assertEqual(spans[0].start, 0)
        self.assertEqual(spans[1].end, 8)
        self.assertEqual(spans[2].start, 10)
        self.assertEqual(spans[3].end, 18)

    def test_lexicon_context_guards_and_ruby_map_respect(self):
        """验证上下文守卫（擦る/出そう/止めて/良い）与 --ruby-map 覆写豁免。"""
        self.assertEqual(lookup_polyphone_alt("擦", "す", "っ")[0], "こす")
        self.assertIsNone(lookup_polyphone_alt("擦", "す", "か"))  # 非动词接续不触发
        self.assertEqual(lookup_polyphone_alt("出", "で", "そ")[0], "だ")
        self.assertIsNone(lookup_polyphone_alt("出", "で", "る"))  # 出る 无歧义
        self.assertEqual(lookup_polyphone_alt("止", "と", "め")[0], "や")
        self.assertIsNone(lookup_polyphone_alt("止", "と", "ま"))  # 止まる 无歧义
        self.assertEqual(lookup_polyphone_alt("良", "よ", "い")[0], "い")
        self.assertIsNone(lookup_polyphone_alt("良", "よ", "く"))  # 良く 无歧义
        self.assertEqual(lookup_polyphone_alt("方", "ほー", "が")[0], "かた")

        from fa_asmr.text import haruraw2norm as hn
        # 构造模拟 result_list: 「{私|わたし}の{擦|す}って」
        toks = hn.process_haruhi_line("{私|わたし}の{擦|す}って", "jaen", 0, 1)
        rl = toks + [{"orig": "\n", "type": 0, "pron": ""}]
        align_toks = [[t["pron"] for t in toks if t.get("pron")]]
        tok_map = {}
        fi = 0
        for idx, it in enumerate(toks):
            if it.get("pron"):
                tok_map[fi] = idx
                fi += 1

        # 无 ruby_map：私 与 擦 都生成备选分支
        alts = extract_clause_alt_prons(rl, tok_map, align_toks, hn)
        surfaces = [b["surface"] for b in alts[0]]
        self.assertEqual(surfaces, ["私", "擦"])

        # 有 ruby_map 全局覆写 私：仅 擦 生成备选分支，尊重用户对 私 的显式指定
        alts_ov = extract_clause_alt_prons(
            rl, tok_map, align_toks, hn,
            ruby_map={"global": {"私": "わたし"}},
        )
        self.assertEqual([b["surface"] for b in alts_ov[0]], ["擦"])

        # build_flat_alt_branches 验证 collapsed_run_len 与 shorter_alt_guard
        fake_tok = _FakeTokenizer()
        lines_info = [{
            "orig_idx": [0, 1, 2, 3, 4],
            "token_id_ranges": [(0, 2), (2, 4), (4, 7), (7, 9), (9, 11)],
        }]
        # targets: watashi(7) + no(2) + su(2)
        targets = [[15, 1, 7, 1, 8, 13, 2, 4, 5, 8, 6]]
        flat_br = build_flat_alt_branches(
            lines_info=lines_info,
            targets=targets,
            clause_alt_prons=[[
                {"tok_start": 0, "tok_end": 3, "alt_tokens": ["a", "ta", "shi"], "penalty": 0.60, "surface": "私", "primary": "わたし", "alt": "あたし"},
                {"tok_start": 4, "tok_end": 5, "alt_tokens": ["ko", "su"], "penalty": 0.35, "surface": "擦", "primary": "す", "alt": "こす"},
            ]],
            tokenizer=fake_tok,
            blank=0,
            shorter_alt_guard=1.50,
        )
        self.assertEqual(len(flat_br), 2)
        # 私: 7 -> 6 (短 1 个音素) => 0.60 + 1.50 = 2.10
        self.assertAlmostEqual(flat_br[0]["penalty"], 2.10, places=5)
        # 擦: 2 -> 4 (更长，不加 guard) => 0.35
        self.assertAlmostEqual(flat_br[1]["penalty"], 0.35, places=5)

    def test_dual_alt_branches_for_hou_alias_vs_kata(self):
        """验证 {方|ほー} 同跨度双备选（紧凑 ほ 别名 + かた）：快读 ほう 不误切 かた，真读 かた 准确切换。"""
        # 主: h o o o o o = [13, 5, 5, 5, 5, 5] (强制至少 10 帧)
        # 备1(别名): h o = [13, 5], pen=0.0, is_alias=True
        # 备2(语义): k a t a = [11, 1, 7, 1], pen=6.0
        targets = [[4, 5, 13, 5, 5, 5, 5, 5, 10, 5]]  # no + hooooo + mo
        alts = [
            {"tok_start": 2, "tok_end": 8, "alt_ids": [13, 5], "penalty": 0.0, "clause_idx": 0, "surface": "方", "primary": "ほー", "alt": "ほ", "is_alias": True},
            {"tok_start": 2, "tok_end": 8, "alt_ids": [11, 1, 7, 1], "penalty": 6.0, "clause_idx": 0, "surface": "方", "primary": "ほー", "alt": "かた", "is_alias": False},
        ]
        aligner = MultiSpeakerCTCAligner(blank=0, intra_blank_penalty=0.10, subclause_blank_penalty=0.0)

        # Case A: 语速较快的真实「のほうも」（仅 5 帧 h+o，装不下 10 帧 hooooo）
        em_fast_hou = _make_emission([
            (0, 2), (4, 3), (5, 3), (13, 2), (5, 3), (10, 3), (5, 3), (0, 2)
        ], num_classes=16)
        spans_h = aligner(em_fast_hou, targets, alt_branches=alts)[0]
        # 应走 ほ 别名而非误切 かた（且别名不计入语义切读告警列表）
        self.assertEqual(len(aligner._last_chosen_alts), 0)
        self.assertEqual(spans_h[2].start, 8)
        self.assertEqual(spans_h[7].end, 13)
        self.assertEqual(spans_h[8].start, 13)

        # Case B: 真实念「のかたも」
        em_kata = _make_emission([
            (0, 2), (4, 3), (5, 3), (11, 3), (1, 3), (7, 3), (1, 3), (10, 3), (5, 3), (0, 2)
        ], num_classes=16)
        spans_k = aligner(em_kata, targets, alt_branches=alts)[0]
        self.assertEqual(len(aligner._last_chosen_alts), 1)
        self.assertEqual(aligner._last_chosen_alts[0]["alt"], "かた")
        self.assertEqual(spans_k[2].start, 8)
        self.assertEqual(spans_k[7].end, 20)
        self.assertEqual(spans_k[8].start, 20)

    def test_parallel_kernel_safe_with_empty_optional_arrays(self):
        """回归保护：parallel=True 内核在传入默认空可选数组（head_silence/n_pure/filler）时绝不越界崩溃，且与 nogil 结果一致。"""
        from fa_asmr.aligners.align_trellis import _viterbi_unified_parallel, _viterbi_unified_nogil
        T, L, C = 1200, 120, 16
        em = np.full((T, C), -3.0, dtype=np.float32)
        em[:, 0] = -0.2
        toks = np.array([(i % 5) + 1 for i in range(L)], dtype=np.int32)
        for i in range(L):
            em[i * 9 + 2 : i * 9 + 5, toks[i]] = -0.05
        bc = np.zeros(L + 1, dtype=np.float32)
        sm = np.ones(T, dtype=np.uint8)
        p_par, sc_par = _viterbi_unified_parallel(em, toks, bc, sm)
        p_nog, sc_nog = _viterbi_unified_nogil(em, toks, bc, sm)
        self.assertAlmostEqual(float(sc_par), float(sc_nog), places=4)
        self.assertTrue(np.array_equal(p_par, p_nog))


if __name__ == "__main__":
    unittest.main()
