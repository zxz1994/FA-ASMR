# -*- coding: utf-8 -*-
"""Mode 2 多字符发音单元左右声道评分与调度器端到端测试。"""
from __future__ import annotations

import unittest
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from fa_asmr.aligners.align_acoustic import FRAME_SEC, stereo_ctc_better_ear_log_mixture
from fa_asmr.aligners.multispeaker_acoustic import _align_clauses_with_context
from fa_asmr.aligners.multispeaker_schedule import (
    _score_clause_phoneme_lr_diff,
    align_multispeaker_or_reordered,
)


class _DummyTokenizer:
    """与 MMS-FA 词表结构一致的最小单字符词表。"""

    def __init__(self) -> None:
        chars = [
            "-", "*", "a", "i", "u", "e", "o", "n",
            "k", "s", "t", "h", "m", "y", "r", "w",
            "g", "z", "d", "b", "p", "f", "j", "c",
        ]
        self.dictionary: Dict[str, int] = {ch: idx for idx, ch in enumerate(chars)}

    def __call__(self, words: Sequence[Sequence[str]]) -> List[List[int]]:
        return [[self.dictionary[c] for c in w if c in self.dictionary] for w in words]


def _make_blank_emission(total_frames: int, n_classes: int) -> np.ndarray:
    """生成以 blank=0 主导的原始对数概率基底（经 log_softmax 归一）。"""
    logits = np.full((total_frames, n_classes), -9.0, dtype=np.float32)
    logits[:, 0] = 0.0
    return torch.log_softmax(torch.from_numpy(logits), dim=-1).numpy()


def _paint_phonemes(
    em_np: np.ndarray,
    tok_dict: Dict[str, int],
    start_f: int,
    spec: Sequence[Tuple[str, int]],
    char_logit: float = 0.0,
    blank_logit: float = -7.0,
    bg_logit: float = -9.0,
) -> int:
    """在指定帧区间绘制音素发射概率，并返回结束帧。"""
    f = int(start_f)
    n_cls = em_np.shape[1]
    for ch, dur_f in spec:
        cid = tok_dict[ch]
        block = np.full((dur_f, n_cls), bg_logit, dtype=np.float32)
        block[:, 0] = blank_logit
        block[:, cid] = char_logit
        em_np[f : f + dur_f] = torch.log_softmax(torch.from_numpy(block), dim=-1).numpy()
        f += dur_f
    return f


def _build_acoustic_ctx(
    em_L_np: np.ndarray,
    em_R_np: np.ndarray,
    tok: _DummyTokenizer,
    rms_l: np.ndarray | None = None,
    rms_r: np.ndarray | None = None,
    stereo_wav: np.ndarray | None = None,
) -> Dict[str, object]:
    total_frames = em_L_np.shape[0]
    em_L_t = torch.from_numpy(em_L_np.astype(np.float32)).unsqueeze(0)
    em_R_t = torch.from_numpy(em_R_np.astype(np.float32)).unsqueeze(0)
    stereo = stereo_ctc_better_ear_log_mixture(
        em_L_t, em_R_t, blank=0, ignored_classes=(tok.dictionary["*"],)
    )
    if rms_l is None:
        rms_l = np.full(total_frames, -20.0, dtype=np.float32)
    if rms_r is None:
        rms_r = np.full(total_frames, -20.0, dtype=np.float32)
    mono_rms = np.maximum(rms_l, rms_r)
    return {
        "emission_L": em_L_t,
        "emission_R": em_R_t,
        "stereo_emission": stereo,
        "rms_l": rms_l,
        "rms_r": rms_r,
        "mono_rms": mono_rms,
        "mono_floor": -60.0,
        "speech_frame_mask": np.ones(total_frames, dtype=np.uint8),
        "head_silence_end": np.zeros(total_frames, dtype=np.int32),
        "ignored_classes": (tok.dictionary["*"],),
        "blank": 0,
        "tokenizer": tok,
        "_stereo_wav": stereo_wav,
        "_device": "cpu",
        "_lora_path": None,
    }


def _make_dual_source_wav(total_frames: int, sr: int = 16000) -> np.ndarray:
    """构造左右耳独立低相干声源的 16kHz 立体声波形，供 _AudioSoloChecker 判定为真双声源叠声。"""
    n_samples = int(round(total_frames * FRAME_SEC * sr))
    t = np.arange(n_samples, dtype=np.float32) / float(sr)
    rng = np.random.default_rng(42)
    # 左右耳使用互不相关频谱和相位，保证 MSC 低、cres 高，且 ILD 接近 0dB
    left = (
        0.25 * np.sin(2.0 * np.pi * 310.0 * t)
        + 0.20 * np.sin(2.0 * np.pi * 770.0 * t)
        + 0.08 * rng.standard_normal(n_samples).astype(np.float32)
    )
    right = (
        0.25 * np.sin(2.0 * np.pi * 490.0 * t)
        + 0.20 * np.sin(2.0 * np.pi * 1130.0 * t)
        + 0.08 * rng.standard_normal(n_samples).astype(np.float32)
    )
    return np.stack([left, right], axis=0).astype(np.float32)


def _clause_bounds(flat: List[Dict[str, object]], line_idx: int) -> Tuple[float, float]:
    items = [r for r in flat if r.get("line_index") == line_idx and not r.get("skipped")]
    st = min(float(r["original_start"]) for r in items)
    en = max(float(r["original_end"]) for r in items)
    return st, en


class TestMultiCharPhonemeLRScoring(unittest.TestCase):
    def setUp(self) -> None:
        self.tok = _DummyTokenizer()
        self.td = self.tok.dictionary
        self.n_cls = len(self.td)
        self.ignored = (self.td["*"],)

    def test_multichar_na_ni_and_wa_ta_shi_lr_swap_symmetry(self) -> None:
        """na, ni 与 wa, ta, shi 仅左耳占优时得正分；左右耳互换后符号反转且幅度一致。"""
        for tokens, phone_spec in (
            (["na", "ni"], [("n", 4), ("a", 8), ("n", 4), ("i", 8)]),
            (["wa", "ta", "shi"], [("w", 3), ("a", 7), ("t", 3), ("a", 7), ("s", 3), ("h", 3), ("i", 8)]),
        ):
            with self.subTest(tokens=tokens):
                T = 120
                em_L = _make_blank_emission(T, self.n_cls)
                em_R = _make_blank_emission(T, self.n_cls)
                _paint_phonemes(em_L, self.td, 30, phone_spec)

                ctx_lr = _build_acoustic_ctx(em_L, em_R, self.tok)
                res_lr = _align_clauses_with_context(
                    text_tokens=[tokens],
                    line_group=[0],
                    ono_clause_flags=[0],
                    acoustic_ctx=ctx_lr,
                    enable_silence_snap=False,
                    enable_ono_skip=False,
                )
                info_lr = _score_clause_phoneme_lr_diff(
                    tokens, res_lr, em_L, em_R, self.td, blank_id=0, ignored_classes=self.ignored
                )
                self.assertTrue(info_lr["has_evidence"])
                self.assertEqual(info_lr["valid_units"], len(tokens))
                self.assertEqual(info_lr["total_units"], len(tokens))
                self.assertAlmostEqual(info_lr["coverage"], 1.0, places=6)
                self.assertGreater(info_lr["diff"], 5.0)

                # 左右耳互换
                ctx_rl = _build_acoustic_ctx(em_R, em_L, self.tok)
                res_rl = _align_clauses_with_context(
                    text_tokens=[tokens],
                    line_group=[0],
                    ono_clause_flags=[0],
                    acoustic_ctx=ctx_rl,
                    enable_silence_snap=False,
                    enable_ono_skip=False,
                )
                info_rl = _score_clause_phoneme_lr_diff(
                    tokens, res_rl, em_R, em_L, self.td, blank_id=0, ignored_classes=self.ignored
                )
                self.assertTrue(info_rl["has_evidence"])
                self.assertAlmostEqual(info_lr["diff"], -info_rl["diff"], places=5)

    def test_edge_cases_single_char_equal_ears_skipped_empty_oov(self) -> None:
        """单字符、双耳相同、全跳过、空区间、词表外符号与通配符均保持安全且可区分缺证据。"""
        T = 80
        em_L = _make_blank_emission(T, self.n_cls)
        em_R = _make_blank_emission(T, self.n_cls)
        _paint_phonemes(em_L, self.td, 20, [("a", 10), ("n", 8)])

        # 1. 单字符保持有效行为
        ctx = _build_acoustic_ctx(em_L, em_R, self.tok)
        res_single = _align_clauses_with_context(
            [["a", "n"]], [0], [0], ctx, enable_silence_snap=False, enable_ono_skip=False
        )
        inf_single = _score_clause_phoneme_lr_diff(
            ["a", "n"], res_single, em_L, em_R, self.td, blank_id=0, ignored_classes=self.ignored
        )
        self.assertTrue(inf_single["has_evidence"])
        self.assertEqual(inf_single["valid_units"], 2)
        self.assertGreater(inf_single["diff"], 5.0)

        # 2. 双耳相同：diff == 0.0 但 has_evidence == True（与缺证据可区分）
        inf_eq = _score_clause_phoneme_lr_diff(
            ["a", "n"], res_single, em_L, em_L, self.td, blank_id=0, ignored_classes=self.ignored
        )
        self.assertTrue(inf_eq["has_evidence"])
        self.assertEqual(inf_eq["valid_units"], 2)
        self.assertEqual(inf_eq["diff"], 0.0)

        # 3. 全跳过
        skipped_res = [dict(r, skipped=True) for r in res_single]
        inf_skip = _score_clause_phoneme_lr_diff(
            ["a", "n"], skipped_res, em_L, em_R, self.td, blank_id=0, ignored_classes=self.ignored
        )
        self.assertFalse(inf_skip["has_evidence"])
        self.assertEqual(inf_skip["valid_units"], 0)
        self.assertEqual(inf_skip["diff"], 0.0)

        # 4. 空区间与越界（无越界、无 NaN）
        empty_cl = [
            {"token": "na", "original_start": 0.40, "original_end": 0.40},
            {"token": "ni", "original_start": 99.0, "original_end": 100.0},
        ]
        inf_empty = _score_clause_phoneme_lr_diff(
            ["na", "ni"], empty_cl, em_L, em_R, self.td, blank_id=0, ignored_classes=self.ignored
        )
        self.assertFalse(inf_empty["has_evidence"])
        self.assertEqual(inf_empty["diff"], 0.0)
        self.assertTrue(np.isfinite(inf_empty["diff"]))

        # 5. 词表外符号 / 标点 / 通配符 *（经真实解码器落入占位 ["a"] 时，绝不伪造证据）
        res_oov = _align_clauses_with_context(
            [["*", "…", "q"]], [0], [0], ctx, enable_silence_snap=False, enable_ono_skip=False
        )
        inf_oov = _score_clause_phoneme_lr_diff(
            ["*", "…", "q"], res_oov, em_L, em_R, self.td, blank_id=0, ignored_classes=self.ignored
        )
        self.assertFalse(inf_oov["has_evidence"])
        self.assertEqual(inf_oov["valid_units"], 0)
        self.assertEqual(inf_oov["valid_phonemes"], 0)
        self.assertEqual(inf_oov["diff"], 0.0)

    def test_ii_fold_unit_weighting_and_no_double_counting(self) -> None:
        """句首 ii 折叠不重复计权，长拼写单元按单元汇总不比单字符单元权重大。"""
        T = 140
        em_L = _make_blank_emission(T, self.n_cls)
        em_R = _make_blank_emission(T, self.n_cls)

        # 句首 ii 在左耳强占优 (+8.9 级别)，随后的 yo 在双耳完全相同 (diff=0)
        # 若 ii 被重复计权两次，均值会变成 (2*diff_i + 0)/3 ≈ 0.667*diff_i；
        # 正确按 1 个折叠单元计权，均值应严格等于 0.5*diff_i。
        _paint_phonemes(em_L, self.td, 20, [("i", 16), ("y", 4), ("o", 8)])
        _paint_phonemes(em_R, self.td, 36, [("y", 4), ("o", 8)])

        ctx = _build_acoustic_ctx(em_L, em_R, self.tok)
        raw_toks = ["i", "i", "yo"]
        res = _align_clauses_with_context(
            [raw_toks], [0], [0], ctx, enable_silence_snap=False, enable_ono_skip=False
        )
        # 第 2 个被折叠的 "i" 不应携带重复 _phone_spans
        self.assertEqual(res[1]["_phone_spans"], ())
        self.assertGreater(len(res[0]["_phone_spans"]), 0)

        info = _score_clause_phoneme_lr_diff(
            raw_toks, res, em_L, em_R, self.td, blank_id=0, ignored_classes=self.ignored
        )
        self.assertEqual(info["valid_units"], 2)
        self.assertEqual(info["total_units"], 2)

        # 单独测 "i" 的实际 diff，验证句均值严格为 0.5 * diff_i（非 2/3）
        tid_i, st_i, en_i = res[0]["_phone_spans"][0]
        diff_i = float(np.mean(em_L[st_i:en_i, tid_i]) - np.mean(em_R[st_i:en_i, tid_i]))
        self.assertAlmostEqual(info["diff"], 0.5 * diff_i, places=4)

        # 长拼写单元权重测试：["shi", "a"] 中 shi 偏左 (+D)，a 偏右 (-D)，等权汇总应接近 0
        em_L2 = _make_blank_emission(T, self.n_cls)
        em_R2 = _make_blank_emission(T, self.n_cls)
        _paint_phonemes(em_L2, self.td, 20, [("s", 4), ("h", 4), ("i", 4)])
        _paint_phonemes(em_R2, self.td, 40, [("a", 8)])
        ctx2 = _build_acoustic_ctx(em_L2, em_R2, self.tok)
        res2 = _align_clauses_with_context(
            [["shi", "a"]], [0], [0], ctx2, enable_silence_snap=False, enable_ono_skip=False
        )
        info2 = _score_clause_phoneme_lr_diff(
            ["shi", "a"], res2, em_L2, em_R2, self.td, blank_id=0, ignored_classes=self.ignored
        )
        self.assertEqual(info2["valid_units"], 2)
        self.assertEqual(info2["valid_phonemes"], 4)
        # 若按音素平权 (3*D - 1*D)/4 ≈ +0.5*D ≈ +4.4；按单元平权 (D - D)/2 ≈ 0.0
        self.assertLess(abs(info2["diff"]), 0.25)

    def test_short_consonant_long_vowel_uses_true_phoneme_bounds_not_midpoint(self) -> None:
        """短辅音接长元音（k=2帧, a=18帧）：真实音素帧范围不对错帧取分。"""
        T = 100
        em_L = _make_blank_emission(T, self.n_cls)
        em_R = _make_blank_emission(T, self.n_cls)

        # k 仅占 2 帧 [20, 22) 在左耳强发声；a 占 18 帧 [22, 40) 在左耳略弱、右耳强发声
        # 若错误地按 50/50 比例切分 [20, 30) 给 k，则会把 [22, 30) 的 8 帧元音区算进 k！
        _paint_phonemes(em_L, self.td, 20, [("k", 2)], char_logit=0.0, blank_logit=-7.0)
        # [22, 40) 上 a 在双耳都清晰，但右耳更强 (blank=-7 vs -3)
        _paint_phonemes(em_L, self.td, 22, [("a", 18)], char_logit=-2.0, blank_logit=-4.0)
        _paint_phonemes(em_R, self.td, 22, [("a", 18)], char_logit=0.0, blank_logit=-7.0)

        ctx = _build_acoustic_ctx(em_L, em_R, self.tok)
        res = _align_clauses_with_context(
            [["ka"]], [0], [0], ctx, enable_silence_snap=False, enable_ono_skip=False
        )
        spans = res[0]["_phone_spans"]
        self.assertEqual(len(spans), 2)
        (tid_k, k_s, k_e), (tid_a, a_s, a_e) = spans
        self.assertEqual(tid_k, self.td["k"])
        self.assertEqual(tid_a, self.td["a"])
        # 真实音素边界应紧贴 k:[20,22), a:[22,40)，远短于等比例 10 帧
        self.assertLessEqual(k_e - k_s, 3)
        self.assertGreaterEqual(a_e - a_s, 16)

        info = _score_clause_phoneme_lr_diff(
            ["ka"], res, em_L, em_R, self.td, blank_id=0, ignored_classes=self.ignored
        )
        expected_k = float(np.max(em_L[max(0, k_s - 1) : min(T, k_e + 1), tid_k]) - np.max(em_R[max(0, k_s - 1) : min(T, k_e + 1), tid_k]))
        expected_a = float(np.max(em_L[max(0, a_s - 1) : min(T, a_e + 1), tid_a]) - np.max(em_R[max(0, a_s - 1) : min(T, a_e + 1), tid_a]))
        self.assertAlmostEqual(info["diff"], 0.5 * (expected_k + expected_a), places=5)
        # k 在左耳强 (+8.9)，a 在右耳略强 (-0.2)，正确均值必显著为正 (> +3.0)
        # 而如果按 10/10 分窗，k 被 8 帧静音/元音稀释，误差超过 3 分！
        self.assertGreater(info["diff"], 3.0)

    def test_one_frame_ctc_spike_jitter_does_not_create_false_single_ear_bias(self) -> None:
        """双耳等强居中发音但右耳 1 帧 CTC 尖峰晚 20ms 时，±1 帧局部峰值能消除 Winner's Curse 伪偏置。"""
        T = 100
        em_L = _make_blank_emission(T, self.n_cls)
        em_R = _make_blank_emission(T, self.n_cls)
        # 左耳尖峰在 20, 26, 32, 38；右耳同样清晰（仅略低 0.05）但整体晚 1 帧 (21, 27, 33, 39)
        # 在单帧 span [pos, pos+1) 上（真实 MMS-FA 常见单帧尖峰），mean0 会把 20ms 相位差放大成 >+7 的伪单耳；
        # 默认 ±1 帧局部峰值则准确还原双耳相当 (|diff| < 0.15) 且双耳均清晰。
        for pos, ch in ((20, "n"), (26, "a"), (32, "n"), (38, "i")):
            _paint_phonemes(em_L, self.td, pos, [(ch, 1)], char_logit=0.0, blank_logit=-7.0)
            _paint_phonemes(em_R, self.td, pos + 1, [(ch, 1)], char_logit=-0.05, blank_logit=-7.0)

        cl_res = [
            {
                "token": "na",
                "original_start": 20 * FRAME_SEC,
                "original_end": 27 * FRAME_SEC,
                "_phone_spans": ((self.td["n"], 20, 21), (self.td["a"], 26, 27)),
                "_phone_spans_ref": (20 * FRAME_SEC, 27 * FRAME_SEC),
            },
            {
                "token": "ni",
                "original_start": 32 * FRAME_SEC,
                "original_end": 39 * FRAME_SEC,
                "_phone_spans": ((self.td["n"], 32, 33), (self.td["i"], 38, 39)),
                "_phone_spans_ref": (32 * FRAME_SEC, 39 * FRAME_SEC),
            },
        ]
        # 无 ±1 帧防抖时，单帧均值会把 20ms 跨耳尖峰相位差误判为强左耳 (> +7)
        raw_info = _score_clause_phoneme_lr_diff(
            ["na", "ni"], cl_res, em_L, em_R, self.td, blank_id=0, ignored_classes=self.ignored, peak_pad_frames=0
        )
        self.assertGreater(raw_info["diff"], 5.0)
        # 默认 ±1 帧局部峰值消除 20ms 相位偏置，准确反映双耳相当且双耳均清晰
        padded_info = _score_clause_phoneme_lr_diff(
            ["na", "ni"], cl_res, em_L, em_R, self.td, blank_id=0, ignored_classes=self.ignored
        )
        self.assertTrue(padded_info["has_evidence"])
        self.assertLess(abs(padded_info["diff"]), 0.15)
        self.assertGreater(padded_info["mean_l"], -1.0)
        self.assertGreater(padded_info["mean_r"], -1.0)

    def test_solo_monologue_with_clear_off_ear_crosstalk_blocks_stealing(self) -> None:
        """单声源独白在副耳仍有清晰串扰 (mean_r > -3.5) 时，维持双耳保护防止他方偷声。"""
        T = 460
        em_L = _make_blank_emission(T, self.n_cls)
        em_R = _make_blank_emission(T, self.n_cls)

        # 角色 A 在 2.0s 独白 na ni（左耳极清晰 ~0.0，右耳略有衰减但仍清晰 ~-1.4，lr_diff ≈ +1.4 > 0.55，mean_r > -3.5）
        # 后接 3.2s 锚定句 ko re；角色 B 真实在 5.0s 说 na ni（双耳略弱 ~-1.1），后接 6.6s so re
        _paint_phonemes(em_L, self.td, 100, [("n", 8), ("a", 8), ("n", 8), ("i", 8)], char_logit=0.0, blank_logit=-7.0)
        _paint_phonemes(em_R, self.td, 100, [("n", 8), ("a", 8), ("n", 8), ("i", 8)], char_logit=-1.4, blank_logit=-0.3)
        _paint_phonemes(em_L, self.td, 160, [("k", 8), ("o", 8), ("r", 8), ("e", 8)], char_logit=0.0, blank_logit=-7.0)
        _paint_phonemes(em_R, self.td, 160, [("k", 8), ("o", 8), ("r", 8), ("e", 8)], char_logit=-1.4, blank_logit=-0.3)
        _paint_phonemes(em_L, self.td, 250, [("n", 8), ("a", 8), ("n", 8), ("i", 8)], char_logit=-0.9, blank_logit=-0.8)
        _paint_phonemes(em_R, self.td, 250, [("n", 8), ("a", 8), ("n", 8), ("i", 8)], char_logit=-0.9, blank_logit=-0.8)
        _paint_phonemes(em_L, self.td, 330, [("s", 8), ("o", 8), ("r", 8), ("e", 8)], char_logit=-0.9, blank_logit=-0.8)
        _paint_phonemes(em_R, self.td, 330, [("s", 8), ("o", 8), ("r", 8), ("e", 8)], char_logit=-0.9, blank_logit=-0.8)

        # 不传 _stereo_wav -> solo_checker 判为单声源独白 (solo_flag=True)
        ctx = _build_acoustic_ctx(em_L, em_R, self.tok)
        flat, _ = align_multispeaker_or_reordered(
            audio_path="",
            alignment_tokens=[["na", "ni"], ["ko", "re"], ["na", "ni"], ["so", "re"]],
            line_group=[0, 1, 2, 3],
            ono_clause_flags=[0, 0, 0, 0],
            clause_speakers=[("A",), ("A",), ("B",), ("B",)],
            lora_path=None, dev="cpu", vram_chunk=3000,
            enable_silence_snap=False, enable_ono_gate=False,
            blank_punct_mask=[False] * 9,
            acoustic_ctx=ctx,
        )
        a0_st, _ = _clause_bounds(flat, 0)
        b0_st, _ = _clause_bounds(flat, 2)
        self.assertAlmostEqual(a0_st, 2.00, delta=0.15)
        # B 不应钻 2.0s 右耳串扰的空子，应落在 5.0s 真实发音位置
        self.assertAlmostEqual(b0_st, 5.00, delta=0.15)

    def test_unhit_placeholder_frame_is_ignored_and_shift_recomputes(self) -> None:
        """未命中占位帧不计入证据；位置平移后按新位置在原始左右耳矩阵上重新算分。"""
        T = 160
        em_L = _make_blank_emission(T, self.n_cls)
        em_R = _make_blank_emission(T, self.n_cls)
        # 位置 1 [20..36): na 在左耳强
        _paint_phonemes(em_L, self.td, 20, [("n", 4), ("a", 8)])
        # 位置 2 [100..116): na 在右耳强
        _paint_phonemes(em_R, self.td, 100, [("n", 4), ("a", 8)])

        # 1. 构造含跳过拟声句的序列，验证未命中（走跳过弧）占位帧不产生 _phone_spans
        ctx = _build_acoustic_ctx(em_L, em_R, self.tok)
        res_skip = _align_clauses_with_context(
            text_tokens=[["na"], ["pa", "po"]],
            line_group=[0, 1],
            ono_clause_flags=[0, 1],
            acoustic_ctx=ctx,
            enable_silence_snap=False,
            enable_ono_skip=True,
            ono_skip_token_penalty=1.0,
        )
        # 第二句 pa po 音频中完全不存在，应被跳过弧跳过，无音素证据
        self.assertTrue(res_skip[1].get("skipped"))
        self.assertEqual(res_skip[1]["_phone_spans"], ())
        self.assertEqual(res_skip[2]["_phone_spans"], ())
        inf_skipped = _score_clause_phoneme_lr_diff(
            ["pa", "po"], res_skip[1:], em_L, em_R, self.td, blank_id=0, ignored_classes=self.ignored
        )
        self.assertFalse(inf_skipped["has_evidence"])

        # 2. 位置平移后重新算分：把位置 1 的结果平移 +1.60s (+80 帧) 到位置 2
        cl_na = [dict(res_skip[0])]
        inf_before = _score_clause_phoneme_lr_diff(
            ["na"], cl_na, em_L, em_R, self.td, blank_id=0, ignored_classes=self.ignored
        )
        self.assertGreater(inf_before["diff"], 5.0)

        shift_sec = 80 * FRAME_SEC
        cl_na[0]["original_start"] = float(cl_na[0]["original_start"]) + shift_sec
        cl_na[0]["original_end"] = float(cl_na[0]["original_end"]) + shift_sec
        inf_after = _score_clause_phoneme_lr_diff(
            ["na"], cl_na, em_L, em_R, self.td, blank_id=0, ignored_classes=self.ignored
        )
        self.assertTrue(inf_after["has_evidence"])
        self.assertLess(inf_after["diff"], -5.0)
        self.assertAlmostEqual(inf_before["diff"], -inf_after["diff"], places=4)

    def test_scheduler_opposite_ear_overlap_preserves_both_speakers(self) -> None:
        """端到端调度器测试：双人异耳叠声（na,ni 左耳 vs wa,ta,shi 右耳）不被双耳误扣撕裂。"""
        T = 400
        em_L = _make_blank_emission(T, self.n_cls)
        em_R = _make_blank_emission(T, self.n_cls)

        # A 在左耳 2.00s..2.80s 说 na ni；B 在右耳 2.00s..2.84s 同时说 wa ta shi
        # 右耳 5.00s 放一个弱伪峰 wa ta shi（修复前 B 在 2.0s 被误扣双耳 1.65 后会被赶到 5.0s）
        _paint_phonemes(em_L, self.td, 100, [("n", 10), ("a", 10), ("n", 10), ("i", 10)])
        _paint_phonemes(em_R, self.td, 100, [("w", 6), ("a", 6), ("t", 6), ("a", 6), ("s", 6), ("h", 6), ("i", 6)])
        _paint_phonemes(
            em_R, self.td, 250,
            [("w", 6), ("a", 6), ("t", 6), ("a", 6), ("s", 6), ("h", 6), ("i", 6)],
            char_logit=-1.2, blank_logit=-0.6,
        )

        # 不传 _stereo_wav 时 solo_checker.is_clearly_solo 返回 True，正是旧代码双耳扣 (1.65,1.65) 最容易撕裂异耳叠声的路径
        ctx = _build_acoustic_ctx(em_L, em_R, self.tok)
        diagnostics: Dict[str, object] = {}
        flat, _ = align_multispeaker_or_reordered(
            audio_path="",
            alignment_tokens=[["na", "ni"], ["wa", "ta", "shi"]],
            line_group=[0, 1],
            ono_clause_flags=[0, 0],
            clause_speakers=[("A",), ("B",)],
            lora_path=None, dev="cpu", vram_chunk=3000,
            enable_silence_snap=False, enable_ono_gate=False,
            blank_punct_mask=[False] * 6,
            diagnostics_out=diagnostics,
            acoustic_ctx=ctx,
        )
        a_st, a_en = _clause_bounds(flat, 0)
        b_st, b_en = _clause_bounds(flat, 1)
        self.assertAlmostEqual(a_st, 2.00, delta=0.12)
        self.assertAlmostEqual(a_en, 2.80, delta=0.12)
        self.assertAlmostEqual(b_st, 2.00, delta=0.12)
        self.assertAlmostEqual(b_en, 2.84, delta=0.12)
        # 左右耳镜像后，物理时刻应保持稳定
        ctx_mirror = _build_acoustic_ctx(em_R, em_L, self.tok)
        flat_m, _ = align_multispeaker_or_reordered(
            audio_path="",
            alignment_tokens=[["na", "ni"], ["wa", "ta", "shi"]],
            line_group=[0, 1],
            ono_clause_flags=[0, 0],
            clause_speakers=[("A",), ("B",)],
            lora_path=None, dev="cpu", vram_chunk=3000,
            enable_silence_snap=False, enable_ono_gate=False,
            blank_punct_mask=[False] * 6,
            acoustic_ctx=ctx_mirror,
        )
        ma_st, ma_en = _clause_bounds(flat_m, 0)
        mb_st, mb_en = _clause_bounds(flat_m, 1)
        self.assertAlmostEqual(ma_st, a_st, delta=0.06)
        self.assertAlmostEqual(ma_en, a_en, delta=0.06)
        self.assertAlmostEqual(mb_st, b_st, delta=0.06)
        self.assertAlmostEqual(mb_en, b_en, delta=0.06)

    def test_scheduler_same_ear_sequential_same_word_separates_under_overlap_wav(self) -> None:
        """同耳同词先后说（真双声源叠声背景）：修复后能按左耳单耳扣分 1.10 避免两人争抢同一发音。"""
        T = 460
        em_L = _make_blank_emission(T, self.n_cls)
        em_R = _make_blank_emission(T, self.n_cls)

        # 左耳 2.0s 有更强的第一次 na ni（属于角色 A，后接 3.2s 的 ko re）
        # 左耳 5.0s 有稍弱的第二次 na ni（属于角色 B，后接 6.6s 的 so re）
        # 双耳波形为非相干双声源（_AudioSoloChecker 判为 False）——
        # 修复前 lr_diff=0.0 -> 叠声中性区扣分 (0.0, 0.0) -> B 毫无阻力抢占 A 的 2.0s！
        # 修复后 lr_diff > 0.55 -> 左耳扣分 1.10 -> 促使 B 落在 5.0s 的第二次发音！
        _paint_phonemes(em_L, self.td, 100, [("n", 8), ("a", 8), ("n", 8), ("i", 8)], char_logit=0.0, blank_logit=-7.0)
        _paint_phonemes(em_L, self.td, 160, [("k", 8), ("o", 8), ("r", 8), ("e", 8)], char_logit=0.0, blank_logit=-7.0)
        _paint_phonemes(em_L, self.td, 250, [("n", 8), ("a", 8), ("n", 8), ("i", 8)], char_logit=-0.3, blank_logit=-3.5)
        _paint_phonemes(em_L, self.td, 330, [("s", 8), ("o", 8), ("r", 8), ("e", 8)], char_logit=-0.6, blank_logit=-2.5)

        wav = _make_dual_source_wav(T)
        ctx = _build_acoustic_ctx(em_L, em_R, self.tok, stereo_wav=wav)
        flat, _ = align_multispeaker_or_reordered(
            audio_path="",
            alignment_tokens=[["na", "ni"], ["ko", "re"], ["na", "ni"], ["so", "re"]],
            line_group=[0, 1, 2, 3],
            ono_clause_flags=[0, 0, 0, 0],
            clause_speakers=[("A",), ("A",), ("B",), ("B",)],
            lora_path=None, dev="cpu", vram_chunk=3000,
            enable_silence_snap=False, enable_ono_gate=False,
            blank_punct_mask=[False] * 9,
            acoustic_ctx=ctx,
        )
        a0_st, _ = _clause_bounds(flat, 0)
        b0_st, _ = _clause_bounds(flat, 2)
        self.assertAlmostEqual(a0_st, 2.00, delta=0.15)
        self.assertAlmostEqual(b0_st, 5.00, delta=0.15)

        # 交换角色声明顺序（把 B 排在 A 前面），物理落点应完全一致
        flat_swp, _ = align_multispeaker_or_reordered(
            audio_path="",
            alignment_tokens=[["na", "ni"], ["so", "re"], ["na", "ni"], ["ko", "re"]],
            line_group=[0, 1, 2, 3],
            ono_clause_flags=[0, 0, 0, 0],
            clause_speakers=[("B",), ("B",), ("A",), ("A",)],
            lora_path=None, dev="cpu", vram_chunk=3000,
            enable_silence_snap=False, enable_ono_gate=False,
            blank_punct_mask=[False] * 9,
            acoustic_ctx=ctx,
        )
        swp_b_st, _ = _clause_bounds(flat_swp, 0)
        swp_a_st, _ = _clause_bounds(flat_swp, 2)
        self.assertAlmostEqual(swp_a_st, a0_st, delta=0.10)
        self.assertAlmostEqual(swp_b_st, b0_st, delta=0.10)

    def test_scheduler_explicit_unison_clause_is_preserved(self) -> None:
        """台本显式齐声句 ("A", "B") 不互相排斥，准确落在真实发音位置。"""
        T = 260
        em_L = _make_blank_emission(T, self.n_cls)
        em_R = _make_blank_emission(T, self.n_cls)
        _paint_phonemes(em_L, self.td, 40, [("n", 6), ("a", 6), ("n", 6), ("i", 6)])
        _paint_phonemes(em_R, self.td, 40, [("n", 6), ("a", 6), ("n", 6), ("i", 6)])
        _paint_phonemes(em_L, self.td, 140, [("k", 6), ("o", 6), ("r", 6), ("e", 6)])
        _paint_phonemes(em_R, self.td, 180, [("s", 6), ("o", 6), ("r", 6), ("e", 6)])

        ctx = _build_acoustic_ctx(em_L, em_R, self.tok)
        flat, streams = align_multispeaker_or_reordered(
            audio_path="",
            alignment_tokens=[["na", "ni"], ["ko", "re"], ["so", "re"]],
            line_group=[0, 1, 2],
            ono_clause_flags=[0, 0, 0],
            clause_speakers=[("A", "B"), ("A",), ("B",)],
            lora_path=None, dev="cpu", vram_chunk=3000,
            enable_silence_snap=False, enable_ono_gate=False,
            blank_punct_mask=[False] * 7,
            acoustic_ctx=ctx,
        )
        u_st, u_en = _clause_bounds(flat, 0)
        a_st, _ = _clause_bounds(flat, 1)
        b_st, _ = _clause_bounds(flat, 2)
        self.assertAlmostEqual(u_st, 0.80, delta=0.12)
        self.assertAlmostEqual(u_en, 1.28, delta=0.12)
        self.assertAlmostEqual(a_st, 2.80, delta=0.12)
        self.assertAlmostEqual(b_st, 3.60, delta=0.12)
        self.assertEqual(sum(len(s) for s in streams), 3)


class TestSplitLineHeads(unittest.TestCase):
    def test_relocate_only_with_opposite_ear_collision_and_two_anchors(self):
        from fa_asmr.aligners.multispeaker_schedule import _repair_split_line_heads

        for case in ("ok", "mirror", "no_overlap", "wrong_ear", "switch", "weak",
                     "unrelated", "late", "missing", "chorus", "ono", "already_clear"):
            with self.subTest(case=case):
                def row(i, st, score=-1.5):
                    return [dict(line_index=i, original_start=st+j*.2, original_end=st+(j+1)*.2,
                                 score=score, token=t) for j,t in enumerate(("na", "ni"))]
                results = {"a": {0: row(0, 5.), 1: row(1, 16.), 2: row(2, 18.)},
                           "b": {3: row(3, 7. if case == "no_overlap" else 5.)}}
                def evidence(i, tokens):
                    candidate = tokens[0]["original_start"] > 10.
                    left = candidate and not (case == "wrong_ear" and i == 0 or case == "switch" and i == 2)
                    level = -2.4 if i == 0 and not candidate and case != "already_clear" else -1.
                    l, r = (level, -7.) if left != (case == "mirror") else (-7., level)
                    return dict(diff=l-r, mean_l=l, mean_r=r, valid_phonemes=4,
                                coverage=0. if case == "missing" else 1.)
                def decode(i, lo, hi):
                    return row(i, 16. if case == "late" else 14., -5. if case == "weak" else -1.4)
                _repair_split_line_heads(
                    {"a": [0, 1, 2], "b": [3]}, results, [0, 0, int(case == "unrelated"), 2],
                    [int(case == "ono"), 0, 0, 0],
                    [("a", "b") if case == "chorus" else ("a",), ("a",), ("a",), ("b",)],
                    evidence, decode)
                self.assertEqual(results["a"][0][0]["original_start"],
                                 14. if case in ("ok", "mirror") else 5.)


if __name__ == "__main__":
    unittest.main()
