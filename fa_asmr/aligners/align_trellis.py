# -*- coding: utf-8 -*-

"""FA-ASMR V2 — 统一全局 CTC 对齐器 (Unified Global CTC Aligner)

核心机制

1. 保持全局 CTC 端到端全时域连续拓扑, 不进行任何硬窗口切块。
   单人模式 (ConstrainedCTCAligner, parallel=True) 与多人/乱序模式
   (MultiSpeakerCTCAligner, nogil=True) 共用同一份底层 Viterbi 核实现，
   消除双份重复维护。

2. 软性声学证据惩罚 (非硬性时长上限):
   - 词内 Blank 软降权 (intra_blank_penalty): 抑制假名过渡处的 Blank 抢跑
   - 短句向心 Blank 成本 (subclause_blank_*): 同属一大行时抑制子句间停顿
   - 独立鼻音 ん 入口惩罚 (n_pure_continuation_penalty): 抑制 n 在长静音区打滑
   - 句首末端声学岛保护 (head_token_silence_*): 由 align.py 提供掩码
   - 行间 Filler Blank 与跳过弧 (filler_blank_* / skip_prev_state): 供多人/拟声兜底跳过
   - 声学分隔屏障 (min_blank_sep_frames / sep_phoneme_id / phone_continuing_mask):
     防止相邻同音拟声（如 ん…、ん… / あ…、あ…）在同一声未断开的发声内偷渡 1 帧 blank 粘连堆叠，
     以及防止隔标点的连续拟声通过 Move 2 以 0ms 压缩硬塞。

3. 接口与 torchaudio.pipelines.MMS_FA.get_aligner() 完全兼容。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    from numba import njit, prange
    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False

logger = logging.getLogger(__name__)

FRAME_SEC: float = 0.02


@dataclass
class TokenSpan:
    """与 torchaudio MMS_FA TokenSpan 保持完全相同的字段契约."""
    token: int
    start: int
    end: int
    score: float


@dataclass
class _AlternativeSpan(TokenSpan):
    """保留主读音的槽位数，另存胜出分支实际命中的音素及半开帧区间。"""
    branch_phones: Tuple[Tuple[int, int, int], ...]


class NoCTCPathError(ValueError):
    """当前帧序列无法到达任何合法的 CTC 终态。"""


def _n_pure_continuation_penalty(
    n_logp,
    lookahead_frames: int = 5,
    penalty_scale: float = 0.15,
    drop_threshold: float = 1.0,
    drop_ramp: float = 2.0,
):
    """Entry-only bounded additive penalty for singleton [n] targets.

    Compare each frame with the median of the following frames, excluding
    itself. If the future support collapses by more than drop_threshold
    log units, apply an additive bounded penalty up to penalty_scale.
    No blank comparison is used, preserving soft nasals in ASMR.
    """
    if lookahead_frames < 1:
        raise ValueError("n continuation lookahead must be at least one frame")
    scores = np.asarray(n_logp, dtype=np.float32)
    penalties = np.zeros_like(scores)
    if len(scores) > lookahead_frames and penalty_scale > 0.0:
        future = np.lib.stride_tricks.sliding_window_view(scores[1:], lookahead_frames)
        support = np.median(future, axis=1)
        current = scores[:-lookahead_frames]
        drop = np.zeros_like(current)
        finite_mask = np.isfinite(current) & np.isfinite(support)
        drop[finite_mask] = np.maximum(0.0, current[finite_mask] - support[finite_mask])
        collapsed_mask = np.isfinite(current) & np.isneginf(support)
        drop[collapsed_mask] = np.float32(10.0)
        excess = np.maximum(0.0, drop - np.float32(drop_threshold))
        if drop_ramp > 0.0:
            ramp_factor = np.minimum(1.0, excess / np.float32(drop_ramp))
        else:
            ramp_factor = (excess > 0.0).astype(np.float32)
        penalties[:-lookahead_frames] = np.float32(penalty_scale) * ramp_factor
    return penalties


def compute_phone_continuing_mask(
    emission_2d: np.ndarray,
    speech_frame_mask: Optional[np.ndarray] = None,
    *,
    blank: int = 0,
    ignored_classes: Iterable[int] = (),
    min_nb_prob: float = 0.45,
    max_blank_gap: float = 5.8,
) -> np.ndarray:
    """预计算逐帧音素“仍在连贯发声”掩码 (T, C) uint8。

    当某帧满足：
      1) 处于有效语音帧（speech_frame_mask != 0）
      2) 剥离 <blank> 后，音素 p 仍为非 blank 条件分布的 Top-1 且概率 >= min_nb_prob
      3) em[t, blank] - em[t, p] <= max_blank_gap（排除纯静音底噪）
    则标记 mask[t, p] = 1。

    在 Viterbi 的相邻同音隔离（如 ん…、ん…）中，只要 mask[t, p] == 1，
    说明上一声 p 仍在连贯发声、尚未停顿或换气，blank 隔离计数不会推进，
    从根本上阻止第二个同音拟声词贴在第一声内部。
    """
    em = np.asarray(emission_2d, dtype=np.float32)
    if em.ndim == 3:
        em = em[0]
    T, C = int(em.shape[0]), int(em.shape[1])
    mask = np.zeros((T, C), dtype=np.uint8)
    if T == 0 or C <= 2:
        return mask

    b_id = int(blank)
    ign = {int(c) for c in ignored_classes}
    valid_ids = [c for c in range(C) if c != b_id and c not in ign]
    if len(valid_ids) < 2:
        return mask
    valid_arr = np.asarray(valid_ids, dtype=np.int64)

    sub = em[:, valid_arr]  # (T, V)
    mx = np.max(sub, axis=1, keepdims=True)
    ex = np.exp(sub - mx)
    nb_probs = ex / np.sum(ex, axis=1, keepdims=True)

    top1_col = np.argmax(nb_probs, axis=1)
    rows = np.arange(T, dtype=np.int64)
    top1_prob = nb_probs[rows, top1_col]
    top1_cid = valid_arr[top1_col]
    top1_gap = em[rows, b_id] - em[rows, top1_cid]

    active = (top1_prob >= float(min_nb_prob)) & (top1_gap <= float(max_blank_gap))
    if speech_frame_mask is not None and len(speech_frame_mask) == T:
        active &= (np.asarray(speech_frame_mask, dtype=np.uint8) != 0)

    hit_rows = rows[active]
    if hit_rows.size > 0:
        mask[hit_rows, top1_cid[active]] = np.uint8(1)
    return mask


def build_blank_separation_arrays(
    targets: Sequence[Sequence[int]],
    ono_clause_flags: Optional[Sequence[Any]] = None,
    *,
    same_phone_sep_frames: int = 5,
    ono_pair_sep_frames: int = 4,
    same_phone_short_max_tokens: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """为子句间 blank 构建声学分隔要求数组 (min_blank_sep_frames, sep_phoneme_id)。

    长度均为 flat_tokens + 1（与 blank 状态一一对应）：
      - 相邻两子句均为拟声且边界音素相同（如 んっ | ん、あ | あ）：
        要求至少 same_phone_sep_frames (默认 5 帧 = 100ms) 的真实断开帧，且绑定 sep_phoneme_id。
      - 相邻两子句均为拟声但边界音素不同（如 んっ | ふっ）：
        要求至少 ono_pair_sep_frames (默认 4 帧 = 80ms) 的停顿，并阻止 Move 2 以 0ms 跳空硬塞。
      - 一侧为拟声、另一侧为实词但边界音素相同（如 あっ | あのね），或两侧均为极短同音句：
        要求至少 ono_pair_sep_frames 的真实断开帧，防止拟声粘到下一句实词起音上。
      - 常规流畅实词之间的边界保持 0（不施加任何干扰）。
    """
    total_tokens = sum(len(line) for line in targets)
    min_sep = np.zeros(total_tokens + 1, dtype=np.int32)
    sep_pid = np.full(total_tokens + 1, -1, dtype=np.int32)
    if len(targets) < 2:
        return min_sep, sep_pid

    cursor = 0
    for i in range(len(targets) - 1):
        cur_line = targets[i]
        nxt_line = targets[i + 1]
        cursor += len(cur_line)
        if not cur_line or not nxt_line:
            continue

        cur_ono = bool(ono_clause_flags[i]) if (ono_clause_flags is not None and i < len(ono_clause_flags)) else False
        nxt_ono = bool(ono_clause_flags[i + 1]) if (ono_clause_flags is not None and (i + 1) < len(ono_clause_flags)) else False
        last_tid = int(cur_line[-1])
        first_tid = int(nxt_line[0])
        same_boundary_ph = (last_tid == first_tid)

        if cur_ono and nxt_ono:
            if same_boundary_ph:
                min_sep[cursor] = np.int32(max(1, int(same_phone_sep_frames)))
                sep_pid[cursor] = np.int32(last_tid)
            else:
                min_sep[cursor] = np.int32(max(1, int(ono_pair_sep_frames)))
        elif same_boundary_ph and (
            cur_ono
            or nxt_ono
            or (len(cur_line) <= same_phone_short_max_tokens and len(nxt_line) <= same_phone_short_max_tokens)
        ):
            min_sep[cursor] = np.int32(max(1, int(ono_pair_sep_frames)))
            sep_pid[cursor] = np.int32(last_tid)

    return min_sep, sep_pid


if _HAS_NUMBA:

    # Viterbi 的并行线程数上限。`parallel=True` 默认吃满 numba 的全部线程
    # （本机 12）。实测 1h 音频的 DP：1 线程 28.1s / 2 线程 17.5s / 4 线程
    # 11.5s / **8 线程 9.4s（最优）** / 12 线程 11.2s（劣化 18%）。
    _VITERBI_MAX_THREADS = 8

    class _viterbi_threads:
        """把 numba 线程数限制在最优值，作用域内生效、退出后还原。"""

        def __init__(self, n):
            self.n = int(n)
            self.prev = None

        def __enter__(self):
            try:
                import numba
                cur = numba.get_num_threads()
                if cur > self.n:
                    self.prev = cur
                    numba.set_num_threads(self.n)
            except Exception:
                self.prev = None
            return self

        def __exit__(self, *exc):
            if self.prev is not None:
                try:
                    import numba
                    numba.set_num_threads(self.prev)
                except Exception:
                    pass
            return False

    from fa_asmr.aligners.align_trellis_kernels import (
        _viterbi_unified_nogil_core,
        _viterbi_unified_parallel_core,
    )

    _EMPTY_F32 = np.empty(0, dtype=np.float32)
    _EMPTY_I32 = np.empty(0, dtype=np.int32)
    _EMPTY_U8 = np.empty(0, dtype=np.uint8)
    _EMPTY_U8_2D = np.empty((0, 0), dtype=np.uint8)

    def _call_unified_kernel(
        core_fn,
        emission: np.ndarray,
        tokens: np.ndarray,
        blank_cost: np.ndarray,
        speech_frame_mask: np.ndarray,
        subclause_blank_cost: Optional[np.ndarray] = None,
        subclause_blank_free_frames: int = 50,
        head_token_silence_end: Optional[np.ndarray] = None,
        head_token_silence_penalty: Optional[np.ndarray] = None,
        blank: int = 0,
        n_pure_token_mask: Optional[np.ndarray] = None,
        n_pure_entry_penalty: Optional[np.ndarray] = None,
        ono_token_mask: Optional[np.ndarray] = None,
        ono_score_scale: float = 1.0,
        filler_blank_mask: Optional[np.ndarray] = None,
        filler_frame_logp: Optional[np.ndarray] = None,
        skip_prev_state: Optional[np.ndarray] = None,
        skip_penalty: Optional[np.ndarray] = None,
        min_blank_sep_frames: Optional[np.ndarray] = None,
        sep_phoneme_id: Optional[np.ndarray] = None,
        phone_continuing_mask: Optional[np.ndarray] = None,
        blank_sep_penalty: float = 0.0,
        alt_labels: Optional[np.ndarray] = None,
        alt_is_nonblank: Optional[np.ndarray] = None,
        alt_state_cost: Optional[np.ndarray] = None,
        alt_prev1: Optional[np.ndarray] = None,
        alt_prev2: Optional[np.ndarray] = None,
        alt_entry_pen: Optional[np.ndarray] = None,
        alt_tok_ref: Optional[np.ndarray] = None,
        alt_merge_prev1: Optional[np.ndarray] = None,
        alt_merge_prev2: Optional[np.ndarray] = None,
    ):
        return core_fn(
            emission,
            tokens,
            blank_cost,
            speech_frame_mask,
            _EMPTY_F32 if subclause_blank_cost is None else subclause_blank_cost,
            int(subclause_blank_free_frames),
            _EMPTY_I32 if head_token_silence_end is None else head_token_silence_end,
            _EMPTY_F32 if head_token_silence_penalty is None else head_token_silence_penalty,
            int(blank),
            _EMPTY_U8 if n_pure_token_mask is None else n_pure_token_mask,
            _EMPTY_F32 if n_pure_entry_penalty is None else n_pure_entry_penalty,
            _EMPTY_U8 if ono_token_mask is None else ono_token_mask,
            np.float32(ono_score_scale),
            _EMPTY_U8 if filler_blank_mask is None else filler_blank_mask,
            _EMPTY_F32 if filler_frame_logp is None else filler_frame_logp,
            _EMPTY_I32 if skip_prev_state is None else skip_prev_state,
            _EMPTY_F32 if skip_penalty is None else skip_penalty,
            _EMPTY_I32 if min_blank_sep_frames is None else min_blank_sep_frames,
            _EMPTY_I32 if sep_phoneme_id is None else sep_phoneme_id,
            _EMPTY_U8_2D if phone_continuing_mask is None else phone_continuing_mask,
            np.float32(blank_sep_penalty),
            _EMPTY_I32 if alt_labels is None else alt_labels,
            _EMPTY_U8 if alt_is_nonblank is None else alt_is_nonblank,
            _EMPTY_F32 if alt_state_cost is None else alt_state_cost,
            _EMPTY_I32 if alt_prev1 is None else alt_prev1,
            _EMPTY_I32 if alt_prev2 is None else alt_prev2,
            _EMPTY_F32 if alt_entry_pen is None else alt_entry_pen,
            _EMPTY_I32 if alt_tok_ref is None else alt_tok_ref,
            _EMPTY_I32 if alt_merge_prev1 is None else alt_merge_prev1,
            _EMPTY_I32 if alt_merge_prev2 is None else alt_merge_prev2,
        )

    def _viterbi_unified_parallel(*args, **kwargs):
        return _call_unified_kernel(_viterbi_unified_parallel_core, *args, **kwargs)

    def _viterbi_unified_nogil(*args, **kwargs):
        return _call_unified_kernel(_viterbi_unified_nogil_core, *args, **kwargs)

    _viterbi_phoneme_category_duration = _viterbi_unified_parallel

    _VITERBI_NOGIL_WARMED = False

    def ensure_viterbi_nogil_warmed_up(n_classes: int = 30) -> None:
        """在多线程并发调用前完成 nogil Viterbi 核的磁盘缓存加载，避免编译锁竞争。"""
        global _VITERBI_NOGIL_WARMED
        if _VITERBI_NOGIL_WARMED:
            return
        em = np.zeros((4, max(4, int(n_classes))), dtype=np.float32)
        toks = np.array([1], dtype=np.int32)
        bc = np.zeros(2, dtype=np.float32)
        sm = np.ones(4, dtype=np.uint8)
        _viterbi_unified_nogil(em, toks, bc, sm)
        _VITERBI_NOGIL_WARMED = True

else:

    def _viterbi_unified_parallel(*args, **kwargs):
        raise RuntimeError("Numba is required for ConstrainedCTCAligner")

    def _viterbi_unified_nogil(*args, **kwargs):
        raise RuntimeError("Numba is required for MultiSpeakerCTCAligner")

    _viterbi_phoneme_category_duration = _viterbi_unified_parallel

    def ensure_viterbi_nogil_warmed_up(n_classes: int = 30) -> None:
        return None

    class _viterbi_threads:
        """无 numba 时的空实现（此时解码器必然抛错，无需管理线程）。"""

        def __init__(self, n):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    _VITERBI_MAX_THREADS = 8


def _run_decoder(decoder, em_np, flat_tokens, decoder_kwargs):
    """在受限线程数下运行 Viterbi 解码器。"""
    with _viterbi_threads(_VITERBI_MAX_THREADS):
        return decoder(em_np, flat_tokens, **decoder_kwargs)


def _decode_and_group_spans(
    *,
    decoder,
    emission: Any,
    targets: List[List[int]],
    blank: int,
    nasal_token_id: int,
    intra_blank_penalty: float,
    min_phonemes_for_penalty: int,
    subclause_blank_penalty: float,
    subclause_blank_free_frames: int,
    subclause_blank_max_tokens: Optional[int],
    disable_subclause_lt3: bool,
    n_pure_continuation_penalty: float,
    n_pure_continuation_lookahead_frames: int,
    n_pure_continuation_drop_threshold: float,
    n_pure_continuation_drop_ramp: float,
    blank_punct_mask: Optional[Any] = None,
    speech_frame_mask: Optional[Any] = None,
    line_group: Optional[Any] = None,
    head_token_silence_end: Optional[Any] = None,
    head_token_silence_penalty: Optional[Any] = None,
    head_standalone_n_flag: Optional[Any] = None,
    ono_token_mask: Optional[Any] = None,
    ono_score_scale: float = 1.0,
    filler_blank_mask: Optional[Any] = None,
    filler_frame_logp: Optional[Any] = None,
    skip_prev_state: Optional[Any] = None,
    skip_penalty: Optional[Any] = None,
    min_blank_sep_frames: Optional[Any] = None,
    sep_phoneme_id: Optional[Any] = None,
    phone_continuing_mask: Optional[Any] = None,
    blank_sep_penalty: float = 0.0,
    alt_branches: Optional[Sequence[Dict[str, Any]]] = None,
    chosen_alts_out: Optional[List[Dict[str, Any]]] = None,
    validate_head_shapes: bool = False,
) -> Tuple[List[List[TokenSpan]], np.ndarray, float, np.ndarray]:
    """单人与多人对齐器共用的参数组装、Viterbi 解码与 TokenSpan 回映射。"""
    if hasattr(emission, "detach"):
        em_np = emission.detach().cpu().numpy().astype(np.float32)
    else:
        em_np = np.asarray(emission, dtype=np.float32)

    if em_np.ndim == 3:
        em_np = em_np[0]

    flat_tokens = np.asarray([tok for line in targets for tok in line], dtype=np.int32)
    if flat_tokens.size == 0:
        return [[] for _ in targets], np.zeros(0, dtype=np.int32), 0.0, np.zeros(0, dtype=bool)
    if em_np.shape[0] == 0:
        raise NoCTCPathError("非空 CTC 目标没有可用音频帧")

    blank_cost = np.zeros(len(flat_tokens) + 1, dtype=np.float32)
    tok_intra_cost = np.zeros(len(flat_tokens), dtype=np.float32)
    if intra_blank_penalty > 0:
        cursor = 0
        for line in targets:
            line_len = len(line)
            if line_len >= min_phonemes_for_penalty:
                tok_intra_cost[cursor:cursor + line_len] = np.float32(intra_blank_penalty)
                for b_idx in range(cursor + 1, cursor + line_len):
                    if blank_punct_mask is not None and b_idx < len(blank_punct_mask) and blank_punct_mask[b_idx]:
                        blank_cost[b_idx] = 0.0
                    else:
                        blank_cost[b_idx] = np.float32(intra_blank_penalty)
            cursor += line_len

    sp_mask = (
        np.asarray(speech_frame_mask, dtype=np.uint8)
        if speech_frame_mask is not None
        else np.empty(0, dtype=np.uint8)
    )
    head_silence_end = (
        np.asarray(head_token_silence_end, dtype=np.int32)
        if head_token_silence_end is not None
        else np.empty(0, dtype=np.int32)
    )
    head_silence_penalty = (
        np.asarray(head_token_silence_penalty, dtype=np.float32)
        if head_token_silence_penalty is not None
        else np.empty(0, dtype=np.float32)
    )
    if validate_head_shapes and head_silence_penalty.size:
        if len(head_silence_penalty) != len(flat_tokens):
            raise ValueError("head token silence penalties must match flattened target length")
        if len(head_silence_end) != len(em_np):
            raise ValueError("head token silence ends must match emission frame count")

    n_pure_token_mask = np.zeros(len(flat_tokens), dtype=np.uint8)
    cursor = 0
    for line_index, line in enumerate(targets):
        n_line = len(line)
        is_head_standalone_n = False
        if n_line > 0 and int(line[0]) == nasal_token_id:
            if head_standalone_n_flag is not None and len(head_standalone_n_flag) > line_index:
                is_head_standalone_n = bool(int(head_standalone_n_flag[line_index]))
            elif n_line == 1:
                is_head_standalone_n = True
        if is_head_standalone_n and n_pure_continuation_penalty > 0.0:
            n_pure_token_mask[cursor] = 1
        cursor += n_line

    if n_pure_token_mask.any():
        n_pure_entry_penalty = _n_pure_continuation_penalty(
            em_np[:, nasal_token_id],
            n_pure_continuation_lookahead_frames,
            n_pure_continuation_penalty,
            n_pure_continuation_drop_threshold,
            n_pure_continuation_drop_ramp,
        )
    else:
        n_pure_entry_penalty = np.zeros(em_np.shape[0], dtype=np.float32)

    subclause_blank_cost = np.zeros(len(flat_tokens) + 1, dtype=np.float32)
    if subclause_blank_penalty > 0.0 and line_group is not None:
        cursor = 0
        for i, line in enumerate(targets):
            n_line = len(line)
            ok_len = True if subclause_blank_max_tokens is None else (1 <= n_line <= subclause_blank_max_tokens)
            if ok_len and i + 1 < len(targets) and line_group[i] == line_group[i + 1]:
                subclause_blank_cost[cursor + n_line] = np.float32(subclause_blank_penalty)
            cursor += n_line

        if disable_subclause_lt3:
            group_totals = {}
            for i, line in enumerate(targets):
                g = int(line_group[i])
                group_totals[g] = group_totals.get(g, 0) + len(line)
            cursor = 0
            for i, line in enumerate(targets):
                n_line = len(line)
                g = int(line_group[i])
                if (group_totals[g] > 6
                        and 0 < n_line < 3 and i + 1 < len(targets)
                        and line_group[i] == line_group[i + 1]):
                    subclause_blank_cost[cursor + n_line] = np.float32(0.0)
                cursor += n_line

    if ono_token_mask is not None and len(ono_token_mask) == flat_tokens.shape[0]:
        ono_mask_arr = np.asarray(ono_token_mask, dtype=np.uint8)
    else:
        ono_mask_arr = np.zeros(flat_tokens.shape[0], dtype=np.uint8)

    if filler_blank_mask is not None and len(filler_blank_mask) == (flat_tokens.shape[0] + 1):
        filler_mask_arr = np.asarray(filler_blank_mask, dtype=np.uint8)
    else:
        filler_mask_arr = np.empty(0, dtype=np.uint8)

    if filler_frame_logp is not None and len(filler_frame_logp) == em_np.shape[0]:
        filler_logp_arr = np.asarray(filler_frame_logp, dtype=np.float32)
    else:
        filler_logp_arr = np.empty(0, dtype=np.float32)

    states_n = flat_tokens.shape[0] * 2 + 1
    if skip_prev_state is not None and len(skip_prev_state) == states_n:
        skip_prev_arr = np.asarray(skip_prev_state, dtype=np.int32)
    else:
        skip_prev_arr = np.empty(0, dtype=np.int32)

    if skip_penalty is not None and len(skip_penalty) == states_n:
        skip_pen_arr = np.asarray(skip_penalty, dtype=np.float32)
    else:
        skip_pen_arr = np.empty(0, dtype=np.float32)

    if min_blank_sep_frames is not None and len(min_blank_sep_frames) == (flat_tokens.shape[0] + 1):
        min_sep_arr = np.asarray(min_blank_sep_frames, dtype=np.int32)
    else:
        min_sep_arr = np.empty(0, dtype=np.int32)

    if sep_phoneme_id is not None and len(sep_phoneme_id) == (flat_tokens.shape[0] + 1):
        sep_pid_arr = np.asarray(sep_phoneme_id, dtype=np.int32)
    else:
        sep_pid_arr = np.empty(0, dtype=np.int32)

    if (
        phone_continuing_mask is not None
        and getattr(phone_continuing_mask, "ndim", 0) == 2
        and phone_continuing_mask.shape == em_np.shape
    ):
        cont_mask_arr = np.asarray(phone_continuing_mask, dtype=np.uint8)
    else:
        cont_mask_arr = np.empty((0, 0), dtype=np.uint8)

    # 构建多音字备选读音并行分支状态数组（每个词跨度支持最多 2 条并行备选，无分支时全为空数组）
    alt_labels_arr = np.empty(0, dtype=np.int32)
    alt_is_nb_arr = np.empty(0, dtype=np.uint8)
    alt_cost_arr = np.empty(0, dtype=np.float32)
    alt_prev1_arr = np.empty(0, dtype=np.int32)
    alt_prev2_arr = np.empty(0, dtype=np.int32)
    alt_entry_pen_arr = np.empty(0, dtype=np.float32)
    alt_tok_ref_arr = np.empty(0, dtype=np.int32)
    alt_merge_prev1_arr = np.empty(0, dtype=np.int32)
    alt_merge_prev2_arr = np.empty(0, dtype=np.int32)
    compiled_branches: List[Dict[str, Any]] = []

    if alt_branches:
        n_flat = int(flat_tokens.shape[0])
        n_classes = int(em_np.shape[1])
        has_sep_cfg = min_sep_arr.size == (n_flat + 1) and float(blank_sep_penalty) > 0.0
        a_labels: List[int] = []
        a_is_nb: List[int] = []
        a_cost: List[float] = []
        a_prev1: List[int] = []
        a_prev2: List[int] = []
        a_epen: List[float] = []
        a_tref: List[int] = []
        a_merge1 = np.full(states_n, -1, dtype=np.int32)
        a_merge2 = np.full(states_n, -1, dtype=np.int32)
        # 同一精确区间 (t_st, t_en) 允许挂载最多 2 条备选，但禁止部分重叠区间
        used_tok_owner: Dict[int, Tuple[int, int]] = {}
        next_s = states_n

        for br in alt_branches:
            t_st = int(br["tok_start"])
            t_en = int(br["tok_end"])
            a_ids = [int(x) for x in br.get("alt_ids", ()) if 0 <= int(x) < n_classes and int(x) != blank]
            if not a_ids or t_st < 0 or t_en <= t_st or t_en > n_flat:
                continue
            span_key = (t_st, t_en)
            if any(k in used_tok_owner and used_tok_owner[k] != span_key for k in range(t_st, t_en)):
                continue
            exit_b = 2 * t_en
            if a_merge1[exit_b] >= 0 and a_merge2[exit_b] >= 0:
                continue

            m_alt = len(a_ids)
            s_lo = next_s
            entry_b = 2 * t_st
            br_intra = float(tok_intra_cost[t_st])
            br_pen = max(0.0, float(br.get("penalty", 0.0)))

            for j in range(m_alt):
                s_nb = next_s
                a_labels.append(a_ids[j])
                a_is_nb.append(1)
                a_cost.append(0.0)
                if j == 0:
                    a_prev1.append(entry_b)
                    entry_has_sep = has_sep_cfg and int(min_sep_arr[t_st]) > 0
                    if t_st > 0 and not entry_has_sep and a_ids[0] != int(flat_tokens[t_st - 1]):
                        a_prev2.append(2 * t_st - 1)
                    else:
                        a_prev2.append(-1)
                    a_epen.append(br_pen)
                    a_tref.append(t_st)
                else:
                    a_prev1.append(s_nb - 1)
                    a_prev2.append((s_nb - 2) if a_ids[j] != a_ids[j - 1] else -1)
                    a_epen.append(0.0)
                    a_tref.append(-1)
                next_s += 1

                if j + 1 < m_alt:
                    a_labels.append(blank)
                    a_is_nb.append(0)
                    a_cost.append(br_intra)
                    a_prev1.append(s_nb)
                    a_prev2.append(-1)
                    a_epen.append(0.0)
                    a_tref.append(-1)
                    next_s += 1

            s_hi = next_s
            alt_tail = s_hi - 1
            if a_merge1[exit_b] < 0:
                a_merge1[exit_b] = np.int32(alt_tail)
            else:
                a_merge2[exit_b] = np.int32(alt_tail)
            exit_has_sep = has_sep_cfg and int(min_sep_arr[t_en]) > 0
            if t_en < n_flat and not exit_has_sep and a_ids[-1] != int(flat_tokens[t_en]):
                exit_nxt = 2 * t_en + 1
                if a_merge1[exit_nxt] < 0:
                    a_merge1[exit_nxt] = np.int32(alt_tail)
                elif a_merge2[exit_nxt] < 0:
                    a_merge2[exit_nxt] = np.int32(alt_tail)

            for k_u in range(t_st, t_en):
                used_tok_owner[k_u] = span_key
            compiled_branches.append({
                "tok_start": t_st,
                "tok_end": t_en,
                "s_lo": s_lo,
                "s_hi": s_hi,
                "alt_ids": a_ids,
                "branch": br,
            })

        if compiled_branches:
            alt_labels_arr = np.asarray(a_labels, dtype=np.int32)
            alt_is_nb_arr = np.asarray(a_is_nb, dtype=np.uint8)
            alt_cost_arr = np.asarray(a_cost, dtype=np.float32)
            alt_prev1_arr = np.asarray(a_prev1, dtype=np.int32)
            alt_prev2_arr = np.asarray(a_prev2, dtype=np.int32)
            alt_entry_pen_arr = np.asarray(a_epen, dtype=np.float32)
            alt_tok_ref_arr = np.asarray(a_tref, dtype=np.int32)
            alt_merge_prev1_arr = a_merge1
            alt_merge_prev2_arr = a_merge2

    decoder_kwargs = dict(
        blank_cost=blank_cost,
        speech_frame_mask=sp_mask,
        subclause_blank_cost=subclause_blank_cost,
        subclause_blank_free_frames=subclause_blank_free_frames,
        head_token_silence_end=head_silence_end,
        head_token_silence_penalty=head_silence_penalty,
        blank=blank,
        n_pure_token_mask=n_pure_token_mask,
        n_pure_entry_penalty=n_pure_entry_penalty,
        ono_token_mask=ono_mask_arr,
        ono_score_scale=np.float32(ono_score_scale),
        filler_blank_mask=filler_mask_arr,
        filler_frame_logp=filler_logp_arr,
        skip_prev_state=skip_prev_arr,
        skip_penalty=skip_pen_arr,
        min_blank_sep_frames=min_sep_arr,
        sep_phoneme_id=sep_pid_arr,
        phone_continuing_mask=cont_mask_arr,
        blank_sep_penalty=np.float32(blank_sep_penalty),
        alt_labels=alt_labels_arr,
        alt_is_nonblank=alt_is_nb_arr,
        alt_state_cost=alt_cost_arr,
        alt_prev1=alt_prev1_arr,
        alt_prev2=alt_prev2_arr,
        alt_entry_pen=alt_entry_pen_arr,
        alt_tok_ref=alt_tok_ref_arr,
        alt_merge_prev1=alt_merge_prev1_arr,
        alt_merge_prev2=alt_merge_prev2_arr,
    )

    path, final_score = _run_decoder(decoder, em_np, flat_tokens, decoder_kwargs)
    if not np.isfinite(final_score) or final_score <= np.float32(-1.0e30):
        raise NoCTCPathError(f"CTC 无可达终态（{len(em_np)} 帧，{len(flat_tokens)} 个主音素）")

    grouped_spans: List[List[TokenSpan]] = []
    token_cursor = 0
    total_tokens = flat_tokens.shape[0]
    has_alt_visited = bool(compiled_branches) and bool(np.any(path >= states_n))

    if has_alt_visited:
        # 存在分支跳转时 path 非全局单调，不可用 np.sort(path) 求帧下标；
        # 按真实帧下标直接统计各主非空音素状态的首末帧。
        lo = np.zeros(total_tokens, dtype=np.int64)
        hi = np.zeros(total_tokens, dtype=np.int64)
        hit_mask = np.zeros(total_tokens, dtype=bool)
        main_frames = np.flatnonzero(path < states_n)
        main_states = path[main_frames]
        nb_sel = (main_states & 1) == 1
        main_nb_frames = main_frames[nb_sel]
        if main_nb_frames.size > 0:
            main_toks = main_states[nb_sel] >> 1
            hi[main_toks] = main_nb_frames + 1
            lo[main_toks[::-1]] = main_nb_frames[::-1]
            hit_mask[main_toks] = True
        sorted_path = None
    else:
        wanted = 2 * np.arange(total_tokens, dtype=np.int64) + 1
        sorted_path = np.sort(path)
        lo = np.searchsorted(sorted_path, wanted, side="left")
        hi = np.searchsorted(sorted_path, wanted, side="right")
        hit_mask = hi > lo
        main_frames = None
        main_states = None

    alt_tok_override: Dict[int, _AlternativeSpan] = {}
    if has_alt_visited:
        for cb in compiled_branches:
            s_lo = cb["s_lo"]
            s_hi = cb["s_hi"]
            hit_frames = np.flatnonzero((path >= s_lo) & (path < s_hi))
            if hit_frames.size == 0:
                continue
            nb_mask = alt_is_nb_arr[path[hit_frames] - states_n] != 0
            nb_frames = hit_frames[nb_mask]
            if nb_frames.size == 0:
                continue
            f_st = int(nb_frames[0])
            f_en = int(nb_frames[-1]) + 1
            frame_lbls = alt_labels_arr[path[nb_frames] - states_n]
            avg_sc = float(np.mean(em_np[nb_frames, frame_lbls]))
            t_st = cb["tok_start"]
            t_en = cb["tok_end"]
            n_prim = t_en - t_st
            # 以状态而非标签分组，保留由 blank 隔开的同音素，不让 blank 参与声道评分。
            cuts = np.flatnonzero(np.diff(path[nb_frames])) + 1
            phones = tuple(
                (int(frame_lbls[i]), int(nb_frames[i]), int(nb_frames[j - 1]) + 1)
                for i, j in zip(np.r_[0, cuts], np.r_[cuts, len(nb_frames)])
            )
            n_alt = len(phones)
            for k in range(n_prim):
                chunk = phones[k * n_alt // n_prim:(k + 1) * n_alt // n_prim]
                if n_alt >= n_prim:
                    sk, ek = chunk[0][1], chunk[-1][2]
                else:
                    # 短读音仅为显示平分时间，真实音素只计一次。
                    sk = f_st + k * (f_en - f_st) // n_prim
                    ek = max(sk + 1, f_st + (k + 1) * (f_en - f_st) // n_prim)
                alt_tok_override[t_st + k] = _AlternativeSpan(
                    int(flat_tokens[t_st + k]), sk, ek, avg_sc, chunk
                )
            hit_mask[t_st:t_en] = True
            if chosen_alts_out is not None and not cb["branch"].get("is_alias", False):
                br_meta = cb["branch"]
                chosen_alts_out.append({
                    "clause_idx": br_meta.get("clause_idx"),
                    "surface": br_meta.get("surface", ""),
                    "primary": br_meta.get("primary", ""),
                    "alt": br_meta.get("alt", ""),
                    "start_frame": f_st,
                    "end_frame": f_en,
                    "score": avg_sc,
                })

    for line in targets:
        line_spans = []
        for tok in line:
            state_idx = 2 * token_cursor + 1
            if token_cursor in alt_tok_override:
                line_spans.append(alt_tok_override[token_cursor])
                token_cursor += 1
                continue
            if hit_mask[token_cursor]:
                st = int(lo[token_cursor])
                en = int(hi[token_cursor])
                avg_score = float(np.mean(em_np[st:en, tok]))
            else:
                if has_alt_visited and main_states is not None and main_states.size > 0:
                    pos = int(np.searchsorted(main_states, state_idx, side="left"))
                    st = int(main_frames[pos]) if pos < len(main_frames) else 0
                elif sorted_path is not None:
                    pos = int(np.searchsorted(sorted_path, state_idx, side="left"))
                    st = pos if pos < len(sorted_path) else 0
                else:
                    st = 0
                en = min(em_np.shape[0], st + 1)
                avg_score = float(em_np[st, tok])
            line_spans.append(TokenSpan(token=int(tok), start=st, end=en, score=avg_score))
            token_cursor += 1
        grouped_spans.append(line_spans)

    return grouped_spans, np.array(path, copy=True), float(final_score), np.array(hit_mask, copy=True)


class ConstrainedCTCAligner:

    def __init__(
        self,
        blank: int = 0,
        nasal_token_id: int = 4,
        subclause_blank_penalty: float = 0.080,
        subclause_blank_free_sec: float = 1.0,
        subclause_blank_max_tokens: int = 3,
        disable_subclause_lt3: bool = False,
        intra_blank_penalty: float = 0.015,
        min_phonemes_for_penalty: int = 10,
        frame_sec: float = FRAME_SEC,
        n_pure_continuation_penalty: float = 0.20,
        n_pure_continuation_lookahead_frames: int = 4,
        n_pure_continuation_drop_threshold: float = 1.0,
        n_pure_continuation_drop_ramp: float = 2.0,
        **kwargs,
    ):
        self.blank = int(blank)
        self.frame_sec = float(frame_sec)
        self.nasal_token_id = int(kwargs.get("nasal_token_id", nasal_token_id))
        self.n_pure_continuation_penalty = float(kwargs.get("n_pure_continuation_penalty", n_pure_continuation_penalty))
        self.n_pure_continuation_lookahead_frames = int(kwargs.get("n_pure_continuation_lookahead_frames", n_pure_continuation_lookahead_frames))
        self.n_pure_continuation_drop_threshold = float(kwargs.get("n_pure_continuation_drop_threshold", n_pure_continuation_drop_threshold))
        self.n_pure_continuation_drop_ramp = float(kwargs.get("n_pure_continuation_drop_ramp", n_pure_continuation_drop_ramp))
        if self.n_pure_continuation_lookahead_frames < 1:
            raise ValueError("n continuation lookahead must be at least one frame")

        self.intra_blank_penalty = float(intra_blank_penalty)
        self.disable_subclause_lt3 = bool(disable_subclause_lt3)
        self.min_phonemes_for_penalty = int(min_phonemes_for_penalty)
        self.subclause_blank_penalty = float(kwargs.get("subclause_blank_penalty", subclause_blank_penalty))
        self.subclause_blank_free_sec = float(kwargs.get("subclause_blank_free_sec", subclause_blank_free_sec))
        self.subclause_blank_max_tokens = int(kwargs.get("subclause_blank_max_tokens", subclause_blank_max_tokens))
        self.subclause_blank_free_frames = (
            int(round(self.subclause_blank_free_sec / self.frame_sec))
            if self.subclause_blank_free_sec > 0
            else 0
        )
        self._last_path: Optional[np.ndarray] = None
        self._last_viterbi_score: float = 0.0
        self._last_hit_mask: Optional[np.ndarray] = None
        self._last_chosen_alts: List[Dict[str, Any]] = []

    def __call__(
        self,
        emission: Any,
        targets: List[List[int]],
        blank_punct_mask: Optional[Any] = None,
        speech_frame_mask: Optional[Any] = None,
        line_group: Optional[Any] = None,
        head_token_silence_end: Optional[Any] = None,
        head_token_silence_penalty: Optional[Any] = None,
        head_standalone_n_flag: Optional[Any] = None,
        ono_token_mask: Optional[Any] = None,
        ono_score_scale: float = 1.0,
        filler_blank_mask: Optional[Any] = None,
        filler_frame_logp: Optional[Any] = None,
        skip_prev_state: Optional[Any] = None,
        skip_penalty: Optional[Any] = None,
        min_blank_sep_frames: Optional[Any] = None,
        sep_phoneme_id: Optional[Any] = None,
        phone_continuing_mask: Optional[Any] = None,
        blank_sep_penalty: float = 0.0,
        alt_branches: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> List[List[TokenSpan]]:
        """执行分类约束全局对齐 返回与 torchaudio aligner 一致的 List[List[TokenSpan]]."""
        chosen_alts: List[Dict[str, Any]] = []
        grouped_spans, path_copy, final_score, hit_mask = _decode_and_group_spans(
            decoder=_viterbi_phoneme_category_duration,
            emission=emission,
            targets=targets,
            blank=self.blank,
            nasal_token_id=self.nasal_token_id,
            intra_blank_penalty=self.intra_blank_penalty,
            min_phonemes_for_penalty=self.min_phonemes_for_penalty,
            subclause_blank_penalty=self.subclause_blank_penalty,
            subclause_blank_free_frames=self.subclause_blank_free_frames,
            subclause_blank_max_tokens=self.subclause_blank_max_tokens,
            disable_subclause_lt3=self.disable_subclause_lt3,
            n_pure_continuation_penalty=self.n_pure_continuation_penalty,
            n_pure_continuation_lookahead_frames=self.n_pure_continuation_lookahead_frames,
            n_pure_continuation_drop_threshold=self.n_pure_continuation_drop_threshold,
            n_pure_continuation_drop_ramp=self.n_pure_continuation_drop_ramp,
            blank_punct_mask=blank_punct_mask,
            speech_frame_mask=speech_frame_mask,
            line_group=line_group,
            head_token_silence_end=head_token_silence_end,
            head_token_silence_penalty=head_token_silence_penalty,
            head_standalone_n_flag=head_standalone_n_flag,
            ono_token_mask=ono_token_mask,
            ono_score_scale=ono_score_scale,
            filler_blank_mask=filler_blank_mask,
            filler_frame_logp=filler_frame_logp,
            skip_prev_state=skip_prev_state,
            skip_penalty=skip_penalty,
            min_blank_sep_frames=min_blank_sep_frames,
            sep_phoneme_id=sep_phoneme_id,
            phone_continuing_mask=phone_continuing_mask,
            blank_sep_penalty=blank_sep_penalty,
            alt_branches=alt_branches,
            chosen_alts_out=chosen_alts,
            validate_head_shapes=True,
        )
        self._last_path = path_copy
        self._last_viterbi_score = final_score
        self._last_hit_mask = hit_mask
        self._last_chosen_alts = chosen_alts
        return grouped_spans
