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
from typing import Any, Iterable, List, Optional, Sequence, Tuple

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

    def _build_unified_viterbi_kernel(use_parallel: bool):
        """生成统一 Viterbi 内核（单人用 parallel=True，多人/双视角并发用 nogil=True）。

        注意：工厂闭包内联定义的 @njit(parallel=True) 在 Numba/Python 3.12 下开启
        cache=True 会触发 numba.core.serialize._numba_unpickle 损坏（且与 nogil 闭包
        同号冲突）。统一使用 cache=False 进程内即时编译（约 1~1.5s），彻底杜绝缓存崩溃。
        """
        njit_kwargs = (
            dict(cache=False, fastmath=True, parallel=True)
            if use_parallel
            else dict(cache=False, fastmath=True, nogil=True)
        )

        @njit(**njit_kwargs)
        def _viterbi_unified_kernel_v4(
            emission: np.ndarray,          # (T, num_classes) float32 log-probabilities
            tokens: np.ndarray,            # (L,) int32 target token sequence
            blank_cost: np.ndarray,        # (L+1,) float32 每个 blank 状态每帧的成本
            speech_frame_mask: np.ndarray, # (T,) uint8 清晰语音帧掩码
            subclause_blank_cost: np.ndarray = np.empty(0, dtype=np.float32),
            subclause_blank_free_frames: int = 50,
            head_token_silence_end: np.ndarray = np.empty(0, dtype=np.int32),
            head_token_silence_penalty: np.ndarray = np.empty(0, dtype=np.float32),
            blank: int = 0,
            n_pure_token_mask: np.ndarray = np.empty(0, dtype=np.uint8),
            n_pure_entry_penalty: np.ndarray = np.empty(0, dtype=np.float32),
            ono_token_mask: np.ndarray = np.empty(0, dtype=np.uint8),
            ono_score_scale: float = 1.0,
            filler_blank_mask: np.ndarray = np.empty(0, dtype=np.uint8),
            filler_frame_logp: np.ndarray = np.empty(0, dtype=np.float32),
            skip_prev_state: np.ndarray = np.empty(0, dtype=np.int32),
            skip_penalty: np.ndarray = np.empty(0, dtype=np.float32),
            min_blank_sep_frames: np.ndarray = np.empty(0, dtype=np.int32),
            sep_phoneme_id: np.ndarray = np.empty(0, dtype=np.int32),
            phone_continuing_mask: np.ndarray = np.empty((0, 0), dtype=np.uint8),
            blank_sep_penalty: float = 0.0,
            alt_labels: np.ndarray = np.empty(0, dtype=np.int32),
            alt_is_nonblank: np.ndarray = np.empty(0, dtype=np.uint8),
            alt_state_cost: np.ndarray = np.empty(0, dtype=np.float32),
            alt_prev1: np.ndarray = np.empty(0, dtype=np.int32),
            alt_prev2: np.ndarray = np.empty(0, dtype=np.int32),
            alt_entry_pen: np.ndarray = np.empty(0, dtype=np.float32),
            alt_tok_ref: np.ndarray = np.empty(0, dtype=np.int32),
            alt_merge_prev1: np.ndarray = np.empty(0, dtype=np.int32),
            alt_merge_prev2: np.ndarray = np.empty(0, dtype=np.int32),
        ):
            frames = emission.shape[0]
            token_count = tokens.shape[0]
            states_main = token_count * 2 + 1
            n_alt = alt_labels.size
            has_alt = (
                n_alt > 0
                and alt_is_nonblank.size == n_alt
                and alt_state_cost.size == n_alt
                and alt_prev1.size == n_alt
                and alt_prev2.size == n_alt
                and alt_entry_pen.size == n_alt
                and alt_tok_ref.size == n_alt
                and alt_merge_prev1.size == states_main
                and alt_merge_prev2.size == states_main
            )
            states = states_main + n_alt if has_alt else states_main

            labels = np.empty(states, dtype=np.int32)
            state_cost = np.zeros(states, dtype=np.float32)
            state_sub_cost = np.zeros(states_main, dtype=np.float32)
            state_is_filler = np.zeros(states_main, dtype=np.uint8)
            state_min_sep = np.zeros(states_main, dtype=np.int32)
            state_sep_pid = np.full(states_main, -1, dtype=np.int32)

            has_speech_mask = speech_frame_mask.size > 0
            has_n_pure_penalty = bool(n_pure_token_mask.any()) and n_pure_entry_penalty.size > 0
            has_ono_scale = bool(ono_token_mask.any()) and ono_score_scale != 1.0
            has_sub_cost = subclause_blank_cost.size > 0
            has_head_token_silence_penalty = (
                head_token_silence_end.size > 0 and head_token_silence_penalty.size > 0
            )
            has_filler_blank = (
                filler_blank_mask.size == (token_count + 1)
                and filler_frame_logp.size == frames
                and bool(filler_blank_mask.any())
            )
            has_skip = (
                skip_prev_state.size == states_main
                and skip_penalty.size == states_main
                and bool((skip_prev_state >= 0).any())
            )
            has_blank_sep = (
                min_blank_sep_frames.size == (token_count + 1)
                and blank_sep_penalty > 0.0
                and bool((min_blank_sep_frames > 0).any())
            )
            has_sep_pid = (
                has_blank_sep
                and sep_phoneme_id.size == (token_count + 1)
                and phone_continuing_mask.shape[0] == frames
                and phone_continuing_mask.shape[1] == emission.shape[1]
            )

            for state in range(states_main):
                if (state & 1) == 0:
                    blank_idx = state >> 1
                    labels[state] = blank
                    state_cost[state] = blank_cost[blank_idx]
                    if has_sub_cost:
                        state_sub_cost[state] = subclause_blank_cost[blank_idx]
                    if has_filler_blank:
                        state_is_filler[state] = filler_blank_mask[blank_idx]
                    if has_blank_sep:
                        state_min_sep[state] = min_blank_sep_frames[blank_idx]
                    if has_sep_pid:
                        state_sep_pid[state] = sep_phoneme_id[blank_idx]
                else:
                    labels[state] = tokens[state >> 1]

            if has_alt:
                for k in range(n_alt):
                    s_alt = states_main + k
                    labels[s_alt] = alt_labels[k]
                    state_cost[s_alt] = alt_state_cost[k]

            neg_inf = np.float32(-1.0e30)
            prev_dp = np.full(states, neg_inf, dtype=np.float32)
            curr_dp = np.full(states, neg_inf, dtype=np.float32)
            prev_dur = np.zeros(states, dtype=np.int32)
            curr_dur = np.zeros(states, dtype=np.int32)
            prev_clause_gap = np.zeros(states, dtype=np.int32)
            curr_clause_gap = np.zeros(states, dtype=np.int32)
            prev_sep = np.zeros(states_main, dtype=np.int32)
            curr_sep = np.zeros(states_main, dtype=np.int32)

            # 4-bit packed moves: 0 (stay), 1 (prev1), 2 (prev2), 3 (skip), 4 (merge1), 5 (merge2)
            back = np.zeros(((frames + 1) // 2, states), dtype=np.uint8)

            # Frame 0 初始化
            is_speech_0 = (speech_frame_mask[0] != 0) if has_speech_mask else True
            c0 = state_cost[0] if is_speech_0 else np.float32(0.0)
            b0_emit = emission[0, blank]
            if has_filler_blank and state_is_filler[0] != 0:
                if filler_frame_logp[0] > b0_emit:
                    b0_emit = filler_frame_logp[0]
            prev_dp[0] = b0_emit - c0
            prev_dur[0] = 1
            if has_blank_sep:
                prev_sep[0] = 1

            if states_main > 1:
                prev_dp[1] = emission[0, labels[1]]
                if has_ono_scale and ono_token_mask[0]:
                    prev_dp[1] = prev_dp[1] * np.float32(ono_score_scale)
                if has_n_pure_penalty and n_pure_token_mask[0]:
                    prev_dp[1] -= n_pure_entry_penalty[0]
                prev_dur[1] = 1

            if has_alt:
                for k in range(n_alt):
                    if alt_is_nonblank[k] != 0 and alt_prev1[k] == 0:
                        s_alt = states_main + k
                        prev_dp[s_alt] = emission[0, alt_labels[k]] - alt_entry_pen[k]
                        prev_dur[s_alt] = 1

            sep_pen_f32 = np.float32(blank_sep_penalty)

            for t in range(1, frames):
                max_main = states_main if (has_skip or has_alt) else min(states_main, 2 * t + 2)
                is_speech = (speech_frame_mask[t] != 0) if has_speech_mask else True
                em_row = emission[t]
                # 显式把循环不变量 arr[t] 提前到 prange 外并加守卫：
                # Numba parallel=True (parfor) 会把 prange 内的 arr[t] 无视 if has_* 提前提升，
                # 传入空数组 np.empty(0) 时在长音频 (T>30000) 会越界触发 0xC0000005 段错误。
                n_pure_pen_t = n_pure_entry_penalty[t] if has_n_pure_penalty else np.float32(0.0)
                head_sil_end_t = head_token_silence_end[t] if has_head_token_silence_penalty else np.int32(0)
                filler_logp_t = filler_frame_logp[t] if has_filler_blank else neg_inf

                # Loop 1: 主链状态 (0 .. max_main - 1)，纯寄存器索引 + 并行 prange，杜绝 parfor 对 alt 下标越界
                for s in prange(max_main):
                    si = np.int64(s)
                    is_nonblank = (si & 1) != 0
                    is_blank = not is_nonblank
                    tok_i = (si >> 1) if is_nonblank else np.int64(-1)
                    ps = si - 1
                    ps2 = (si - 2) if (si > 1 and is_nonblank and labels[si] != labels[si - 2]) else np.int64(-1)

                    # --- Move 0: 自循环 (s -> s) ---
                    best_val = prev_dp[si]
                    best_move = 0
                    best_clause_gap = prev_clause_gap[si]
                    best_head_guard_end = prev_clause_gap[si]
                    best_d = prev_dur[si] + 1
                    best_sep = prev_sep[si] if has_blank_sep else 0

                    # --- Move 1: 从上一状态进入 ---
                    if ps >= 0:
                        val1 = prev_dp[ps]
                        if has_n_pure_penalty and is_nonblank and n_pure_token_mask[tok_i]:
                            val1 -= n_pure_pen_t
                        if has_blank_sep and is_nonblank:
                            req_sep = state_min_sep[ps]
                            if req_sep > 0:
                                got_sep = prev_sep[ps]
                                if got_sep < req_sep:
                                    val1 -= np.float32(req_sep - got_sep) * sep_pen_f32
                        m1_clause_gap = prev_clause_gap[ps]
                        m1_head_guard_end = prev_clause_gap[ps]
                        if has_head_token_silence_penalty:
                            if is_blank:
                                next_token = si >> 1
                                if (next_token < token_count
                                        and head_token_silence_penalty[next_token] > np.float32(0.0)):
                                    m1_head_guard_end = head_sil_end_t
                                else:
                                    m1_head_guard_end = 0
                            elif (head_token_silence_penalty[tok_i] <= np.float32(0.0)
                                  or m1_head_guard_end <= t):
                                m1_head_guard_end = 0

                        if val1 > best_val:
                            best_val = val1
                            best_move = 1
                            best_d = 1
                            best_clause_gap = m1_clause_gap
                            best_head_guard_end = m1_head_guard_end
                            best_sep = 0

                    # --- Move 2: 跳过中间 Blank 进入 ---
                    if ps2 >= 0:
                        val2 = prev_dp[ps2]
                        if has_n_pure_penalty and is_nonblank and n_pure_token_mask[tok_i]:
                            val2 -= n_pure_pen_t
                        if has_blank_sep:
                            req_sep2 = state_min_sep[si - 1]
                            if req_sep2 > 0:
                                val2 -= np.float32(req_sep2) * sep_pen_f32
                        m2_clause_gap = prev_clause_gap[ps2]
                        m2_head_guard_end = 0
                        if (has_head_token_silence_penalty
                                and head_token_silence_penalty[tok_i] > np.float32(0.0)):
                            m2_head_guard_end = head_sil_end_t

                        if val2 > best_val:
                            best_val = val2
                            best_move = 2
                            best_d = 1
                            best_clause_gap = m2_clause_gap
                            best_head_guard_end = m2_head_guard_end
                            best_sep = 0

                    # --- Move 3: 易错拟声/未录子句整句跳过弧 ---
                    if has_skip and is_blank:
                        ps3 = skip_prev_state[si]
                        if ps3 >= 0:
                            val3 = prev_dp[ps3] - skip_penalty[si]
                            if val3 > best_val:
                                best_val = val3
                                best_move = 3
                                best_d = prev_dur[ps3] + 1
                                best_clause_gap = prev_clause_gap[ps3]
                                best_head_guard_end = prev_clause_gap[ps3]
                                best_sep = state_min_sep[si] if has_blank_sep else 0

                    # --- Move 4 / 5: 多音字备选读音分支汇合 (支持最多 2 条并行备选) ---
                    if has_alt:
                        pm1 = alt_merge_prev1[si]
                        if pm1 >= 0:
                            val4 = prev_dp[pm1]
                            if has_n_pure_penalty and is_nonblank and n_pure_token_mask[tok_i]:
                                val4 -= n_pure_pen_t
                            m4_clause_gap = prev_clause_gap[pm1]
                            m4_head_guard_end = 0
                            if has_head_token_silence_penalty:
                                if is_blank:
                                    next_token = si >> 1
                                    if (next_token < token_count
                                            and head_token_silence_penalty[next_token] > np.float32(0.0)):
                                        m4_head_guard_end = head_sil_end_t
                                elif head_token_silence_penalty[tok_i] > np.float32(0.0):
                                    m4_head_guard_end = head_sil_end_t
                            if val4 > best_val:
                                best_val = val4
                                best_move = 4
                                best_d = 1
                                best_clause_gap = m4_clause_gap
                                best_head_guard_end = m4_head_guard_end
                                best_sep = 0

                        pm2 = alt_merge_prev2[si]
                        if pm2 >= 0:
                            val5 = prev_dp[pm2]
                            if has_n_pure_penalty and is_nonblank and n_pure_token_mask[tok_i]:
                                val5 -= n_pure_pen_t
                            m5_clause_gap = prev_clause_gap[pm2]
                            m5_head_guard_end = 0
                            if has_head_token_silence_penalty:
                                if is_blank:
                                    next_token = si >> 1
                                    if (next_token < token_count
                                            and head_token_silence_penalty[next_token] > np.float32(0.0)):
                                        m5_head_guard_end = head_sil_end_t
                                elif head_token_silence_penalty[tok_i] > np.float32(0.0):
                                    m5_head_guard_end = head_sil_end_t
                            if val5 > best_val:
                                best_val = val5
                                best_move = 5
                                best_d = 1
                                best_clause_gap = m5_clause_gap
                                best_head_guard_end = m5_head_guard_end
                                best_sep = 0

                    # 更新当前帧在 blank 态累积的「有效声学分隔帧数」
                    if has_blank_sep:
                        if is_blank:
                            req_here = state_min_sep[si]
                            if req_here > 0:
                                pid = state_sep_pid[si]
                                is_unbroken = False
                                if has_sep_pid and pid >= 0:
                                    is_unbroken = (phone_continuing_mask[t, pid] != 0)
                                if not is_unbroken and best_sep < req_here:
                                    best_sep += 1
                            curr_sep[si] = best_sep
                        else:
                            curr_sep[si] = 0

                    sub_c = np.float32(0.0)
                    if is_blank and state_sub_cost[si] > 0.0:
                        if best_d > subclause_blank_free_frames:
                            sub_c = state_sub_cost[si]

                    c = (state_cost[si] if is_speech else np.float32(0.0)) + (
                        sub_c if (is_speech or not has_filler_blank) else np.float32(0.0)
                    )
                    position_c = np.float32(0.0)
                    if (has_head_token_silence_penalty and is_nonblank
                            and best_head_guard_end > t):
                        position_c += head_token_silence_penalty[tok_i]

                    frame_value = em_row[labels[si]]
                    if has_filler_blank and is_blank and state_is_filler[si] != 0:
                        if filler_logp_t > frame_value:
                            frame_value = filler_logp_t
                    if has_ono_scale and is_nonblank and ono_token_mask[tok_i]:
                        frame_value = frame_value * np.float32(ono_score_scale)

                    curr_dp[si] = best_val + frame_value - c - position_c
                    curr_dur[si] = best_d
                    if has_head_token_silence_penalty:
                        curr_clause_gap[si] = best_head_guard_end
                    else:
                        curr_clause_gap[si] = best_clause_gap

                    if best_move > 0:
                        back[t >> 1, si] |= np.uint8(best_move << ((t & 1) << 2))

                if max_main < states_main:
                    curr_dp[max_main:states_main] = neg_inf
                    curr_dur[max_main:states_main] = 0
                    curr_clause_gap[max_main:states_main] = 0
                    if has_blank_sep:
                        curr_sep[max_main:states_main] = 0

                # Loop 2: 多音字备选分支状态 (states_main .. states - 1)，仅占 <5% 状态，独立循环零风险
                if has_alt:
                    for ak in range(n_alt):
                        sa = states_main + ak
                        is_nb_a = alt_is_nonblank[ak] != 0
                        tok_a = np.int64(alt_tok_ref[ak])
                        ent_a = alt_entry_pen[ak]
                        ps_a = np.int64(alt_prev1[ak])
                        ps2_a = np.int64(alt_prev2[ak])

                        b_val = prev_dp[sa]
                        b_move = 0
                        b_gap = prev_clause_gap[sa]
                        b_hguard = prev_clause_gap[sa]
                        b_d = prev_dur[sa] + 1

                        if ps_a >= 0:
                            v1 = prev_dp[ps_a] - ent_a
                            if has_blank_sep and is_nb_a and ps_a < states_main:
                                req_s = state_min_sep[ps_a]
                                if req_s > 0:
                                    got_s = prev_sep[ps_a]
                                    if got_s < req_s:
                                        v1 -= np.float32(req_s - got_s) * sep_pen_f32
                            g1 = prev_clause_gap[ps_a]
                            hg1 = prev_clause_gap[ps_a]
                            if has_head_token_silence_penalty:
                                if (not is_nb_a
                                        or tok_a < 0
                                        or head_token_silence_penalty[tok_a] <= np.float32(0.0)
                                        or hg1 <= t):
                                    hg1 = 0
                            if v1 > b_val:
                                b_val = v1
                                b_move = 1
                                b_d = 1
                                b_gap = g1
                                b_hguard = hg1

                        if ps2_a >= 0:
                            v2 = prev_dp[ps2_a] - ent_a
                            g2 = prev_clause_gap[ps2_a]
                            hg2 = 0
                            if (has_head_token_silence_penalty
                                    and is_nb_a
                                    and tok_a >= 0
                                    and head_token_silence_penalty[tok_a] > np.float32(0.0)):
                                hg2 = head_sil_end_t
                            if v2 > b_val:
                                b_val = v2
                                b_move = 2
                                b_d = 1
                                b_gap = g2
                                b_hguard = hg2

                        ca = state_cost[sa] if is_speech else np.float32(0.0)
                        pos_ca = np.float32(0.0)
                        if (has_head_token_silence_penalty and is_nb_a
                                and tok_a >= 0
                                and b_hguard > t):
                            pos_ca += head_token_silence_penalty[tok_a]

                        curr_dp[sa] = b_val + em_row[labels[sa]] - ca - pos_ca
                        curr_dur[sa] = b_d
                        curr_clause_gap[sa] = b_hguard if has_head_token_silence_penalty else b_gap
                        if b_move > 0:
                            back[t >> 1, sa] |= np.uint8(b_move << ((t & 1) << 2))

                prev_dp, curr_dp = curr_dp, prev_dp
                prev_dur, curr_dur = curr_dur, prev_dur
                prev_clause_gap, curr_clause_gap = curr_clause_gap, prev_clause_gap
                if has_blank_sep:
                    prev_sep, curr_sep = curr_sep, prev_sep

            # 回溯最优路径
            final_state = states_main - 1 if prev_dp[states_main - 1] >= prev_dp[states_main - 2] else states_main - 2
            if has_alt:
                tc1 = alt_merge_prev1[states_main - 1]
                if tc1 >= 0 and prev_dp[tc1] > prev_dp[final_state]:
                    final_state = tc1
                tc2 = alt_merge_prev2[states_main - 1]
                if tc2 >= 0 and prev_dp[tc2] > prev_dp[final_state]:
                    final_state = tc2

            path = np.empty(frames, dtype=np.int32)
            path[frames - 1] = final_state
            curr_s = final_state

            for t in range(frames - 1, 0, -1):
                move = (int(back[t >> 1, curr_s]) >> ((t & 1) << 2)) & 0xF
                if move == 0:
                    pass
                elif move == 1:
                    if curr_s < states_main:
                        curr_s = curr_s - 1
                    else:
                        curr_s = int(alt_prev1[curr_s - states_main])
                elif move == 2:
                    if curr_s < states_main:
                        curr_s = curr_s - 2
                    else:
                        curr_s = int(alt_prev2[curr_s - states_main])
                elif has_skip and move == 3:
                    curr_s = int(skip_prev_state[curr_s])
                elif has_alt and move == 4:
                    curr_s = int(alt_merge_prev1[curr_s])
                elif has_alt and move == 5:
                    curr_s = int(alt_merge_prev2[curr_s])
                if curr_s < 0:
                    curr_s = 0
                path[t - 1] = curr_s

            return path, prev_dp[final_state]

        return _viterbi_unified_kernel_v4

    _viterbi_unified_parallel = _build_unified_viterbi_kernel(use_parallel=True)
    _viterbi_unified_nogil = _build_unified_viterbi_kernel(use_parallel=False)
    _viterbi_phoneme_category_duration = _viterbi_unified_parallel

else:

    def _viterbi_unified_parallel(*args, **kwargs):
        raise RuntimeError("Numba is required for ConstrainedCTCAligner")

    def _viterbi_unified_nogil(*args, **kwargs):
        raise RuntimeError("Numba is required for MultiSpeakerCTCAligner")

    _viterbi_phoneme_category_duration = _viterbi_unified_parallel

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

    # 若备选读音分支胜出，将分支真实帧范围与声学得分等比例回映射到对应主 token 槽位
    alt_tok_override: Dict[int, Tuple[int, int, float]] = {}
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
            span_len = max(1, f_en - f_st)
            for k in range(n_prim):
                sk = f_st + (k * span_len) // n_prim
                ek = f_st + ((k + 1) * span_len) // n_prim
                if ek <= sk:
                    ek = min(em_np.shape[0], sk + 1)
                alt_tok_override[t_st + k] = (int(sk), int(ek), avg_sc)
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
                st, en, avg_score = alt_tok_override[token_cursor]
            elif hit_mask[token_cursor]:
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
