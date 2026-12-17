# -*- coding: utf-8 -*-
"""FA-ASMR V2 — 顶层磁盘缓存 Numba Viterbi 核（parallel / nogil 双核严格同源）。

为什么独立顶层定义：
- 工厂闭包内联定义的 @njit(cache=True) 在 Numba/Python 3.12 下会触发缓存文件同名碰撞与
  _numba_unpickle 损坏；拆成两个无默认 ndarray 参数的顶层 @njit(cache=True) 函数后，
  各自拥有独立 .nbi/.nbc 磁盘缓存键，二次启动冷编译耗时从 ~10s 降至 <0.5s。
- 两核函数体仅在主链循环 parallel=True (prange) vs nogil=True (range) 处不同，
  由 tests/test_unified_decoder_sep.py 中的 AST 一致性断言强制保证永不漂移。
"""

from __future__ import annotations

import numpy as np

try:
    from numba import njit, prange
    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False

if _HAS_NUMBA:

    @njit(cache=True, fastmath=True, parallel=True)
    def _viterbi_unified_parallel_core(
        emission: np.ndarray,  # (T, num_classes) float32 log-probabilities
        tokens: np.ndarray,  # (L,) int32 target token sequence
        blank_cost: np.ndarray,  # (L+1,) float32 每个 blank 状态每帧的成本
        speech_frame_mask: np.ndarray,  # (T,) uint8 清晰语音帧掩码
        subclause_blank_cost: np.ndarray,
        subclause_blank_free_frames: int,
        head_token_silence_end: np.ndarray,
        head_token_silence_penalty: np.ndarray,
        blank: int,
        n_pure_token_mask: np.ndarray,
        n_pure_entry_penalty: np.ndarray,
        ono_token_mask: np.ndarray,
        ono_score_scale: float,
        filler_blank_mask: np.ndarray,
        filler_frame_logp: np.ndarray,
        skip_prev_state: np.ndarray,
        skip_penalty: np.ndarray,
        min_blank_sep_frames: np.ndarray,
        sep_phoneme_id: np.ndarray,
        phone_continuing_mask: np.ndarray,
        blank_sep_penalty: float,
        alt_labels: np.ndarray,
        alt_is_nonblank: np.ndarray,
        alt_state_cost: np.ndarray,
        alt_prev1: np.ndarray,
        alt_prev2: np.ndarray,
        alt_entry_pen: np.ndarray,
        alt_tok_ref: np.ndarray,
        alt_merge_prev1: np.ndarray,
        alt_merge_prev2: np.ndarray,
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

                    # 相邻备选读音可直接相接。重复音素和强制分隔仍须经过入口 blank。
                    if (is_nb_a and 0 < ps_a < states_main
                            and (not has_blank_sep or state_min_sep[ps_a] == 0)):
                        for m in range(2):
                            pm = alt_merge_prev1[ps_a] if m == 0 else alt_merge_prev2[ps_a]
                            if pm < 0 or labels[pm] == labels[sa]:
                                continue
                            vm = prev_dp[pm] - ent_a
                            if vm > b_val:
                                b_val = vm
                                b_move = 4 + m
                                b_d = 1
                                b_gap = prev_clause_gap[pm]
                                b_hguard = 0
                                if (has_head_token_silence_penalty and tok_a >= 0
                                        and head_token_silence_penalty[tok_a] > np.float32(0.0)):
                                    b_hguard = head_sil_end_t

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
            elif has_alt and (move == 4 or move == 5):
                # 备选首音素借用入口 blank 的汇合表，不消耗该 blank 帧。
                entry = curr_s if curr_s < states_main else int(alt_prev1[curr_s - states_main])
                curr_s = int(alt_merge_prev1[entry] if move == 4 else alt_merge_prev2[entry])
            if curr_s < 0:
                curr_s = 0
            path[t - 1] = curr_s

        return path, prev_dp[final_state]


    @njit(cache=True, fastmath=True, nogil=True)
    def _viterbi_unified_nogil_core(
        emission: np.ndarray,  # (T, num_classes) float32 log-probabilities
        tokens: np.ndarray,  # (L,) int32 target token sequence
        blank_cost: np.ndarray,  # (L+1,) float32 每个 blank 状态每帧的成本
        speech_frame_mask: np.ndarray,  # (T,) uint8 清晰语音帧掩码
        subclause_blank_cost: np.ndarray,
        subclause_blank_free_frames: int,
        head_token_silence_end: np.ndarray,
        head_token_silence_penalty: np.ndarray,
        blank: int,
        n_pure_token_mask: np.ndarray,
        n_pure_entry_penalty: np.ndarray,
        ono_token_mask: np.ndarray,
        ono_score_scale: float,
        filler_blank_mask: np.ndarray,
        filler_frame_logp: np.ndarray,
        skip_prev_state: np.ndarray,
        skip_penalty: np.ndarray,
        min_blank_sep_frames: np.ndarray,
        sep_phoneme_id: np.ndarray,
        phone_continuing_mask: np.ndarray,
        blank_sep_penalty: float,
        alt_labels: np.ndarray,
        alt_is_nonblank: np.ndarray,
        alt_state_cost: np.ndarray,
        alt_prev1: np.ndarray,
        alt_prev2: np.ndarray,
        alt_entry_pen: np.ndarray,
        alt_tok_ref: np.ndarray,
        alt_merge_prev1: np.ndarray,
        alt_merge_prev2: np.ndarray,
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
            for s in range(max_main):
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

                    # 相邻备选读音可直接相接。重复音素和强制分隔仍须经过入口 blank。
                    if (is_nb_a and 0 < ps_a < states_main
                            and (not has_blank_sep or state_min_sep[ps_a] == 0)):
                        for m in range(2):
                            pm = alt_merge_prev1[ps_a] if m == 0 else alt_merge_prev2[ps_a]
                            if pm < 0 or labels[pm] == labels[sa]:
                                continue
                            vm = prev_dp[pm] - ent_a
                            if vm > b_val:
                                b_val = vm
                                b_move = 4 + m
                                b_d = 1
                                b_gap = prev_clause_gap[pm]
                                b_hguard = 0
                                if (has_head_token_silence_penalty and tok_a >= 0
                                        and head_token_silence_penalty[tok_a] > np.float32(0.0)):
                                    b_hguard = head_sil_end_t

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
            elif has_alt and (move == 4 or move == 5):
                # 备选首音素借用入口 blank 的汇合表，不消耗该 blank 帧。
                entry = curr_s if curr_s < states_main else int(alt_prev1[curr_s - states_main])
                curr_s = int(alt_merge_prev1[entry] if move == 4 else alt_merge_prev2[entry])
            if curr_s < 0:
                curr_s = 0
            path[t - 1] = curr_s

        return path, prev_dp[final_state]

else:
    _viterbi_unified_parallel_core = None
    _viterbi_unified_nogil_core = None
