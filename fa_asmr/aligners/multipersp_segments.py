# -*- coding: utf-8 -*-
"""FA-ASMR V2 — 多视角主/客视角分块归属、单声源并发修复与 Δt 局部检索。"""
from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from fa_asmr.aligners.align_acoustic import FRAME_SEC
from fa_asmr.aligners.align_utils import _format_time
from fa_asmr.aligners.multipersp_acoustic import (
    _AudioSoloChecker,
    _active_phoneme_sim,
    _get_tokenizer_dict,
    _is_pure_sfx_clause,
    _norm_spk,
    _unmasked_clause_mean_score,
    slice_ctc_verify_clause,
)
from fa_asmr.aligners.multipersp_dt import (
    batch_utterance_local_dt_z_fft,
    eval_dt_curve,
)
from fa_asmr.aligners.multispeaker_acoustic import (
    _align_subset_clauses,
    _clause_summary,
)

# ══════════════════════════════════════════════════════════════════════════
#  1.5 单侧 UNSYNCED 独有剪辑段识别 (Unilateral Exclusive-Cut Detection)
# ══════════════════════════════════════════════════════════════════════════

def _detect_unilateral_unsynced_clauses(
    c_list: Sequence[int],
    probe_tgt_spk: Dict[int, List[Dict[str, Any]]],
    probe_oth_spk: Dict[int, List[Dict[str, Any]]],
    other_side: str,
    sim_segs: Sequence[Dict[str, Any]],
    tokens_all: Sequence[Sequence[str]],
    onos_all: Sequence[int],
    min_anchor_run: int = 4,
) -> List[int]:
    """检测明确属于对侧 UNSYNCED 独有剪辑区间的连续台词块（本侧物理上被剪掉的内容）。

    当对侧存在未落入任何 Step 1 `sim_segs` 的独有剪辑段、且该段内台词在对侧清晰对齐
    而本侧对齐失败/低分时，首轮全量单调探针会被迫把这些不存在的台词强塞进本侧时间轴，
    进而把后续真实台词整体挤偏数十秒。返回需在本侧干净重探针时剔除的 clause 索引列表。
    """
    n_c = len(c_list)
    if not sim_segs or n_c < min_anchor_run:
        return []

    st_key, en_key = ("B_st", "B_en") if other_side == "B" else ("A_st", "A_en")
    oth_segs = [(float(s[st_key]), float(s[en_key])) for s in sim_segs]

    def _in_synced(t_sec: float) -> bool:
        return any(st <= t_sec <= en for st, en in oth_segs)

    anchor_k = np.zeros(n_c, dtype=bool)
    unsynced_oth = np.zeros(n_c, dtype=bool)

    for k, ci in enumerate(c_list):
        io = _clause_summary(probe_oth_spk[ci])
        if io["skipped"] or io["dur"] <= 0.05:
            continue
        t_oth = 0.5 * (float(io["st"]) + float(io["en"]))
        if _in_synced(t_oth):
            continue
        unsynced_oth[k] = True
        if onos_all[ci] != 0 or len(tokens_all[ci]) < 2:
            continue
        if float(io["score"]) < -3.15:
            continue
        it = _clause_summary(probe_tgt_spk[ci])
        if (
            it["skipped"]
            or float(it["score"]) <= -3.45
            or (float(io["score"]) - float(it["score"])) >= 1.20
        ):
            anchor_k[k] = True

    # 聚类连续的对侧独有锚点（允许中间夹杂少量拟声/短弱句）
    runs: List[List[int]] = []
    for k in range(n_c):
        if not anchor_k[k]:
            continue
        if runs:
            pk = runs[-1][-1]
            non_anch_sem = sum(
                1 for j in range(pk + 1, k)
                if onos_all[c_list[j]] == 0 and len(tokens_all[c_list[j]]) >= 2 and not anchor_k[j]
            )
            if (k - pk) <= 8 and non_anch_sem <= 2:
                runs[-1].append(k)
                continue
        runs.append([k])

    excl_mask = np.zeros(n_c, dtype=bool)
    for run in runs:
        if len(run) < min_anchor_run:
            continue
        ks, ke = run[0], run[-1]
        # 向块两侧轻微扩展覆盖紧邻的同区 UNSYNCED 拟声/过渡句
        while ks > 0 and unsynced_oth[ks - 1]:
            ks -= 1
        while ke + 1 < n_c and unsynced_oth[ke + 1]:
            ke += 1
        excl_mask[ks : ke + 1] = True

    # 紧邻连续尾缀延伸：对侧仍在同一连续独白中（间距 <= 5.0s）但偶发落入另一声优同步段边界、
    # 且本侧对齐失败（score <= -3.85 或 skipped）且 (t_A, t_B) 与覆盖段 dt_AB 矛盾的尾句一并归入独有段
    if np.any(excl_mask):
        def _can_extend(k_idx: int, ref_k: int) -> bool:
            ci = c_list[k_idx]
            io = _clause_summary(probe_oth_spk[ci])
            if io["skipped"] or io["dur"] <= 0.03:
                return False
            iref = _clause_summary(probe_oth_spk[c_list[ref_k]])
            if iref["skipped"]:
                return False
            gap_o = max(0.0, float(io["st"]) - float(iref["en"]), float(iref["st"]) - float(io["en"]))
            if gap_o > 5.0:
                return False
            it = _clause_summary(probe_tgt_spk[ci])
            if not it["skipped"] and float(it["score"]) > -3.85:
                return False
            t_o = 0.5 * (float(io["st"]) + float(io["en"]))
            if not it["skipped"]:
                t_t = 0.5 * (float(it["st"]) + float(it["en"]))
                dt_ab = (t_t - t_o) if other_side == "B" else (t_o - t_t)
                for s in sim_segs:
                    if float(s[st_key]) - 2.0 <= t_o <= float(s[en_key]) + 2.0:
                        if abs(dt_ab - float(s["dt_AB"])) <= 4.0:
                            return False
            return True

        changed = True
        while changed:
            changed = False
            for k in range(n_c):
                if excl_mask[k]:
                    if k + 1 < n_c and not excl_mask[k + 1] and _can_extend(k + 1, k):
                        excl_mask[k + 1] = True
                        changed = True
                    if k - 1 >= 0 and not excl_mask[k - 1] and _can_extend(k - 1, k):
                        excl_mask[k - 1] = True
                        changed = True

    return [int(c_list[k]) for k in range(n_c) if excl_mask[k]]


# ══════════════════════════════════════════════════════════════════════════
#  2. 解耦单侧 2 状态 HMM 主视角判定 (Decoupled Per-Side KEEP/BORROW HMM)
# ══════════════════════════════════════════════════════════════════════════

def _viterbi_2state_keep_borrow(
    ev_borrow: np.ndarray,
    switch_pen: float = 8.0,
) -> List[bool]:
    """对单条视角独立解码 2 状态 Viterbi 路径：False = KEEP_OWN，True = BORROW_OTHER。

    - ev_borrow[k] > 0 支持向对侧借轴（本侧劣化/抢音/被剪），< 0 支持保留本侧直跑；
    - 相等时偏向 KEEP_OWN（c00 >= c10），避免无证据弱区段被邻近反向小岛劫持。
    """
    n = len(ev_borrow)
    if n == 0:
        return []
    dp = np.zeros((n, 2), dtype=np.float64)
    bp = np.zeros((n, 2), dtype=np.int32)
    dp[0, 0] = -0.5 * float(ev_borrow[0])
    dp[0, 1] = +0.5 * float(ev_borrow[0])
    for k in range(1, n):
        e0 = -0.5 * float(ev_borrow[k])
        e1 = +0.5 * float(ev_borrow[k])
        # 转移到 KEEP (0)
        c00 = dp[k - 1, 0]
        c10 = dp[k - 1, 1] - switch_pen
        if c00 >= c10:
            dp[k, 0], bp[k, 0] = c00 + e0, 0
        else:
            dp[k, 0], bp[k, 0] = c10 + e0, 1
        # 转移到 BORROW (1)
        c11 = dp[k - 1, 1]
        c01 = dp[k - 1, 0] - switch_pen
        if c11 >= c01:
            dp[k, 1], bp[k, 1] = c11 + e1, 1
        else:
            dp[k, 1], bp[k, 1] = c01 + e1, 0
    out = [False] * n
    cur = 1 if dp[-1, 1] > dp[-1, 0] else 0
    out[-1] = bool(cur)
    for k in range(n - 2, -1, -1):
        cur = int(bp[k + 1, cur])
        out[k] = bool(cur)
    return out


def segment_and_assign_home(
    spk: str,
    c_list: List[int],
    probe_A_spk: Dict[int, List[Dict[str, Any]]],
    probe_B_spk: Dict[int, List[Dict[str, Any]]],
    tokens_all: Sequence[Sequence[str]],
    onos_all: Sequence[int],
    clause_tid_seqs: Dict[int, List[int]],
    norm_p_A: np.ndarray,
    act_A: np.ndarray,
    norm_p_B: np.ndarray,
    act_B: np.ndarray,
    coop_A_np: np.ndarray,
    coop_B_np: np.ndarray,
    sim_segs: Sequence[Dict[str, Any]],
    all_probe_A: Optional[Dict[str, Dict[int, List[Dict[str, Any]]]]] = None,
    all_probe_B: Optional[Dict[str, Dict[int, List[Dict[str, Any]]]]] = None,
    adv_A_np: Optional[np.ndarray] = None,
    adv_B_np: Optional[np.ndarray] = None,
    blank_id: int = 0,
    excl_A: Optional[Sequence[int]] = None,
    excl_B: Optional[Sequence[int]] = None,
    switch_pen: float = 8.0,
) -> Tuple[List[Optional[str]], List[Dict[str, Any]]]:
    """用解耦双侧 2 状态 HMM 判定每句归属（A / B / SHARED），杜绝非同步场景强行二选一误杀主场。

    - A、B 两侧各自独立判定 KEEP_OWN vs BORROW_OTHER：
      1) 只要本侧清晰且未抢占他人近麦语音，即使停顿剪辑不同步（not sync_ok）也强保 KEEP_OWN；
      2) 仅当本侧自身劣化、被抢音或属 Step 1.5 确认的对侧独有剪辑，且对侧可靠时，才切 BORROW_OTHER；
    - 两侧结果合成：(KEEP_A, KEEP_B) -> SHARED，(KEEP_A, BORROW_A) -> A，(BORROW_B, KEEP_B) -> B。
    """
    n_c = len(c_list)
    if n_c == 0:
        return [], []

    probes_A = all_probe_A if all_probe_A is not None else {spk: probe_A_spk}
    probes_B = all_probe_B if all_probe_B is not None else {spk: probe_B_spk}
    excl_A_set = {
        int(ci) for ci in (excl_A or ())
        if ci in probe_A_spk and _clause_summary(probe_A_spk[ci])["skipped"]
    }
    excl_B_set = {
        int(ci) for ci in (excl_B or ())
        if ci in probe_B_spk and _clause_summary(probe_B_spk[ci])["skipped"]
    }

    def _other_spans(all_probes: Dict[str, Dict[int, List[Dict[str, Any]]]]) -> List[Tuple[float, float, float]]:
        out: List[Tuple[float, float, float]] = []
        for osp, pmap in all_probes.items():
            if osp == spk:
                continue
            for oci, items in pmap.items():
                if oci < len(onos_all) and onos_all[oci] != 0:
                    continue
                if oci < len(tokens_all) and len(tokens_all[oci]) < 2:
                    continue
                inf = _clause_summary(items)
                if not inf["skipped"] and inf["dur"] >= 0.15 and float(inf["score"]) >= -2.90:
                    out.append((float(inf["st"]), float(inf["en"]), float(inf["score"])))
        return out

    oth_A = _other_spans(probes_A)
    oth_B = _other_spans(probes_B)

    def _contention_frac(
        st: float, en: float, my_sc: float, oth_spans: List[Tuple[float, float, float]]
    ) -> float:
        dur = max(1e-3, en - st)
        ov_tot = 0.0
        for ost, oen, osc in oth_spans:
            if osc >= my_sc + 0.25:
                ov = min(en, oen) - max(st, ost)
                if ov > 0.0:
                    ov_tot += ov
        return min(1.0, ov_tot / dur)

    def _clause_clarity(
        items: List[Dict[str, Any]],
        tids: List[int],
        coop_np: np.ndarray,
        adv_np: Optional[np.ndarray],
    ) -> Tuple[bool, float, float, float, float]:
        inf = _clause_summary(items)
        max_d = max(4.5, 0.65 * len(tids))
        if inf["skipped"] or not (0.12 <= inf["dur"] <= max_d):
            return False, -7.0, -7.0, 0.0, 0.0
        st, en, sc = float(inf["st"]), float(inf["en"]), float(inf["score"])
        sc_c = float(np.clip(sc, -7.0, -0.6))
        f0 = max(0, int(round(st / FRAME_SEC)))
        f1 = min(int(coop_np.shape[0]), int(round(en / FRAME_SEC)) + 1)
        nb_p = float(np.mean(1.0 - np.exp(coop_np[f0:f1, blank_id]))) if f1 > f0 else 0.50
        adv_v = 5.5
        if adv_np is not None and f1 > f0 and tids:
            sl_adv = adv_np[f0:f1][:, tids]
            adv_v = float(np.clip(np.mean(np.max(sl_adv, axis=0)), 0.0, 12.0))
        q = sc_c + 0.22 * (adv_v - 5.5) + 1.5 * (nb_p - 0.55)
        return True, q, sc, st, en

    def _side_borrow_ev(
        ok_self: bool, q_self: float, raw_self: float, stolen_self: bool,
        ok_oth: bool, q_oth: float, raw_oth: float, stolen_oth: bool,
    ) -> float:
        # 1. 本侧非同步且明显抢占他方贴麦实词 -> 切 BORROW
        if stolen_self:
            if ok_oth and (not stolen_oth) and q_oth >= -3.60:
                return +2.40
            return +0.60
        # 2. 本侧自身清晰且未抢音 -> 无论是否 sync_ok 一律强保 KEEP_OWN，绝不误杀主场
        self_clear = ok_self and (q_self >= -3.05) and (raw_self >= -3.20)
        if self_clear:
            return -1.80
        # 3. 本侧劣化/闷音/缺失 -> 仅当对侧明确清晰且显著占优时才借轴
        oth_clear = ok_oth and (not stolen_oth) and (q_oth >= -3.05) and (raw_oth >= -3.20)
        gap = q_oth - q_self
        if oth_clear and gap >= 0.90:
            return +float(min(3.20, 0.95 * gap))
        # 4. 双方均偏弱（哭腔/掩蔽区）-> 默认中性 0.0，仅极大差距时轻微倾向
        if (not stolen_oth) and gap >= 1.60 and q_oth >= -3.60:
            return +0.35 * float(min(3.0, gap - 1.0))
        if (not stolen_self) and (-gap) >= 1.60 and q_self >= -3.60:
            return -0.35 * float(min(3.0, (-gap) - 1.0))
        return 0.0

    ev_borrow_A = np.zeros(n_c, dtype=np.float64)
    ev_borrow_B = np.zeros(n_c, dtype=np.float64)
    rawA_arr = np.full(n_c, np.nan, dtype=np.float32)
    rawB_arr = np.full(n_c, np.nan, dtype=np.float32)
    qA_arr = np.full(n_c, -7.0, dtype=np.float32)
    qB_arr = np.full(n_c, -7.0, dtype=np.float32)
    dt_arr = np.full(n_c, np.nan, dtype=np.float32)

    for k, ci in enumerate(c_list):
        if ci in excl_A_set and ci not in excl_B_set:
            ev_borrow_A[k] = +50.0
            ev_borrow_B[k] = -50.0
            continue
        if ci in excl_B_set and ci not in excl_A_set:
            ev_borrow_A[k] = -50.0
            ev_borrow_B[k] = +50.0
            continue

        toks, tids = tokens_all[ci], clause_tid_seqs[ci]
        if onos_all[ci] != 0 or len(toks) < 2 or len(tids) < 2:
            continue

        okA, qA, rawA, stA, enA = _clause_clarity(probe_A_spk[ci], tids, coop_A_np, adv_A_np)
        okB, qB, rawB, stB, enB = _clause_clarity(probe_B_spk[ci], tids, coop_B_np, adv_B_np)
        if okA:
            rawA_arr[k] = rawA
        if okB:
            rawB_arr[k] = rawB

        sync_ok = False
        if okA and okB:
            tA_m, tB_m = 0.5 * (stA + enA), 0.5 * (stB + enB)
            dt_v = tA_m - tB_m
            hits = [
                s for s in sim_segs
                if abs(dt_v - float(s["dt_AB"])) <= 2.8
                and (float(s["A_st"]) - 15.0) <= tA_m <= (float(s["A_en"]) + 15.0)
            ]
            if hits:
                dt_c = float(hits[0]["dt_AB"])
                dom_B = bool(qB >= qA)
                ps = _active_phoneme_sim(
                    norm_p_B if dom_B else norm_p_A, act_B if dom_B else act_A,
                    [(norm_p_A, act_A)] if dom_B else [(norm_p_B, act_B)],
                    stB if dom_B else stA, enB if dom_B else enA,
                    dt_c if dom_B else -dt_c, pad_steps=12,
                )
                if ps >= 0.22:
                    sync_ok = True
                    dt_arr[k] = dt_c

        stolen_A = (not sync_ok) and okA and (_contention_frac(stA, enA, rawA, oth_A) >= 0.45)
        stolen_B = (not sync_ok) and okB and (_contention_frac(stB, enB, rawB, oth_B) >= 0.45)
        if stolen_A:
            qA = min(qA, -5.0)
        if stolen_B:
            qB = min(qB, -5.0)
        qA_arr[k], qB_arr[k] = qA, qB

        ev_borrow_A[k] = _side_borrow_ev(okA, qA, rawA, stolen_A, okB, qB, rawB, stolen_B)
        ev_borrow_B[k] = _side_borrow_ev(okB, qB, rawB, stolen_B, okA, qA, rawA, stolen_A)

    borrow_A = _viterbi_2state_keep_borrow(ev_borrow_A, switch_pen=switch_pen)
    borrow_B = _viterbi_2state_keep_borrow(ev_borrow_B, switch_pen=switch_pen)

    med_all_A = float(np.nanmedian(rawA_arr)) if np.any(~np.isnan(rawA_arr)) else -10.0
    med_all_B = float(np.nanmedian(rawB_arr)) if np.any(~np.isnan(rawB_arr)) else -10.0
    clause_sides: List[Optional[str]] = []
    for k in range(n_c):
        bA, bB = borrow_A[k], borrow_B[k]
        if (not bA) and (not bB):
            clause_sides.append("SHARED")
        elif (not bA) and bB:
            clause_sides.append("A")
        elif bA and (not bB):
            clause_sides.append("B")
        else:
            if abs(float(qA_arr[k]) - float(qB_arr[k])) >= 0.3:
                clause_sides.append("A" if qA_arr[k] >= qB_arr[k] else "B")
            else:
                clause_sides.append("A" if med_all_A >= med_all_B else "B")

    seg_records: List[Dict[str, Any]] = []
    ks = 0
    while ks < n_c:
        ke = ks
        while ke + 1 < n_c and clause_sides[ke + 1] == clause_sides[ks]:
            ke += 1
        st_name = clause_sides[ks]
        sa = [float(rawA_arr[j]) for j in range(ks, ke + 1) if not np.isnan(rawA_arr[j])]
        sb = [float(rawB_arr[j]) for j in range(ks, ke + 1) if not np.isnan(rawB_arr[j])]
        dts = [float(dt_arr[j]) for j in range(ks, ke + 1) if not np.isnan(dt_arr[j])]
        is_unilat = any(c_list[j] in excl_A_set or c_list[j] in excl_B_set for j in range(ks, ke + 1))
        seg_type = (
            "UNILAT"
            if is_unilat
            else (f"SHARED(dt={float(np.median(dts)):+.2f}s)" if (st_name == "SHARED" and dts) else "DECOUPLED")
        )
        seg_records.append({
            "k_start": ks, "k_end": ke, "home": st_name, "raw_clear": True,
            "seg_type": seg_type,
            "q_A": float(np.median(sa)) if sa else -10.0,
            "q_B": float(np.median(sb)) if sb else -10.0,
            "p75_A": float(np.percentile(sa, 75)) if sa else -10.0,
            "p75_B": float(np.percentile(sb, 75)) if sb else -10.0,
            "ta_span": None, "tb_span": None,
            "dt_med": float(np.median(dts)) if dts else None,
        })
        ks = ke + 1
    return clause_sides, seg_records


# ══════════════════════════════════════════════════════════════════════════
#  3. 主视角全量采纳与立体声单声源碰撞修复 (Refine Home Segments)
# ══════════════════════════════════════════════════════════════════════════

def _build_fg_masks(
    clauses_by_spk: Dict[str, List[int]],
    probe_by_spk: Dict[str, Dict[int, List[Dict[str, Any]]]],
    T_target: int,
    C_target: int,
    min_score: Optional[float],
    tok_dict: Dict[str, int],
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[float, float]]]:
    fg_mask = np.zeros(T_target, dtype=np.float32)
    fg_char = np.zeros((T_target, C_target), dtype=np.float32)
    spans: List[Tuple[float, float]] = []
    for spk, cl in clauses_by_spk.items():
        for ci in cl:
            inf = _clause_summary(probe_by_spk[spk][ci])
            if inf["skipped"] or inf["dur"] <= 0.05:
                continue
            if min_score is not None and inf["score"] < min_score:
                continue
            spans.append((float(inf["st"]), float(inf["en"])))
            for r in probe_by_spk[spk][ci]:
                if r.get("skipped") or r.get("original_start") is None or r.get("original_end") is None:
                    continue
                f0 = max(0, min(T_target - 1, int(round(float(r["original_start"]) / FRAME_SEC))))
                f1 = max(f0 + 1, min(T_target, int(round(float(r["original_end"]) / FRAME_SEC))))
                fg_mask[f0:f1] = 1.0
                for ch in str(r.get("token", "")):
                    if ch in tok_dict:
                        fg_char[f0:f1, int(tok_dict[ch])] = 1.0
    return fg_mask, fg_char, spans


def _coop_cross_view_agreement(
    norm_src: np.ndarray,
    act_src: np.ndarray,
    norm_tgt: np.ndarray,
    act_tgt: np.ndarray,
    st_src: float,
    en_src: float,
    dt_src_to_tgt: float,
    max_lag_frames: int = 2,
    min_win_sec: float = 2.0,
) -> float:
    """在精确同步偏移 dt_used (±max_lag_frames) 上计算合作混合声道的局部跨麦音素一致性。

    - 使用精确声学同步偏移 dt_used（而非单句边界漂移后的 dt）与最小 2.0s 对称上下文窗，
      消除短子句 (<0.6s) 偶然元音碰撞造成的方差；
    - 仅评估合作混合声道 (coop) 的活跃并集 (act_src | act_tgt)：
      两支麦录到同一股客视角独白时余弦一致性高（~0.60-0.80），
      一旦主视角角色在目标轨贴麦发言，目标轨音素分布立刻分叉（~0.35-0.50）。
    """
    dur = max(0.0, en_src - st_src)
    if dur < min_win_sec:
        mid = 0.5 * (st_src + en_src)
        st_src = mid - 0.5 * min_win_sec
        en_src = mid + 0.5 * min_win_sec
    f0 = max(0, int(round(st_src / FRAME_SEC)))
    f1 = min(int(norm_src.shape[0]), int(round(en_src / FRAME_SEC)))
    wf = f1 - f0
    if wf < 2:
        return 0.0
    p_s = norm_src[f0:f1]
    a_s = act_src[f0:f1]
    shift_f = int(round(dt_src_to_tgt / FRAME_SEC))
    t_len = int(norm_tgt.shape[0])
    best = 0.0
    for df in range(-max_lag_frames, max_lag_frames + 1):
        ft = f0 + shift_f + df
        if ft < 0 or ft + wf > t_len:
            continue
        union = a_s | act_tgt[ft : ft + wf]
        if not np.any(union):
            continue
        dots = np.sum(p_s[union] * norm_tgt[ft : ft + wf][union], axis=1)
        val = float(np.mean(dots))
        if val > best:
            best = val
    return best


def refine_home_segments(
    active_home_spks: List[str],
    spk_home_clauses: Dict[str, List[int]],
    spk_all_clauses: Dict[str, List[int]],
    probe_target: Dict[str, Dict[int, List[Dict[str, Any]]]],
    away_raw_hits: Sequence[Tuple[float, ...]],
    alignment_tokens: Sequence[Sequence[str]],
    line_group: Sequence[int],
    ono_clause_flags: Sequence[int],
    clause_surfaces: Optional[Sequence[str]],
    clause_speakers: Sequence[Any],
    ctx_target: Dict[str, Any],
    coop_target: torch.Tensor,
    solo_checker: _AudioSoloChecker,
) -> Dict[str, Dict[int, List[Dict[str, Any]]]]:
    """全量接受 Home/SHARED 块对齐结果，仅对落入独占碰撞区的弱句在 ±15s 局部窗内修复。"""
    out = {s: copy.deepcopy(probe_target[s]) for s in active_home_spks}
    if not active_home_spks or (not away_raw_hits and len(active_home_spks) < 2):
        return out

    tok_dict = _get_tokenizer_dict(ctx_target)
    coop_np = coop_target.detach().cpu().numpy()
    em_L_np = ctx_target["emission_L"][0].detach().cpu().numpy() if "emission_L" in ctx_target else coop_np
    em_R_np = ctx_target["emission_R"][0].detach().cpu().numpy() if "emission_R" in ctx_target else coop_np
    blank_id = int(ctx_target.get("blank", 0))
    ignored = set(ctx_target.get("ignored_classes", ()))
    valid_cls = [c for c in range(coop_np.shape[1]) if c != blank_id and c not in ignored]
    T_all = int(coop_np.shape[0])
    max_nb = np.max(coop_np[:, valid_cls], axis=1).astype(np.float32)

    def _merge_spans(sps: Sequence[Tuple[float, float]], gap: float = 1.5) -> List[Tuple[float, float]]:
        res: List[Tuple[float, float]] = []
        for a, b in sorted(sps):
            if res and a <= res[-1][1] + gap:
                res[-1] = (res[-1][0], max(res[-1][1], b))
            else:
                res.append((a, b))
        return res

    solo_cache: Dict[Tuple[float, float], bool] = {}

    def _is_solo_cached(st_s: float, en_s: float) -> bool:
        key = (round(st_s, 2), round(en_s, 2))
        if key not in solo_cache:
            solo_cache[key] = solo_checker.is_clearly_solo(st_s, en_s)
        return solo_cache[key]

    def _skip_clause(ci: int) -> List[Dict[str, Any]]:
        return [{"token": t, "score": 0.0, "skipped": True, "ono_skipped": True, "line_index": ci} for t in alignment_tokens[ci]]

    for spk in active_home_spks:
        spk_hits: List[Tuple[float, ...]] = list(away_raw_hits)
        for other_spk in active_home_spks:
            if other_spk == spk:
                continue
            for oci in spk_home_clauses[other_spk]:
                if ono_clause_flags[oci] != 0:
                    continue
                oinf = _clause_summary(probe_target[other_spk][oci])
                if not oinf["skipped"] and oinf["dur"] > 0.05 and oinf["score"] >= -2.30:
                    spk_hits.append((float(oinf["st"]), float(oinf["en"]), float(oinf["score"])))
        if not spk_hits:
            continue

        # 归属判定：
        # - 跨视角 4 元组 (st, en, sc, c_agree)：直接用双视角 coop 跨麦音素一致性连续加权，
        #   既避免远距混响误判为非独白，也杜绝主视角贴麦说话时被单轨 _AudioSoloChecker 反向误伤；
        # - 同视角他方 3 元组 (st, en, sc)：退回单轨立体声 _AudioSoloChecker。
        weighted_solo: List[Tuple[float, float, float]] = []
        simul_spans: List[Tuple[float, float]] = []
        for hit in spk_hits:
            st_a, en_a = float(hit[0]), float(hit[1])
            if len(hit) >= 4:
                c_agree = float(hit[3])
                w = float(np.clip((c_agree - 0.50) / 0.15, 0.0, 1.0))
                if w >= 0.35:
                    weighted_solo.append((st_a, en_a, w))
                else:
                    simul_spans.append((st_a, en_a))
            else:
                if _is_solo_cached(st_a, en_a):
                    weighted_solo.append((st_a, en_a, 1.0))
                else:
                    simul_spans.append((st_a, en_a))

        weighted_solo.sort(key=lambda x: (x[0], x[1]))
        solo_spans = [(st_a, en_a) for st_a, en_a, _ in weighted_solo]
        m_solo = _merge_spans(solo_spans, 2.0)
        m_simul = _merge_spans(simul_spans, 1.2)
        all_claims = m_solo + m_simul
        raw_solo_spans = solo_spans

        l_mod, r_mod, st_mod = em_L_np.copy(), em_R_np.copy(), coop_np.copy()
        filler_logp = (max_nb - np.float32(1.35)).astype(np.float32)

        solo_weight = np.zeros(T_all, dtype=np.float32)
        prev_span: Optional[Tuple[float, float, float]] = None
        for st_s, en_s, w_s in weighted_solo:
            f0 = max(0, int(round((st_s - 0.05) / FRAME_SEC)))
            f1 = min(T_all, int(round((en_s + 0.05) / FRAME_SEC)))
            if f1 > f0:
                solo_weight[f0:f1] = np.maximum(solo_weight[f0:f1], np.float32(w_s))
            if prev_span is not None and st_s - prev_span[1] <= 2.0:
                g0 = max(0, int(round(prev_span[1] / FRAME_SEC)))
                g1 = min(T_all, int(round(st_s / FRAME_SEC)))
                if g1 > g0:
                    w_bridge = np.float32(min(prev_span[2], w_s))
                    solo_weight[g0:g1] = np.maximum(solo_weight[g0:g1], w_bridge)
            if prev_span is None or en_s > prev_span[1]:
                prev_span = (st_s, en_s, w_s)

        active_solo_f = solo_weight > 0.0
        if np.any(active_solo_f):
            fl = np.float32(-5.8)
            pen_col = (np.float32(2.6) * solo_weight[active_solo_f])[:, None]
            for arr in (l_mod, r_mod, st_mod):
                cur = arr[active_solo_f][:, valid_cls]
                arr[np.ix_(active_solo_f, valid_cls)] = np.maximum(cur - pen_col, np.minimum(cur, fl))
            filler_logp[active_solo_f] = np.maximum(
                filler_logp[active_solo_f],
                np.maximum(coop_np[active_solo_f, blank_id], max_nb[active_solo_f] - np.float32(0.10)),
            )

        for st_s, en_s in m_simul:
            f0 = max(0, int(round((st_s - 0.05) / FRAME_SEC)))
            f1 = min(T_all, int(round((en_s + 0.05) / FRAME_SEC)))
            if f1 > f0:
                filler_logp[f0:f1] = np.maximum(
                    filler_logp[f0:f1],
                    np.maximum(coop_np[f0:f1, blank_id], max_nb[f0:f1] - np.float32(0.10)),
                )

        em_mod = torch.from_numpy(np.maximum(st_mod, np.maximum(l_mod, r_mod) - np.float32(0.18)).astype(np.float32))
        em_mod[:, blank_id] = torch.from_numpy(st_mod[:, blank_id])

        c_list = spk_home_clauses[spk]
        rank_map = {ci: rk for rk, ci in enumerate(spk_all_clauses[spk])}
        runs: List[List[int]] = []
        for ci in c_list:
            if runs and rank_map.get(ci, -9) == rank_map.get(runs[-1][-1], -99) + 1:
                runs[-1].append(ci)
            else:
                runs.append([ci])

        for r_idx, run_cls in enumerate(runs):
            sem_pos = [
                idx_c for idx_c, ci in enumerate(run_cls)
                if ono_clause_flags[ci] == 0 and not _clause_summary(out[spk][ci])["skipped"]
            ]
            if not sem_pos:
                continue
            valid_sts = [_clause_summary(out[spk][ci]) for ci in run_cls]
            valid_sts = [x for x in valid_sts if not x["skipped"] and x["dur"] > 0.05]
            if not valid_sts:
                continue
            cur_min_st = min(float(x["st"]) for x in valid_sts)
            cur_max_en = max(float(x["en"]) for x in valid_sts)
            run_lo = max(0.0, cur_min_st - 15.0)
            run_hi = min(T_all * FRAME_SEC, cur_max_en + 15.0)

            # 同说话人跨段单调边界与非重叠保护：禁止局部精修倒跳吞并同角色相邻 HOME 段的已对齐区间
            other_own_spans: List[Tuple[float, float]] = []
            for o_idx, o_run in enumerate(runs):
                if o_idx == r_idx:
                    continue
                for o_ci in o_run:
                    o_inf = _clause_summary(out[spk][o_ci])
                    if o_inf["skipped"] or float(o_inf["dur"]) <= 0.05:
                        continue
                    o_st, o_en = float(o_inf["st"]), float(o_inf["en"])
                    other_own_spans.append((o_st, o_en))
                    if o_idx < r_idx and o_en <= cur_min_st + 0.50:
                        run_lo = max(run_lo, o_en)
                    elif o_idx > r_idx and o_st >= cur_max_en - 0.50:
                        run_hi = min(run_hi, o_st)

            is_col: List[bool] = []
            is_short_col: List[bool] = []
            for p_idx in sem_pos:
                ci_p = run_cls[p_idx]
                inf = _clause_summary(out[spk][ci_p])
                n_phones = sum(len(t) for t in alignment_tokens[ci_p])
                ov_solo = any(min(ce, inf["en"]) - max(cs, inf["st"]) >= 0.25 for cs, ce in m_solo)
                short_wrapped_solo = (
                    n_phones <= 6 and float(inf["dur"]) <= 0.65
                    and any(
                        (min(ce, inf["en"]) - max(cs, inf["st"])) >= 0.60 * max(0.05, float(inf["dur"]))
                        and (ce - cs) >= 1.5 * max(0.05, float(inf["dur"]))
                        for cs, ce in raw_solo_spans
                    )
                )
                col_any = (inf["score"] < -2.30 and any(ce > inf["st"] - 1.0 and cs < inf["en"] + 1.0 for cs, ce in all_claims))
                col_solo = (inf["score"] < -1.80 and ov_solo) or short_wrapped_solo
                is_col.append(col_any or col_solo)
                is_short_col.append(short_wrapped_solo)

            k = 0
            while k < len(sem_pos):
                if not is_col[k]:
                    k += 1
                    continue
                k0 = k
                while (
                    k + 1 < len(sem_pos)
                    and is_col[k + 1]
                    and all(_norm_spk(clause_speakers[idx]) == spk for idx in range(run_cls[sem_pos[k]] + 1, run_cls[sem_pos[k + 1]]))
                ):
                    k += 1
                k1 = k
                k += 1

                left_idx = sem_pos[k0 - 1] if k0 > 0 else -1
                right_idx = sem_pos[k1 + 1] if k1 + 1 < len(sem_pos) else len(run_cls)
                w_lo = float(_clause_summary(out[spk][run_cls[left_idx]])["en"]) if left_idx >= 0 else run_lo
                w_hi = float(_clause_summary(out[spk][run_cls[right_idx]])["st"]) if right_idx < len(run_cls) else run_hi
                f_lo = max(0, int(np.ceil(w_lo / FRAME_SEC)))
                f_hi = min(T_all, int(np.floor(w_hi / FRAME_SEC)))
                if f_hi <= f_lo + 2:
                    continue

                sub_sem = [run_cls[p_idx] for p_idx in sem_pos[k0 : k1 + 1]]
                em_win = em_mod.clone()
                if f_lo > 0:
                    em_win[:f_lo, valid_cls] = -15.0
                    em_win[:f_lo, blank_id] = 0.0
                if f_hi < T_all:
                    em_win[f_hi:, valid_cls] = -15.0
                    em_win[f_hi:, blank_id] = 0.0
                for o_st, o_en in other_own_spans:
                    of0 = max(f_lo, int(np.floor(o_st / FRAME_SEC)))
                    of1 = min(f_hi, int(np.ceil(o_en / FRAME_SEC)))
                    if of1 > of0:
                        em_win[of0:of1, valid_cls] = -15.0
                        em_win[of0:of1, blank_id] = 0.0

                realigned_blk = _align_subset_clauses(
                    sub_indices=sub_sem,
                    alignment_tokens=alignment_tokens,
                    line_group=line_group,
                    ono_clause_flags=ono_clause_flags,
                    enable_silence_snap=True,
                    acoustic_ctx=ctx_target,
                    custom_emission_2d=em_win,
                    enable_inter_line_filler=True,
                    filler_frame_logp=filler_logp,
                    enable_ono_skip=False,
                    ono_skip_token_penalty=0.5,
                    enable_word_skip=False,
                    clause_surfaces=clause_surfaces,
                    clause_speakers=clause_speakers,
                )
                old_scs = [_unmasked_clause_mean_score(out[spk][ci], coop_np, tok_dict) for ci in sub_sem]
                old_solo_ov = sum(
                    max(0.0, min(ce, float(_clause_summary(out[spk][ci])["en"])) - max(cs, float(_clause_summary(out[spk][ci])["st"])))
                    for ci in sub_sem for cs, ce in m_solo
                )
                new_scs: List[float] = []
                new_solo_ov = 0.0
                valid_blk = True
                for ci in sub_sem:
                    if ci not in realigned_blk or _clause_summary(realigned_blk[ci])["skipped"]:
                        valid_blk = False
                        break
                    new_scs.append(_unmasked_clause_mean_score(realigned_blk[ci], coop_np, tok_dict))
                    n_inf = _clause_summary(realigned_blk[ci])
                    n_st, n_en = float(n_inf["st"]), float(n_inf["en"])
                    if any(min(o_en, n_en) - max(o_st, n_st) >= 0.15 for o_st, o_en in other_own_spans):
                        valid_blk = False
                        break
                    new_solo_ov += sum(max(0.0, min(ce, n_en) - max(cs, n_st)) for cs, ce in m_solo)
                solo_margin = 1.80 if any(is_short_col[pi] for pi in range(k0, k1 + 1)) else 0.50
                mean_old = float(np.mean(old_scs))
                mean_new = float(np.mean(new_scs))
                cleared_solo = (
                    old_solo_ov >= 0.25
                    and new_solo_ov <= max(0.10, 0.20 * old_solo_ov)
                    and (
                        mean_new >= mean_old - 0.10
                        or mean_new >= max(-3.50, mean_old - solo_margin)
                    )
                )
                if not valid_blk or (not cleared_solo and mean_new <= mean_old + 0.15):
                    continue

                for ci in sub_sem:
                    out[spk][ci] = realigned_blk[ci]

                sem_in_span = list(sem_pos[k0 : k1 + 1])
                anchors_idx = ([left_idx] if left_idx >= 0 else []) + sem_in_span + ([right_idx] if right_idx < len(run_cls) else [])
                for pos_i in range(max(0, left_idx + 1), min(len(run_cls), right_idx)):
                    ci_o = run_cls[pos_i]
                    if ono_clause_flags[ci_o] == 0:
                        continue
                    inf_o = _clause_summary(out[spk][ci_o])
                    if inf_o["skipped"]:
                        continue
                    prev_a = max((ai for ai in anchors_idx if ai < pos_i), default=None)
                    next_a = min((ai for ai in anchors_idx if ai > pos_i), default=None)
                    lo_t = float(_clause_summary(out[spk][run_cls[prev_a]])["st"]) if prev_a is not None else -1e9
                    hi_t = float(_clause_summary(out[spk][run_cls[next_a]])["st"]) if next_a is not None else 1e9
                    if inf_o["st"] < lo_t or inf_o["st"] > hi_t:
                        out[spk][ci_o] = _skip_clause(ci_o)
    return out


# ══════════════════════════════════════════════════════════════════════════
#  4. 客视角精确 Δt 窄窗观测与 2 状态可听性 HMM 投影 (Away Projection HMM)
# ══════════════════════════════════════════════════════════════════════════

def _candidate_dts_at_time(
    t_h: float, sim_segs: Sequence[Dict[str, Any]], sign: float, edge_pad: float = 3.0
) -> List[float]:
    """从 Step 1 互斥同步段中查询覆盖主视角时刻 t_h 的精确 Δt（不再 650s 盲目外推）。"""
    unique: List[float] = []
    for s in sim_segs:
        st_s = float(s["B_st"] if sign > 0 else s["A_st"])
        en_s = float(s["B_en"] if sign > 0 else s["A_en"])
        if st_s - edge_pad <= t_h <= en_s + edge_pad:
            dt = float(sign * s["dt_AB"])
            if not any(abs(dt - u) <= 0.8 for u in unique):
                unique.append(dt)
    return unique


def _decode_audible_hmm(
    obs_lls: Sequence[float],
    gaps: Sequence[float],
    trans_pen: float = 2.4,
    init_audible_prior: float = -1.2,
    max_gap_sec: float = 45.0,
) -> List[bool]:
    """2 状态隐马尔可夫模型（MUTED=0 / AUDIBLE=1），沿同步段解码客视角连续可听性。

    - 无遮蔽帧提供正/负对数似然比（obs_ll > 0 支持可听，< 0 支持静音/不在场）；
    - 被主视角贴麦人声遮蔽的帧 obs_ll ≈ 0（贝叶斯中性），自然继承同房场景状态；
    - 超过 max_gap_sec 的长间隙重置先验，防止旧场景状态跨长空档泄漏。
    """
    n = len(obs_lls)
    if n == 0:
        return []
    out = [False] * n
    i0 = 0
    while i0 < n:
        i1 = i0 + 1
        while i1 < n and gaps[i1] <= max_gap_sec:
            i1 += 1
        m = i1 - i0
        dp0 = np.zeros(m, dtype=np.float64)
        dp1 = np.zeros(m, dtype=np.float64)
        bp0 = np.zeros(m, dtype=np.int8)
        bp1 = np.zeros(m, dtype=np.int8)
        dp0[0] = 0.0
        dp1[0] = init_audible_prior + float(obs_lls[i0])
        for j in range(1, m):
            ll = float(obs_lls[i0 + j])
            stay0 = dp0[j - 1]
            sw10 = dp1[j - 1] - trans_pen
            if stay0 >= sw10:
                dp0[j], bp0[j] = stay0, 0
            else:
                dp0[j], bp0[j] = sw10, 1

            stay1 = dp1[j - 1]
            sw01 = dp0[j - 1] - trans_pen
            if stay1 >= sw01:
                dp1[j], bp1[j] = stay1 + ll, 1
            else:
                dp1[j], bp1[j] = sw01 + ll, 0

        st = 1 if dp1[m - 1] > dp0[m - 1] else 0
        for j in range(m - 1, -1, -1):
            out[i0 + j] = (st == 1)
            st = int(bp1[j] if st == 1 else bp0[j])
        i0 = i1
    return out


def align_away_speaker_by_dt(
    c_away: Sequence[int],
    target_side: str,
    probe_home_spk: Dict[int, List[Dict[str, Any]]],
    sim_segs: Sequence[Dict[str, Any]],
    ctx_target: Dict[str, Any],
    channels_target: Sequence[np.ndarray],
    adv_target: np.ndarray,
    norm_p_home: np.ndarray,
    act_home: np.ndarray,
    tgt_norm_acts: Sequence[Tuple[np.ndarray, np.ndarray]],
    fg_mask: np.ndarray,
    fg_char_mask: np.ndarray,
    toks_all: Sequence[Sequence[str]],
    onos_all: Sequence[int],
    surfaces_all: Sequence[str],
    clause_tid_seqs: Dict[int, List[int]],
    is_final_pass: bool = True,
    eval_cache: Optional[Dict[Tuple[Any, ...], Tuple[Optional[Dict[str, Any]], List[Tuple[int, int]]]]] = None,
    fg_changed_cs: Optional[np.ndarray] = None,
    line_group: Optional[Sequence[int]] = None,
    exclude_clauses: Optional[Sequence[int]] = None,
) -> Tuple[Dict[int, List[Dict[str, Any]]], List[Tuple[float, float, float, float]]]:
    """基于 Step 1 互斥同步段 Δt(t) + 窄窗声学观测 + 2 状态可听性 HMM 投影客视角台词。"""
    sign = 1.0 if target_side == "A" else -1.0
    tok_dict = _get_tokenizer_dict(ctx_target)
    T_t_len = int(channels_target[0].shape[0])
    dur_target = float(T_t_len) * FRAME_SEC
    norm_t0, act_t0 = tgt_norm_acts[0]

    out_map: Dict[int, List[Dict[str, Any]]] = {
        ci: [{"token": t, "score": 0.0, "skipped": True, "ono_skipped": True, "line_index": ci} for t in toks_all[ci]]
        for ci in c_away
    }
    if exclude_clauses:
        excl_set = set(exclude_clauses)
        c_away = [ci for ci in c_away if ci not in excl_set]
    if not sim_segs or not c_away:
        return out_map, []

    n_c = len(c_away)
    home_times = np.zeros((n_c, 2), dtype=np.float32)
    is_sem = np.zeros(n_c, dtype=bool)
    for k, ci in enumerate(c_away):
        tids = clause_tid_seqs[ci]
        toks = toks_all[ci]
        surf_str = surfaces_all[ci] if ci < len(surfaces_all) else "".join(toks)
        is_sfx = _is_pure_sfx_clause(surf_str, toks, tok_dict=tok_dict)
        is_sem[k] = (onos_all[ci] == 0 and not is_sfx and len(tids) >= 2)
        inf_h = _clause_summary(probe_home_spk[ci])
        if inf_h["skipped"] or not tids or inf_h["en"] <= inf_h["st"]:
            continue
        home_times[k, 0], home_times[k, 1] = float(inf_h["st"]), float(inf_h["en"])

    def _observe_clause(k: int, ci: int, hst: float, hen: float, dt_use: float) -> Optional[Dict[str, Any]]:
        st_p, en_p = hst + dt_use, hen + dt_use
        if st_p < -0.25 or en_p > dur_target + 0.25 or en_p <= st_p + 0.04:
            return None
        ckey = (ci, round(hst, 4), round(hen, 4), round(dt_use, 4), bool(is_sem[k]))
        if eval_cache is not None and fg_changed_cs is not None and ckey in eval_cache:
            cached_res, touched_wins = eval_cache[ckey]
            if all(int(fg_changed_cs[w1]) == int(fg_changed_cs[w0]) for (w0, w1) in touched_wins):
                return None if cached_res is None else {**cached_res, "k": k}

        pad = 1.40 if is_sem[k] else 0.80
        f_st = max(0, min(T_t_len - 1, int(round(st_p / FRAME_SEC))))
        f_en = max(f_st + 1, min(T_t_len, int(round(en_p / FRAME_SEC))))
        w0 = max(0, int(round((st_p - pad) / FRAME_SEC)))
        w1 = min(T_t_len, int(round((en_p + pad) / FRAME_SEC)))
        touched_wins = [(w0, w1)]

        fov_proj = float(np.mean(fg_mask[f_st:f_en])) if fg_mask is not None else 0.0
        act_tgt_frac = float(np.mean(act_t0[f_st:f_en]))

        toks, tids = toks_all[ci], clause_tid_seqs[ci]
        vr = slice_ctc_verify_clause(
            toks, ctx_target, channels_target, adv_target, st_p, en_p, pad,
            fg_mask, fg_char_mask, tids, build_tokens=False,
        )
        matched = bool(vr["matched"])
        hmid = 0.5 * (hst + hen)
        if matched:
            st_v, en_v = float(vr["start_sec"]), float(vr["end_sec"])
            dto = 0.5 * (st_v + en_v) - hmid
            drift = abs(dto - dt_use)
            sc = float(vr["score"])
            sc_bal = float(vr["sc_bal"])
            adv = float(vr["adv"])
            fov_v = float(vr["fg_overlap"])
        else:
            st_v, en_v = max(0.0, st_p), min(dur_target, en_p)
            dto = dt_use
            drift = 0.0
            sc, sc_bal, adv, fov_v = -10.0, -10.0, 0.0, fov_proj

        ph_sim = _active_phoneme_sim(norm_p_home, act_home, tgt_norm_acts, hst, hen, dto, pad_steps=4) if is_sem[k] else 0.0
        c_agree = _coop_cross_view_agreement(norm_p_home, act_home, norm_t0, act_t0, hst, hen, dt_use)

        # 贝叶斯单句声学对数似然比：
        # - q_bal = sc_bal + 0.65 * adv（在远距极轻背景音 P(blank)≈0.999 拉低 sc_bal 时，
        #   保留对 blank 不变的音素净优势 adv 判别力；零点 -3.40）；
        # - 主视角实词遮蔽（fov_eff >= 0.35）视为信息中性 (0.0)；
        # - 目标轨真正静默（act_tgt_frac < 0.08 且 adv < 4.2）记强负证据 (-2.5)，
        #   而强声学活动未命中（多为主视角近麦喘息 ono=1 掩蔽）仅记轻度负证据。
        fov_eff = max(fov_proj, fov_v) if matched else fov_proj
        if matched:
            q_bal = sc_bal + 0.65 * adv
            ctc_ev = 0.60 * (q_bal + 3.40) - 0.45 * max(0.0, drift - 0.50)
            ph_ev = 4.2 * (ph_sim - 0.24)
            ev_raw = max(ctc_ev, ph_ev)
        else:
            ev_raw = -2.0

        if fov_eff < 0.35:
            if act_tgt_frac < 0.08 and ph_sim < 0.18 and adv < 4.20:
                obs_ll = -2.5
            elif ev_raw >= 0.0:
                obs_ll = float(min(3.0, ev_raw))
            elif act_tgt_frac >= 0.20:
                # 目标轨此刻有强声学活动但未命中客视角：很可能是主视角近麦喘息/音效掩蔽
                obs_ll = float(max(-0.55, 0.35 * ev_raw))
            else:
                obs_ll = float(max(-2.2, ev_raw))
        else:
            # 主视角正在贴麦发言遮蔽客视角：若客视角依然清晰透出则给正证据，否则中性 0.0
            if ev_raw > 0.35 and (ph_sim >= 0.28 or (matched and sc_bal >= -3.20 and adv >= 3.60)):
                obs_ll = float(min(1.5, ev_raw * (1.0 - 0.5 * fov_eff)))
            else:
                obs_ll = 0.0

        res = {
            "k": k, "ci": ci, "dt_used": dt_use, "dt": dto, "drift": drift,
            "st_p": max(0.0, st_p), "en_p": min(dur_target, en_p),
            "st_v": st_v, "en_v": en_v, "matched": matched,
            "sc": sc, "sc_bal": sc_bal, "adv": adv,
            "fov": fov_eff, "ph_sim": ph_sim, "c_agree": c_agree,
            "obs_ll": obs_ll, "is_sem": bool(is_sem[k]),
        }
        if eval_cache is not None and fg_changed_cs is None:
            eval_cache[ckey] = (res, touched_wins)
        return res

    # 按 Step 1 互斥同步段逐段解码 2 状态 AUDIBLE/MUTED HMM（不再 650s 外推；
    # 相邻同步段交界剪辑点处允许 ±12s 过渡垫片以兼容分轨混音跨偏移交叉淡变）
    src_bounds = [
        (float(seg["B_st"] if sign > 0 else seg["A_st"]), float(seg["B_en"] if sign > 0 else seg["A_en"]))
        for seg in sim_segs
    ]
    chosen_by_ci: Dict[int, Dict[str, Any]] = {}
    for s_idx, seg in enumerate(sim_segs):
        src_st, src_en = src_bounds[s_idx]
        has_prev_adj = any(
            j != s_idx and abs(src_bounds[j][1] - src_st) <= 15.0 for j in range(len(sim_segs))
        )
        has_next_adj = any(
            j != s_idx and abs(src_bounds[j][0] - src_en) <= 15.0 for j in range(len(sim_segs))
        )
        pad_l = 12.0 if has_prev_adj else 3.0
        pad_r = 12.0 if has_next_adj else 3.0
        dt_use = float(sign * seg["dt_AB"])

        sem_obs: List[Dict[str, Any]] = []
        sfx_obs: List[Dict[str, Any]] = []
        for k, ci in enumerate(c_away):
            hst, hen = float(home_times[k, 0]), float(home_times[k, 1])
            if hen <= hst:
                continue
            hmid = 0.5 * (hst + hen)
            if not (src_st - pad_l <= hmid <= src_en + pad_r):
                continue
            ob = _observe_clause(k, ci, hst, hen, dt_use)
            if ob is None:
                continue
            if ob["is_sem"]:
                sem_obs.append(ob)
            else:
                sfx_obs.append(ob)

        if not sem_obs:
            continue

        obs_lls = [o["obs_ll"] for o in sem_obs]
        gaps = [0.0] + [
            max(0.0, float(home_times[sem_obs[i]["k"], 0]) - float(home_times[sem_obs[i - 1]["k"], 1]))
            for i in range(1, len(sem_obs))
        ]
        audible_flags = _decode_audible_hmm(obs_lls, gaps)
        audible_sem = [o for o, ok in zip(sem_obs, audible_flags) if ok]
        if not audible_sem:
            continue

        for o in audible_sem:
            prev = chosen_by_ci.get(o["ci"])
            if prev is None or o["obs_ll"] > prev["obs_ll"]:
                chosen_by_ci[o["ci"]] = o

        # 纯拟声句：仅在可听实词语境 ±8s 内、无前景遮蔽且窄窗高置信直出时保留，不刷背景喘息
        for o in sfx_obs:
            if (
                o["matched"]
                and o["fov"] < 0.30
                and o["sc_bal"] >= -2.50
                and o["adv"] >= 3.20
                and any(abs(o["st_p"] - a["st_p"]) <= 8.0 for a in audible_sem)
            ):
                prev = chosen_by_ci.get(o["ci"])
                if prev is None or o["sc_bal"] > prev["sc_bal"]:
                    chosen_by_ci[o["ci"]] = o

    kept_all = sorted(chosen_by_ci.values(), key=lambda x: x["k"])
    raw_hits: List[Tuple[float, float, float, float]] = []

    def _project_from_home(ci_p: int, dt_val: float) -> Optional[List[Dict[str, Any]]]:
        src_toks = probe_home_spk.get(ci_p)
        if not src_toks:
            return None
        proj_toks: List[Dict[str, Any]] = []
        for r in src_toks:
            r2 = dict(r)
            r2["line_index"] = ci_p
            if not r2.get("skipped") and r2.get("original_start") is not None and r2.get("original_end") is not None:
                os_t = max(0.0, min(dur_target, float(r2["original_start"]) + dt_val))
                oe_t = max(os_t + 0.02, min(dur_target, float(r2["original_end"]) + dt_val))
                r2["original_start"] = os_t
                r2["original_end"] = oe_t
                r2["start"] = _format_time(os_t)
                r2["end"] = _format_time(oe_t)
            proj_toks.append(r2)
        return proj_toks

    last_en = -1.0
    n_kept = len(kept_all)
    for idx_it, it in enumerate(kept_all):
        ci = it["ci"]
        hst, hen = float(home_times[it["k"], 0]), float(home_times[it["k"], 1])
        dt_use = float(it["dt_used"])
        next_st_bound = (
            float(kept_all[idx_it + 1]["st_p"]) + 0.25
            if idx_it + 1 < n_kept and abs(float(kept_all[idx_it + 1]["dt_used"]) - dt_use) <= 1.0
            else dur_target + 1.0
        )
        use_ctc_refine = (
            it["matched"]
            and it["fov"] < 0.35
            and it["drift"] <= 1.35
            and it["sc_bal"] >= -3.60
        )
        if is_final_pass:
            tok_out: Optional[List[Dict[str, Any]]] = None
            if use_ctc_refine:
                pad = 1.40 if it["is_sem"] else 0.80
                vr_tok = slice_ctc_verify_clause(
                    toks_all[ci], ctx_target, channels_target, adv_target,
                    hst + dt_use, hen + dt_use, pad, fg_mask, fg_char_mask,
                    clause_tid_seqs[ci], build_tokens=True,
                )
                if vr_tok["matched"]:
                    cand_tok = []
                    for r in vr_tok["tokens"]:
                        r2 = dict(r)
                        r2["line_index"] = ci
                        cand_tok.append(r2)
                    inf_c = _clause_summary(cand_tok)
                    # 若窄窗精修越界挤占前后相邻可听句，则安全回退到精确 HOME+Δt 投影
                    if (
                        not inf_c["skipped"]
                        and inf_c["st"] >= last_en - 0.25
                        and inf_c["en"] <= next_st_bound
                    ):
                        tok_out = cand_tok
            if tok_out is None:
                tok_out = _project_from_home(ci, dt_use)
            if tok_out is not None:
                inf_o = _clause_summary(tok_out)
                if not inf_o["skipped"] and inf_o["st"] >= last_en - 0.25:
                    out_map[ci] = tok_out
                    last_en = max(last_en, float(inf_o["en"]))

        # Step 3 Pass-1：仅把具有直接正向声学支撑的实词锚点喂给主视角碰撞修复
        if it["is_sem"] and it["matched"] and it["obs_ll"] > 0.25:
            raw_hits.append((it["st_v"], it["en_v"], it["sc"], it["c_agree"]))

    return out_map, raw_hits


# ══════════════════════════════════════════════════════════════════════════
#  4B. 准确率优先 Utterance-HMM 客视角投影 (Precision-First Utterance-HMM)
# ══════════════════════════════════════════════════════════════════════════

def _make_skipped_clause_tokens(toks: Sequence[str], ci: int) -> List[Dict[str, Any]]:
    return [
        {"token": t, "score": 0.0, "skipped": True, "ono_skipped": True, "line_index": ci}
        for t in toks
    ]


def _project_clause_tokens(
    src_toks: Optional[Sequence[Dict[str, Any]]],
    ci: int,
    dt_val: float,
    dur_target: float,
) -> Optional[List[Dict[str, Any]]]:
    if not src_toks:
        return None
    proj_toks: List[Dict[str, Any]] = []
    for r in src_toks:
        r2 = dict(r)
        r2["line_index"] = ci
        if not r2.get("skipped") and r2.get("original_start") is not None and r2.get("original_end") is not None:
            os_t = max(0.0, min(dur_target, float(r2["original_start"]) + dt_val))
            oe_t = max(os_t + 0.02, min(dur_target, float(r2["original_end"]) + dt_val))
            r2["original_start"] = os_t
            r2["original_end"] = oe_t
            r2["start"] = _format_time(os_t)
            r2["end"] = _format_time(oe_t)
        proj_toks.append(r2)
    return proj_toks


def group_clauses_into_utterances(
    sem_list: Sequence[Tuple[int, float, float]],
    line_group: Sequence[int],
    max_pause_sec: float = 0.85,
    max_utt_sec: float = 6.0,
) -> List[List[int]]:
    """将连续语义子句合并为自然呼吸语段（Utterance），消除短句边界误砍与单句吞并。"""
    if not sem_list:
        return []
    utts: List[List[int]] = [[0]]
    u_st = float(sem_list[0][1])
    for k in range(1, len(sem_list)):
        ci_p, _, hen_p = sem_list[k - 1]
        ci_c, hst_c, hen_c = sem_list[k]
        same_lg = (
            ci_c < len(line_group)
            and ci_p < len(line_group)
            and line_group[ci_c] == line_group[ci_p]
        )
        pause = float(hst_c) - float(hen_p)
        if (same_lg or pause <= max_pause_sec) and (float(hen_c) - u_st <= max_utt_sec) and pause <= 2.2:
            utts[-1].append(k)
        else:
            utts.append([k])
            u_st = float(hst_c)
    return utts


def project_away_speaker_utterance_hmm(
    c_away: Sequence[int],
    probe_home_spk: Dict[int, List[Dict[str, Any]]],
    segs_spk: Sequence[Dict[str, Any]],
    H_hyb: np.ndarray,
    H_1hot: np.ndarray,
    F_tgts: Sequence[torch.Tensor],
    F_tgts_sq: Sequence[torch.Tensor],
    n_fft: int,
    ctx_target: Dict[str, Any],
    channels_target: Sequence[np.ndarray],
    adv_target: np.ndarray,
    norm_p_home: np.ndarray,
    act_home: np.ndarray,
    norm_t0: np.ndarray,
    act_t0: np.ndarray,
    fg_mask: np.ndarray,
    fg_char_mask: np.ndarray,
    toks_all: Sequence[Sequence[str]],
    onos_all: Sequence[int],
    surfaces_all: Sequence[str],
    clause_tid_seqs: Dict[int, List[int]],
    line_group: Sequence[int],
    is_final_pass: bool = True,
    exclude_clauses: Optional[Sequence[int]] = None,
    zero_cross: float = 0.85,
    llr_scale: float = 1.25,
    trans_pen: float = 1.4,
    switch_seg_pen: float = 1.4,
    boundary_prior: float = -0.7,
    min_run_peak_z: float = 1.80,
    min_single_z: float = 2.00,
    tol_f: int = 3,
    max_gap_sec: float = 45.0,
    borderline_out: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[Dict[int, List[Dict[str, Any]]], List[Tuple[float, float, float, float]]]:
    """准确率优先整句级多段联合 HMM 客视角投影：
    - 基于每角色平滑局部偏移曲线 dt_curve(t) 与窄容差（±60ms）后最大池化校准 FFT 双模板 Z_utt；
    - 统一 (1 + S) 状态对称 Viterbi + 边界负句修剪 + 连续段主锚峰确认（杜绝低分孤立幽灵岛）；
    - 单说话人目标时间轴排他（彻底消除同角色跨段重叠双字幕）；
    - 段内局部单调性 + 紧 CTC 微调（pad=0.50s, drift<=0.40s）。
    """
    tok_dict = _get_tokenizer_dict(ctx_target)
    T_t = int(channels_target[0].shape[0])
    dur_t = float(T_t) * FRAME_SEC
    out_map: Dict[int, List[Dict[str, Any]]] = {
        ci: _make_skipped_clause_tokens(toks_all[ci], ci) for ci in c_away
    }
    ex_set = set(exclude_clauses or ())
    if not segs_spk or not c_away:
        return out_map, []

    sem_list: List[Tuple[int, float, float]] = []
    sfx_list: List[Tuple[int, float, float]] = []
    for ci in c_away:
        if ci in ex_set:
            continue
        tids = clause_tid_seqs[ci]
        toks = toks_all[ci]
        inf_h = _clause_summary(probe_home_spk.get(ci, []))
        if inf_h["skipped"] or not tids or float(inf_h["en"]) <= float(inf_h["st"]):
            continue
        hst, hen = float(inf_h["st"]), float(inf_h["en"])
        surf = surfaces_all[ci] if ci < len(surfaces_all) else "".join(toks)
        is_sfx = _is_pure_sfx_clause(surf, toks, tok_dict=tok_dict)
        if onos_all[ci] == 0 and not is_sfx and len(tids) >= 2:
            sem_list.append((ci, hst, hen))
        else:
            sfx_list.append((ci, hst, hen))
    if not sem_list:
        return out_map, []

    sem_list.sort(key=lambda x: x[1])
    units = group_clauses_into_utterances(sem_list, line_group, max_pause_sec=0.85, max_utt_sec=6.0)
    U = len(units)
    u_bounds = [(sem_list[uk[0]][1], sem_list[uk[-1]][2]) for uk in units]
    segs_s = sorted(segs_spk, key=lambda s: float(s["src_st"]))
    S = len(segs_s)

    hsq_h = np.sum(H_hyb**2, axis=1).astype(np.float32)
    hsq_1 = np.sum(H_1hot**2, axis=1).astype(np.float32)

    E_mat = np.full((U, S + 1), -1e6, dtype=np.float64)
    E_mat[:, 0] = 0.0
    obs_info: Dict[Tuple[int, int], Dict[str, Any]] = {}

    for s_idx, seg in enumerate(segs_s):
        src_st, src_en = float(seg["src_st"]), float(seg["src_en"])
        has_p = any(j != s_idx and abs(float(segs_s[j]["src_en"]) - src_st) <= 30.0 for j in range(S))
        has_n = any(j != s_idx and abs(float(segs_s[j]["src_st"]) - src_en) <= 30.0 for j in range(S))
        pad_l = 12.0 if has_p else 22.0
        pad_r = 12.0 if has_n else 22.0

        c_us: List[int] = []
        c_sp: List[Tuple[int, int]] = []
        c_dts: List[float] = []
        for u_i, (ust, uen) in enumerate(u_bounds):
            umid = 0.5 * (ust + uen)
            if not (src_st - pad_l <= umid <= src_en + pad_r):
                continue
            dt_loc = eval_dt_curve(seg, umid)
            if ust + dt_loc < -0.25 or uen + dt_loc > dur_t + 0.25 or uen <= ust + 0.04:
                continue
            c_us.append(u_i)
            c_sp.append((max(0, int(round(ust / FRAME_SEC))), min(int(H_hyb.shape[0]), int(round(uen / FRAME_SEC)))))
            c_dts.append(dt_loc)
        if not c_us:
            continue

        zhs = batch_utterance_local_dt_z_fft(H_hyb, hsq_h, F_tgts, F_tgts_sq, T_t, n_fft, c_sp, c_dts, tol_f=tol_f)
        z1s = batch_utterance_local_dt_z_fft(H_1hot, hsq_1, F_tgts, F_tgts_sq, T_t, n_fft, c_sp, c_dts, tol_f=tol_f)
        for idx_c, u_i in enumerate(c_us):
            ust, uen = u_bounds[u_i]
            dt_loc = c_dts[idx_c]
            st_p, en_p = ust + dt_loc, uen + dt_loc
            ft0 = max(0, min(T_t - 1, int(round(st_p / FRAME_SEC))))
            ft1 = max(ft0 + 1, min(T_t, int(round(en_p / FRAME_SEC))))
            fov = float(np.mean(fg_mask[ft0:ft1])) if fg_mask is not None else 0.0
            zh, z1 = float(zhs[idx_c]), float(z1s[idx_c])
            ze = 0.60 * zh + 0.40 * z1
            raw_llr = llr_scale * (ze - zero_cross)
            if fov < 0.40:
                obs_ll = float(np.clip(raw_llr, -2.5, 4.0))
            else:
                obs_ll = float(min(2.0, raw_llr * (1.0 - 0.40 * fov))) if ze >= zero_cross + 0.80 else 0.0
            E_mat[u_i, s_idx + 1] = obs_ll
            obs_info[(u_i, s_idx + 1)] = {
                "dt": dt_loc,
                "st_p": max(0.0, st_p),
                "en_p": min(dur_t, en_p),
                "fov": fov,
                "z_h": zh,
                "z_1": z1,
                "z_eff": ze,
                "obs_ll": obs_ll,
                "seg_zc": float(seg.get("z_coh", 6.0)),
            }

    # 统一 (1 + S) 状态对称 Viterbi
    u_gaps = [0.0] + [max(0.0, u_bounds[i][0] - u_bounds[i - 1][1]) for i in range(1, U)]
    states = np.zeros(U, dtype=np.int32)
    i0 = 0
    while i0 < U:
        i1 = i0 + 1
        while i1 < U and u_gaps[i1] <= max_gap_sec:
            i1 += 1
        m = i1 - i0
        dp = np.full((m, S + 1), -1e12, dtype=np.float64)
        bpa = np.zeros((m, S + 1), dtype=np.int32)
        dp[0, 0] = 0.0
        for s in range(1, S + 1):
            if E_mat[i0, s] > -1e5:
                dp[0, s] = boundary_prior + E_mat[i0, s]
        for j in range(1, m):
            prev = dp[j - 1]
            tp_e = trans_pen * max(0.60, 1.0 - 0.03 * max(0.0, u_gaps[i0 + j] - 3.0))
            for s in range(S + 1):
                if E_mat[i0 + j, s] <= -1e5:
                    continue
                bv, bpi = -1e18, 0
                for p in range(S + 1):
                    if prev[p] <= -1e11:
                        continue
                    pen = 0.0 if p == s else (tp_e if (p == 0 or s == 0) else switch_seg_pen)
                    if prev[p] - pen > bv:
                        bv, bpi = float(prev[p]) - pen, p
                dp[j, s] = bv + E_mat[i0 + j, s]
                bpa[j, s] = bpi
        ts_end = dp[m - 1].copy()
        for s in range(1, S + 1):
            if ts_end[s] > -1e11:
                ts_end[s] += boundary_prior
        st = int(np.argmax(ts_end))
        for j in range(m - 1, -1, -1):
            states[i0 + j] = st
            st = int(bpa[j, st])
        i0 = i1

    # 边界负句修剪 + 连续段主锚峰确认（Precision-First）
    runs: List[List[Tuple[int, int, Dict[str, Any]]]] = []
    u = 0
    while u < U:
        st_s = int(states[u])
        if st_s == 0:
            u += 1
            continue
        u0 = u
        while u < U and int(states[u]) == st_s:
            u += 1
        u1 = u - 1
        a, b = u0, u1
        while a <= b and (a, st_s) in obs_info and obs_info[(a, st_s)]["fov"] < 0.35 and obs_info[(a, st_s)]["obs_ll"] < 0.0:
            states[a] = 0
            a += 1
        while b >= a and (b, st_s) in obs_info and obs_info[(b, st_s)]["fov"] < 0.35 and obs_info[(b, st_s)]["obs_ll"] < 0.0:
            states[b] = 0
            b -= 1
        if a > b:
            continue
        cr = [(ui, st_s, obs_info[(ui, st_s)]) for ui in range(a, b + 1) if (ui, st_s) in obs_info]
        if not cr:
            continue
        rmax = max(x[2]["z_eff"] for x in cr)
        req_z = min_single_z if len(cr) == 1 else min_run_peak_z
        if rmax < req_z:
            for ui in range(a, b + 1):
                states[ui] = 0
            continue
        runs.append(cr)

    # 单说话人目标时间轴排他
    sup_us: set = set()
    for i in range(len(runs)):
        ti0 = min(x[2]["st_p"] for x in runs[i])
        ti1 = max(x[2]["en_p"] for x in runs[i])
        for j in range(i + 1, len(runs)):
            if runs[i][0][1] == runs[j][0][1]:
                continue
            tj0 = min(x[2]["st_p"] for x in runs[j])
            tj1 = max(x[2]["en_p"] for x in runs[j])
            ov0, ov1 = max(ti0, tj0), min(ti1, tj1)
            if ov1 - ov0 < 0.5:
                continue
            in_i = [x for x in runs[i] if x[2]["en_p"] >= ov0 - 1.0 and x[2]["st_p"] <= ov1 + 1.0]
            in_j = [x for x in runs[j] if x[2]["en_p"] >= ov0 - 1.0 and x[2]["st_p"] <= ov1 + 1.0]
            si = sum(max(0.0, x[2]["z_eff"]) for x in in_i) + 0.5 * runs[i][0][2]["seg_zc"]
            sj = sum(max(0.0, x[2]["z_eff"]) for x in in_j) + 0.5 * runs[j][0][2]["seg_zc"]
            for x in (in_j if si >= sj else in_i):
                sup_us.add(x[0])

    kept_items: List[Dict[str, Any]] = []
    for u_i in range(U):
        st_s = int(states[u_i])
        if st_s <= 0 or u_i in sup_us or (u_i, st_s) not in obs_info:
            continue
        ob = obs_info[(u_i, st_s)]
        dt_loc = float(ob["dt"])
        for k in units[u_i]:
            ci, hst, hen = sem_list[k]
            st_p, en_p = max(0.0, hst + dt_loc), min(dur_t, hen + dt_loc)
            if en_p <= st_p + 0.04:
                continue
            ft0 = max(0, min(T_t - 1, int(round(st_p / FRAME_SEC))))
            ft1 = max(ft0 + 1, min(T_t, int(round(en_p / FRAME_SEC))))
            fov_c = float(np.mean(fg_mask[ft0:ft1])) if fg_mask is not None else 0.0
            kept_items.append({
                "ci": ci, "hst": hst, "hen": hen, "dt": dt_loc,
                "st_p": st_p, "en_p": en_p, "fov": fov_c,
                "seg_s": st_s, "is_sem": True, "z_eff": float(ob["z_eff"]),
            })

    # 纯拟声句：仅在最终输出时、紧邻可听实词锚点 ±8s 内且无前景遮蔽高置信保留
    if is_final_pass and kept_items:
        sem_anchors = list(kept_items)
        for ci, hst, hen in sfx_list:
            hmid = 0.5 * (hst + hen)
            best_a = None
            best_dist = 8.0
            for it in sem_anchors:
                d = abs(0.5 * (it["hst"] + it["hen"]) - hmid)
                if d <= best_dist:
                    best_dist = d
                    best_a = it
            if best_a is None:
                continue
            dt_use = float(best_a["dt"])
            st_p, en_p = hst + dt_use, hen + dt_use
            if st_p < 0.0 or en_p > dur_t or en_p <= st_p + 0.04:
                continue
            ft0 = max(0, min(T_t - 1, int(round(st_p / FRAME_SEC))))
            ft1 = max(ft0 + 1, min(T_t, int(round(en_p / FRAME_SEC))))
            if fg_mask is not None and float(np.mean(fg_mask[ft0:ft1])) >= 0.30:
                continue
            vr = slice_ctc_verify_clause(
                toks_all[ci], ctx_target, channels_target, adv_target,
                st_p, en_p, 0.50, fg_mask, fg_char_mask, clause_tid_seqs[ci], build_tokens=False,
            )
            if vr["matched"] and float(vr["sc_bal"]) >= -2.50 and float(vr["adv"]) >= 3.20:
                kept_items.append({
                    "ci": ci, "hst": hst, "hen": hen, "dt": dt_use,
                    "st_p": st_p, "en_p": en_p, "fov": float(vr["fg_overlap"]),
                    "seg_s": int(best_a["seg_s"]), "is_sem": False, "z_eff": 2.0,
                })

    kept_items.sort(key=lambda x: x["hst"])
    raw_hits: List[Tuple[float, float, float, float]] = []

    n_k = len(kept_items)
    seg_last_en = -1.0
    prev_seg = -1
    for idx_it, it in enumerate(kept_items):
        ci = int(it["ci"])
        seg_s = int(it["seg_s"])
        if seg_s != prev_seg:
            seg_last_en = -1.0
            prev_seg = seg_s
        dt_use = float(it["dt"])

        if not is_final_pass:
            # Pass-1（供 Step 3 refine_home_segments 使用）：仅导出高置信无遮蔽实词锚点
            if it["is_sem"] and it["z_eff"] >= zero_cross + 0.50 and it["fov"] < 0.35:
                c_agree = _coop_cross_view_agreement(
                    norm_p_home, act_home, norm_t0, act_t0, it["hst"], it["hen"], dt_use
                )
                raw_hits.append((float(it["st_p"]), float(it["en_p"]), -2.0, float(c_agree)))
            continue

        next_st_bound = (
            float(kept_items[idx_it + 1]["st_p"]) + 0.20
            if idx_it + 1 < n_k and int(kept_items[idx_it + 1]["seg_s"]) == seg_s
            else dur_t + 1.0
        )
        tok_out: Optional[List[Dict[str, Any]]] = None
        if it["fov"] < 0.30:
            vr_tok = slice_ctc_verify_clause(
                toks_all[ci], ctx_target, channels_target, adv_target,
                it["hst"] + dt_use, it["hen"] + dt_use, 0.50,
                fg_mask, fg_char_mask, clause_tid_seqs[ci], build_tokens=True,
            )
            if vr_tok["matched"] and float(vr_tok["sc_bal"]) >= -3.40:
                dr = abs(
                    0.5 * (float(vr_tok["start_sec"]) + float(vr_tok["end_sec"]))
                    - 0.5 * (float(it["st_p"]) + float(it["en_p"]))
                )
                if dr <= 0.40:
                    cand = [dict(r, line_index=ci) for r in vr_tok["tokens"]]
                    inf_c = _clause_summary(cand)
                    if not inf_c["skipped"] and float(inf_c["st"]) >= seg_last_en - 0.20 and float(inf_c["en"]) <= next_st_bound:
                        tok_out = cand
        if tok_out is None:
            tok_out = _project_clause_tokens(probe_home_spk.get(ci), ci, dt_use, dur_t)
        if tok_out is not None:
            inf_o = _clause_summary(tok_out)
            if not inf_o["skipped"] and float(inf_o["st"]) >= seg_last_en - 0.20:
                out_map[ci] = tok_out
                seg_last_en = max(seg_last_en, float(inf_o["en"]))

    # 零额外推理导出客视角灰区可疑候选（供双视角声学体检上报给 AI 定点实听）：
    # - 仅限已验证 per_spk_dt 同步段覆盖范围内（自然 100% 排除单侧删剪/不同步独处/确定不存在区）；
    # - 严格排除无遮蔽真静音（fov < 0.35 且 z_eff < 0.45）及与已保留同角色客视角句重叠的竞争落败项。
    if is_final_pass and borderline_out is not None:
        kept_away_spans: List[Tuple[float, float]] = []
        for ci_k in out_map:
            inf_k = _clause_summary(out_map[ci_k])
            if not inf_k["skipped"] and float(inf_k["en"]) > float(inf_k["st"]):
                kept_away_spans.append((float(inf_k["st"]), float(inf_k["en"])))

        for u_i in range(U):
            u_cis = [int(sem_list[k][0]) for k in units[u_i]]
            if any(not _clause_summary(out_map[ci_u])["skipped"] for ci_u in u_cis):
                continue
            cands_u = [obs_info[(u_i, s)] for s in range(1, S + 1) if (u_i, s) in obs_info]
            if not cands_u:
                continue
            best_ob = max(cands_u, key=lambda o: float(o["z_eff"]))
            ze = float(best_ob["z_eff"])
            fov = float(best_ob["fov"])
            if not ((fov < 0.35 and ze >= 0.45) or (fov >= 0.35 and ze >= 0.25)):
                continue
            st_p, en_p = float(best_ob["st_p"]), float(best_ob["en_p"])
            if en_p <= st_p + 0.04:
                continue
            mid_p = 0.5 * (st_p + en_p)
            if any(
                (kst - 0.10 <= mid_p <= ken + 0.10) or (min(en_p, ken) - max(st_p, kst) >= 0.30)
                for kst, ken in kept_away_spans
            ):
                continue
            if u_i in sup_us:
                drop_reason = "target_exclusivity"
            elif ze >= zero_cross:
                drop_reason = "run_peak_gate"
            elif fov >= 0.35:
                drop_reason = "fg_masked"
            else:
                drop_reason = "borderline_z"
            borderline_out.append({
                "clause_indices": u_cis,
                "clause_index": u_cis[0],
                "start": round(st_p, 2),
                "end": round(en_p, 2),
                "z_eff": round(ze, 2),
                "z_h": round(float(best_ob["z_h"]), 2),
                "z_1": round(float(best_ob["z_1"]), 2),
                "fov": round(fov, 2),
                "dt": round(float(best_ob["dt"]), 2),
                "seg_z_coh": round(float(best_ob["seg_zc"]), 2),
                "drop_reason": drop_reason,
            })

    return out_map, raw_hits


# ══════════════════════════════════════════════════════════════════════════
#  3.5 SHARED 双视角物理同步一致性修复 (Non-Circular Dual-View SHARED Repair)
# ══════════════════════════════════════════════════════════════════════════

def _eval_dt_curve_for_segs(
    segs: Sequence[Dict[str, Any]], t_src: float, pad: float = 8.0
) -> Optional[Tuple[float, Dict[str, Any]]]:
    best = None
    best_key = (1e9, 0.0)
    for s in segs:
        st, en = float(s["src_st"]), float(s["src_en"])
        if st - pad <= t_src <= en + pad:
            dist = 0.0 if (st <= t_src <= en) else min(abs(t_src - st), abs(t_src - en))
            key = (dist, -float(s.get("z_coh", 6.0)))
            if best is None or key < best_key:
                best = s
                best_key = key
    if best is None:
        return None
    return eval_dt_curve(best, t_src), best


def _joint_realign_shared_run(
    run_cis: List[int],
    alignment_tokens: Sequence[Sequence[str]],
    line_group: Sequence[int],
    ono_clause_flags: Sequence[int],
    clause_surfaces: Optional[Sequence[str]],
    clause_speakers: Sequence[Any],
    ctx_A: Dict[str, Any],
    coop_A_np: np.ndarray,
    coop_B_np: np.ndarray,
    a_lo: float,
    a_hi: float,
    dt_AB: float,
) -> Optional[Dict[int, Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]]]:
    """在相邻已同步锚点之间用 0.5*(coop_A(t) + coop_B(t - dt_AB)) 对模糊闷音 SHARED 矛盾段联合重对齐。"""
    T_A = int(coop_A_np.shape[0])
    T_B = int(coop_B_np.shape[0])
    dur_A = float(T_A) * FRAME_SEC
    dur_B = float(T_B) * FRAME_SEC
    f0 = max(0, int(round(max(0.0, a_lo) / FRAME_SEC)))
    f1 = min(T_A, int(round(min(dur_A, a_hi) / FRAME_SEC)))
    if f1 - f0 < 25:
        return None
    sh_b = int(round((-dt_AB) / FRAME_SEC))
    fb0, fb1 = f0 + sh_b, f1 + sh_b
    if fb0 < 0 or fb1 > T_B:
        c0 = max(0, -fb0)
        c1 = min(f1 - f0, T_B - fb0)
        if c1 - c0 < 25:
            return None
        f0 += c0
        f1 = f0 + (c1 - c0)
        fb0 = f0 + sh_b
        fb1 = f1 + sh_b

    L = f1 - f0
    em_joint = (0.5 * coop_A_np[f0:f1] + 0.5 * coop_B_np[fb0:fb1]).astype(np.float32)
    hse_full = ctx_A.get("head_silence_end")
    if isinstance(hse_full, np.ndarray) and len(hse_full) >= f1:
        hse_sub = np.maximum(0, hse_full[f0:f1].astype(np.int32) - np.int32(f0))
    else:
        hse_sub = np.zeros(L, dtype=np.int32)
    rms_full = ctx_A.get("mono_rms")
    rms_sub = (
        rms_full[f0:f1].astype(np.float32)
        if isinstance(rms_full, np.ndarray) and len(rms_full) >= f1
        else np.zeros(L, dtype=np.float32)
    )
    sfm_full = ctx_A.get("speech_frame_mask")
    sfm_sub = sfm_full[f0:f1] if isinstance(sfm_full, np.ndarray) and len(sfm_full) >= f1 else None

    sub_ctx = {
        "emission": torch.from_numpy(em_joint).unsqueeze(0),
        "tokenizer": ctx_A["tokenizer"],
        "tokenizer_dict": _get_tokenizer_dict(ctx_A),
        "blank": int(ctx_A.get("blank", 0)),
        "ignored_classes": ctx_A.get("ignored_classes", ()),
        "dur_sec": float(L) * FRAME_SEC,
        "total_frames": int(L),
        "head_silence_end": hse_sub,
        "speech_frame_mask": sfm_sub,
        "mono_rms": rms_sub,
        "mono_floor": float(ctx_A.get("mono_floor", -60.0)),
    }
    res = _align_subset_clauses(
        sub_indices=run_cis,
        alignment_tokens=alignment_tokens,
        line_group=list(line_group),
        ono_clause_flags=list(ono_clause_flags),
        enable_silence_snap=False,
        acoustic_ctx=sub_ctx,
        custom_emission_2d=torch.from_numpy(em_joint),
        enable_ono_skip=False,
        enable_word_skip=False,
        clause_surfaces=clause_surfaces,
        clause_speakers=list(clause_speakers),
    )
    t_off_A = float(f0) * FRAME_SEC
    out: Dict[int, Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = {}
    for ci in run_cis:
        toks_r = res.get(ci)
        if not toks_r:
            continue
        inf = _clause_summary(toks_r)
        if inf["skipped"] or float(inf["en"]) <= float(inf["st"]) + 0.03:
            continue
        toks_A = _project_clause_tokens(toks_r, ci, t_off_A, dur_A)
        toks_B = _project_clause_tokens(toks_r, ci, t_off_A - dt_AB, dur_B)
        if toks_A is not None and toks_B is not None:
            out[ci] = (toks_A, toks_B)
    return out if out else None


def repair_shared_synchrony(
    spk_to_clauses: Dict[str, List[int]],
    spk_sides: Dict[str, List[Optional[str]]],
    refined_A: Dict[str, Dict[int, List[Dict[str, Any]]]],
    refined_B: Dict[str, Dict[int, List[Dict[str, Any]]]],
    per_spk_dt: Dict[Tuple[str, str], List[Dict[str, Any]]],
    per_spk_fft: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray, List[torch.Tensor], List[torch.Tensor], int]],
    ctx_A: Dict[str, Any],
    ctx_B: Dict[str, Any],
    ch_A: Sequence[np.ndarray],
    ch_B: Sequence[np.ndarray],
    adv_A: np.ndarray,
    adv_B: np.ndarray,
    alignment_tokens: Sequence[Sequence[str]],
    line_group: Sequence[int],
    ono_clause_flags: Sequence[int],
    clause_surfaces: Optional[Sequence[str]],
    clause_speakers: Sequence[Any],
    clause_tid_seqs: Dict[int, List[int]],
) -> Dict[str, int]:
    """非循环双视角 SHARED 物理同步一致性修复（原地更新 refined_A / refined_B）：
    - 仅当两视角单轨探针在 SHARED 块内违背已验证物理时钟 |t_A - t_B - dt_AB| > 2.5s
      （或在无同步空档单侧坍塌）时激活；
    - 以真实台词文本双视角 CTC 交叉打分 + 零串音 H_1hot 连续段联合判决（杜绝 H_hyb 自相关循环偏差）；
    - 严守不伤好句守卫（清晰未抢音句 sc >= -2.50 绝不被更弱对侧覆盖）；
    - 支持单侧剪辑幽灵精准剔除、单侧漂移投影修复及模糊闷音段双视角联合重对齐。
    """
    stats = {"fixed_A": 0, "fixed_B": 0, "dropped_A": 0, "dropped_B": 0, "joint": 0}
    coop_A_np = ch_A[0]
    coop_B_np = ch_B[0]
    T_A, T_B = int(coop_A_np.shape[0]), int(coop_B_np.shape[0])
    dur_A, dur_B = float(T_A) * FRAME_SEC, float(T_B) * FRAME_SEC

    def _build_oth_spans(
        refined_side: Dict[str, Dict[int, List[Dict[str, Any]]]], excl_spk: str
    ) -> List[Tuple[float, float, float]]:
        spans: List[Tuple[float, float, float]] = []
        for osp, cl_o in spk_to_clauses.items():
            if osp == excl_spk or osp not in refined_side:
                continue
            pmap = refined_side[osp]
            for oci in cl_o:
                if ono_clause_flags[oci] != 0 or len(alignment_tokens[oci]) < 2:
                    continue
                inf = _clause_summary(pmap.get(oci, []))
                if not inf["skipped"] and float(inf["dur"]) >= 0.15 and float(inf["score"]) >= -3.60:
                    spans.append((float(inf["st"]), float(inf["en"]), float(inf["score"])))
        return spans

    def _cont_frac(st: float, en: float, my_sc: float, spans: Sequence[Tuple[float, float, float]]) -> float:
        dur = max(1e-3, en - st)
        ov = 0.0
        for ost, oen, osc in spans:
            if osc >= my_sc + 0.25:
                o = min(en, oen) - max(st, ost)
                if o > 0.0:
                    ov += o
        return min(1.0, ov / dur)

    for spk, cl in spk_to_clauses.items():
        if spk not in refined_A or spk not in refined_B:
            continue
        sides = spk_sides.get(spk, [])
        segs_A2B = per_spk_dt.get((spk, "A"), [])
        segs_B2A = per_spk_dt.get((spk, "B"), [])
        if not segs_A2B and not segs_B2A:
            continue

        oth_A = _build_oth_spans(refined_A, spk)
        oth_B = _build_oth_spans(refined_B, spk)

        synced_A: Dict[int, Tuple[float, float]] = {}
        synced_B: Dict[int, Tuple[float, float]] = {}
        bad_items: List[Dict[str, Any]] = []

        for k, ci in enumerate(cl):
            if k >= len(sides) or sides[k] != "SHARED":
                continue
            if ono_clause_flags[ci] != 0 or len(clause_tid_seqs[ci]) < 2:
                continue
            ia = _clause_summary(refined_A[spk].get(ci, []))
            ib = _clause_summary(refined_B[spk].get(ci, []))
            if ia["skipped"] or ib["skipped"]:
                continue
            stA, enA, scA = float(ia["st"]), float(ia["en"]), float(ia["score"])
            stB, enB, scB = float(ib["st"]), float(ib["en"]), float(ib["score"])
            tA, tB = 0.5 * (stA + enA), 0.5 * (stB + enB)
            dt_obs = tA - tB
            cov_A2B = _eval_dt_curve_for_segs(segs_A2B, tA, pad=8.0)
            cov_B2A = _eval_dt_curve_for_segs(segs_B2A, tB, pad=8.0)
            exps: List[float] = []
            if cov_A2B is not None:
                exps.append(-cov_A2B[0])
            if cov_B2A is not None:
                exps.append(+cov_B2A[0])

            if exps and min(abs(dt_obs - x) for x in exps) <= 2.5:
                synced_A[k] = (stA, enA)
                synced_B[k] = (stB, enB)
                continue
            if not exps:
                if (
                    (scA <= -5.0 and scB >= -4.0 and scB - scA >= 1.5)
                    or (scB <= -5.0 and scA >= -4.0 and scA - scB >= 1.5)
                ):
                    bad_items.append({
                        "k": k, "ci": ci, "stA": stA, "enA": enA, "scA": scA,
                        "stB": stB, "enB": enB, "scB": scB,
                        "cov_A2B": None, "cov_B2A": None, "kind": "UNSYNCED",
                    })
                continue
            bad_items.append({
                "k": k, "ci": ci, "stA": stA, "enA": enA, "scA": scA,
                "stB": stB, "enB": enB, "scB": scB,
                "cov_A2B": cov_A2B, "cov_B2A": cov_B2A, "kind": "CONTRADICT",
            })

        if not bad_items:
            continue

        # 仅使用零串音 H_1hot 评估跨视角匹配 Z（杜绝 H_hyb 自相关循环偏差）
        z1_A2B: Dict[int, float] = {}
        z1_B2A: Dict[int, float] = {}
        for dst, src_cov_key, z_dict, T_dst, dur_dst in (
            ("B", "cov_A2B", z1_A2B, T_B, dur_B),
            ("A", "cov_B2A", z1_B2A, T_A, dur_A),
        ):
            if (spk, dst) not in per_spk_fft:
                continue
            _Hh, H1_src, Ft_dst, Fsq_dst, nfft_dst = per_spk_fft[(spk, dst)]
            hsq_1 = np.sum(H1_src**2, axis=1).astype(np.float32)
            sp_l, dt_l, idx_l = [], [], []
            for idx_i, it in enumerate(bad_items):
                cov = it[src_cov_key]
                if cov is None:
                    continue
                st_s, en_s = (it["stA"], it["enA"]) if dst == "B" else (it["stB"], it["enB"])
                fs0 = max(0, int(round(st_s / FRAME_SEC)))
                fs1 = min(int(H1_src.shape[0]), int(round(en_s / FRAME_SEC)))
                if fs1 - fs0 >= 3 and 0.0 <= st_s + cov[0] and en_s + cov[0] <= dur_dst:
                    sp_l.append((fs0, fs1))
                    dt_l.append(cov[0])
                    idx_l.append(idx_i)
            if idx_l:
                z1s = batch_utterance_local_dt_z_fft(H1_src, hsq_1, Ft_dst, Fsq_dst, T_dst, nfft_dst, sp_l, dt_l, tol_f=3)
                for ii, zv in zip(idx_l, z1s):
                    z_dict[ii] = float(zv)

        for idx_i, it in enumerate(bad_items):
            ci = int(it["ci"])
            toks, tids = alignment_tokens[ci], clause_tid_seqs[ci]
            cA = _cont_frac(it["stA"], it["enA"], it["scA"], oth_A)
            cB = _cont_frac(it["stB"], it["enB"], it["scB"], oth_B)
            it["cA"], it["cB"] = cA, cB
            it["z1_A2B"] = z1_A2B.get(idx_i, -1.0)
            it["z1_B2A"] = z1_B2A.get(idx_i, -1.0)

            sc_A_at_B, proj_A_span, proj_A_toks = -7.5, None, None
            if it["cov_B2A"] is not None:
                dt_b2a = float(it["cov_B2A"][0])
                p_st, p_en = it["stB"] + dt_b2a, it["enB"] + dt_b2a
                if 0.0 <= p_st and p_en <= dur_A and p_en > p_st + 0.04:
                    proj_A_span = (p_st, p_en)
                    vr = slice_ctc_verify_clause(
                        toks, ctx_A, ch_A, adv_A, p_st, p_en, 0.50, None, None, tids, build_tokens=True
                    )
                    if vr["matched"]:
                        sc_A_at_B = float(np.clip(vr["sc_bal"], -7.5, -0.3))
                        if (
                            abs(0.5 * (float(vr["start_sec"]) + float(vr["end_sec"])) - 0.5 * (p_st + p_en)) <= 0.40
                            and float(vr["sc_bal"]) >= -3.40
                        ):
                            proj_A_span = (float(vr["start_sec"]), float(vr["end_sec"]))
                            proj_A_toks = [dict(r, line_index=ci) for r in vr["tokens"]]

            sc_B_at_A, proj_B_span, proj_B_toks = -7.5, None, None
            if it["cov_A2B"] is not None:
                dt_a2b = float(it["cov_A2B"][0])
                p_st, p_en = it["stA"] + dt_a2b, it["enA"] + dt_a2b
                if 0.0 <= p_st and p_en <= dur_B and p_en > p_st + 0.04:
                    proj_B_span = (p_st, p_en)
                    vr = slice_ctc_verify_clause(
                        toks, ctx_B, ch_B, adv_B, p_st, p_en, 0.50, None, None, tids, build_tokens=True
                    )
                    if vr["matched"]:
                        sc_B_at_A = float(np.clip(vr["sc_bal"], -7.5, -0.3))
                        if (
                            abs(0.5 * (float(vr["start_sec"]) + float(vr["end_sec"])) - 0.5 * (p_st + p_en)) <= 0.40
                            and float(vr["sc_bal"]) >= -3.40
                        ):
                            proj_B_span = (float(vr["start_sec"]), float(vr["end_sec"]))
                            proj_B_toks = [dict(r, line_index=ci) for r in vr["tokens"]]

            it["sc_A_at_B"], it["sc_B_at_A"] = sc_A_at_B, sc_B_at_A
            it["proj_A"], it["proj_B"] = proj_A_span, proj_B_span
            it["proj_A_toks"], it["proj_B_toks"] = proj_A_toks, proj_B_toks
            scA_eff = float(np.clip(it["scA"], -7.5, -0.3)) - 2.5 * cA
            scB_eff = float(np.clip(it["scB"], -7.5, -0.3)) - 2.5 * cB
            it["ev_B_true"] = (
                (scB_eff + sc_A_at_B + 0.40 * float(np.clip(it["z1_B2A"], -2.0, 4.0)))
                - (scA_eff + sc_B_at_A + 0.40 * float(np.clip(it["z1_A2B"], -2.0, 4.0)))
            )

        sync_ks = sorted(synced_A.keys())
        runs: List[List[Dict[str, Any]]] = []
        for it in bad_items:
            if runs:
                prev_k = int(runs[-1][-1]["k"])
                if not any(prev_k < sk < int(it["k"]) for sk in sync_ks) and (int(it["k"]) - prev_k) <= 25:
                    runs[-1].append(it)
                    continue
            runs.append([it])

        for run in runs:
            k_first, k_last = int(run[0]["k"]), int(run[-1]["k"])
            prev_sks = [sk for sk in sync_ks if sk < k_first]
            next_sks = [sk for sk in sync_ks if sk > k_last]
            a_lo = synced_A[prev_sks[-1]][1] - 0.3 if prev_sks else -1.0
            a_hi = synced_A[next_sks[0]][0] + 0.3 if next_sks else dur_A + 1.0
            b_lo = synced_B[prev_sks[-1]][1] - 0.3 if prev_sks else -1.0
            b_hi = synced_B[next_sks[0]][0] + 0.3 if next_sks else dur_B + 1.0

            mean_ev_B = float(np.mean([x["ev_B_true"] for x in run]))
            mean_scA = float(np.mean([x["scA"] for x in run]))
            mean_scB = float(np.mean([x["scB"] for x in run]))
            mean_scA_proj = float(np.mean([x["sc_A_at_B"] for x in run]))
            mean_scB_proj = float(np.mean([x["sc_B_at_A"] for x in run]))
            mean_z1_B2A = float(np.mean([x["z1_B2A"] for x in run]))
            mean_z1_A2B = float(np.mean([x["z1_A2B"] for x in run]))
            min_margin = 1.20 if len(run) == 1 else 0.50

            if mean_ev_B >= min_margin:
                all_cut_A = (mean_scA <= -5.2 and mean_scB >= -4.4 and mean_scA_proj <= -5.4 and mean_z1_B2A < 0.40)
                for x in run:
                    ci = int(x["ci"])
                    if all_cut_A or (x["kind"] == "UNSYNCED" and x["scA"] <= -5.0):
                        refined_A[spk][ci] = _make_skipped_clause_tokens(alignment_tokens[ci], ci)
                        stats["dropped_A"] += 1
                    elif x["proj_A"] is not None:
                        if x["scA"] >= -2.50 and x["cA"] < 0.30 and x["scB"] < x["scA"] - 0.50 and x["sc_A_at_B"] < x["scA"]:
                            continue
                        nst, nen = x["proj_A"]
                        if a_lo - 0.5 <= nst and nen <= a_hi + 0.5:
                            toks_new = x["proj_A_toks"] or _project_clause_tokens(
                                refined_B[spk].get(ci), ci, float(x["cov_B2A"][0]), dur_A
                            )
                            if toks_new is not None:
                                refined_A[spk][ci] = toks_new
                                stats["fixed_A"] += 1
            elif (-mean_ev_B) >= min_margin:
                all_cut_B = (mean_scB <= -5.2 and mean_scA >= -4.4 and mean_scB_proj <= -5.4 and mean_z1_A2B < 0.40)
                for x in run:
                    ci = int(x["ci"])
                    if all_cut_B or (x["kind"] == "UNSYNCED" and x["scB"] <= -5.0):
                        refined_B[spk][ci] = _make_skipped_clause_tokens(alignment_tokens[ci], ci)
                        stats["dropped_B"] += 1
                    elif x["proj_B"] is not None:
                        if x["scB"] >= -2.50 and x["cB"] < 0.30 and x["scA"] < x["scB"] - 0.50 and x["sc_B_at_A"] < x["scB"]:
                            continue
                        nst, nen = x["proj_B"]
                        if b_lo - 0.5 <= nst and nen <= b_hi + 0.5:
                            toks_new = x["proj_B_toks"] or _project_clause_tokens(
                                refined_A[spk].get(ci), ci, float(x["cov_A2B"][0]), dur_B
                            )
                            if toks_new is not None:
                                refined_B[spk][ci] = toks_new
                                stats["fixed_B"] += 1
            elif len(run) >= 3 and prev_sks and next_sks and "tokenizer" in ctx_A:
                dts_ab: List[float] = []
                for x in run:
                    if x["cov_B2A"] is not None:
                        dts_ab.append(+float(x["cov_B2A"][0]))
                    elif x["cov_A2B"] is not None:
                        dts_ab.append(-float(x["cov_A2B"][0]))
                if dts_ab and (max(dts_ab) - min(dts_ab)) <= 1.5 and (a_hi - a_lo) <= 240.0:
                    dt_med = float(np.median(dts_ab))
                    gap_cis = [
                        cl[kk]
                        for kk in range(prev_sks[-1] + 1, next_sks[0])
                        if ono_clause_flags[cl[kk]] == 0
                    ]
                    if 3 <= len(gap_cis) <= 45:
                        j_res = _joint_realign_shared_run(
                            gap_cis, alignment_tokens, line_group, ono_clause_flags,
                            clause_surfaces, clause_speakers, ctx_A, coop_A_np, coop_B_np,
                            a_lo, a_hi, dt_med,
                        )
                        if j_res:
                            for x in run:
                                ci = int(x["ci"])
                                if ci in j_res:
                                    refined_A[spk][ci], refined_B[spk][ci] = j_res[ci]
                                    stats["joint"] += 1
    return stats



