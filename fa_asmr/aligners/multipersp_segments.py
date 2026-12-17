# -*- coding: utf-8 -*-
"""FA-ASMR V2 — 多视角主/客视角分块归属、单声源并发修复与 Δt 局部检索。"""
from __future__ import annotations

import copy
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .multipersp_ownership import audibility, conflicting_clock, contention_fraction, transition_costs

from fa_asmr.aligners.align_acoustic import FRAME_SEC
from fa_asmr.aligners.align_utils import _format_time
from fa_asmr.aligners.multipersp_acoustic import (
    _AudioSoloChecker,
    _active_phoneme_sim,
    _get_tokenizer_dict,
    _held_vowel_span,
    _is_pure_sfx_clause,
    _norm_spk,
    _stereo_phone_path,
    _unmasked_clause_mean_score,
    _waveform_matches,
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
    synced_strong = np.zeros(n_c, dtype=bool)

    for k, ci in enumerate(c_list):
        io = _clause_summary(probe_oth_spk[ci])
        if io["skipped"] or io["dur"] <= 0.05:
            continue
        t_oth = 0.5 * (float(io["st"]) + float(io["en"]))
        if _in_synced(t_oth):
            # 两侧都有强匹配且符合当前场景时差，不能作为删剪块内部的弱句跨过。
            it = _clause_summary(probe_tgt_spk[ci])
            if not it["skipped"] and min(io["score"], it["score"]) >= -3.15:
                t_tgt = 0.5 * (it["st"] + it["en"])
                dt = t_tgt - t_oth if other_side == "B" else t_oth - t_tgt
                synced_strong[k] = any(
                    s[st_key] <= t_oth <= s[en_key] and abs(dt - s["dt_AB"]) <= 2.5
                    for s in sim_segs
                )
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
            if (k - pk) <= 8 and non_anch_sem <= 2 and not synced_strong[pk + 1:k].any():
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
    costs: Optional[Sequence[float]] = None,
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
        penalty = switch_pen if costs is None else costs[k]
        c00 = dp[k - 1, 0]
        c10 = dp[k - 1, 1] - penalty
        if c00 >= c10:
            dp[k, 0], bp[k, 0] = c00 + e0, 0
        else:
            dp[k, 0], bp[k, 0] = c10 + e0, 1
        # 转移到 BORROW (1)
        c11 = dp[k - 1, 1]
        c01 = dp[k - 1, 0] - penalty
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
    evidence_out: Optional[Dict[int, Dict[str, Any]]] = None,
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

    evidence = {} if evidence_out is None else evidence_out
    dominance = [0.] * n_c
    pauses = [0.] * n_c
    ends = {}
    chorus = {ci for probes in (probes_A, probes_B)
              for peer, items in probes.items() if peer != spk for ci in items}
    for k, ci in enumerate(c_list):
        excluded = ci in excl_A_set or ci in excl_B_set
        ev = evidence[ci] = dict(
            role="chorus" if ci in chorus else "uncertain", anchor=False,
            relation="one_sided" if excluded else "unknown",
        )
        for side, probe in (("A",probe_A_spk), ("B",probe_B_spk)):
            row = _clause_summary(probe.get(ci, []))
            ev[side] = "undetected" if row["skipped"] else "weak"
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
                and float(s.get("B_st", -np.inf))-15. <= tB_m <= float(s.get("B_en", np.inf))+15.
            ]
            scored = []
            for dt_c in sorted({float(h["dt_AB"]) for h in hits}):
                dom_B = bool(qB >= qA)
                ps = _active_phoneme_sim(
                    norm_p_B if dom_B else norm_p_A, act_B if dom_B else act_A,
                    [(norm_p_A, act_A)] if dom_B else [(norm_p_B, act_B)],
                    stB if dom_B else stA, enB if dom_B else enA,
                    dt_c if dom_B else -dt_c, pad_steps=12,
                )
                if ps >= .22:
                    scored.append((ps, -abs(dt_c-dt_v), dt_c))
            if scored:
                sync_ok = True
                ev["relation"] = "synced"
                ev["dt_AB"] = max(scored)[2]
            elif hits:
                ev["relation"] = "unsynced"

        stolen_A = (not sync_ok) and okA and (contention_fraction(stA, enA, rawA, oth_A) >= 0.45)
        stolen_B = (not sync_ok) and okB and (contention_fraction(stB, enB, rawB, oth_B) >= 0.45)
        if stolen_A:
            qA = min(qA, -5.0)
        if stolen_B:
            qB = min(qB, -5.0)
        qA_arr[k], qB_arr[k] = qA, qB
        ev["A"] = audibility(okA, qA, rawA, stolen_A)
        ev["B"] = audibility(okB, qB, rawB, stolen_B)
        if ci not in chorus and "clear" in (ev["A"], ev["B"]):
            ev["role"] = spk
            if len(tids) >= 3 and ev["A"] == ev["B"] == "clear" and sync_ok:
                ev["anchor"] = True
                dt_arr[k] = ev["dt_AB"]
            if len(tids) >= 4 and okA and okB and not (stolen_A or stolen_B):
                dominance[k] = qA-qB
                if k-1 in ends:
                    pauses[k] = min(stA-ends[k-1][0], stB-ends[k-1][1])
                ends[k] = enA,enB

        ev_borrow_A[k] = _side_borrow_ev(okA, qA, rawA, stolen_A, okB, qB, rawB, stolen_B)
        ev_borrow_B[k] = _side_borrow_ev(okB, qB, rawB, stolen_B, okA, qA, rawA, stolen_A)

    costs = transition_costs(dominance, pauses, switch_pen)
    borrow_A = _viterbi_2state_keep_borrow(ev_borrow_A, switch_pen=switch_pen, costs=costs)
    borrow_B = _viterbi_2state_keep_borrow(ev_borrow_B, switch_pen=switch_pen, costs=costs)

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
            "k_start": ks, "k_end": ke, "home": st_name,
            "raw_clear": any(evidence[c_list[j]][side] == "clear" for j in range(ks,ke+1)
                             for side in ("AB" if st_name == "SHARED" else (st_name,))),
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
                W_win = int(f_hi - f_lo)
                if other_own_spans:
                    em_win = em_mod[f_lo:f_hi].clone()
                    for o_st, o_en in other_own_spans:
                        of0 = max(0, int(np.floor(o_st / FRAME_SEC)) - f_lo)
                        of1 = min(W_win, int(np.ceil(o_en / FRAME_SEC)) - f_lo)
                        if of1 > of0:
                            em_win[of0:of1, valid_cls] = -15.0
                            em_win[of0:of1, blank_id] = 0.0
                else:
                    em_win = em_mod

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
                    frame_window=(f_lo, f_hi),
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


def _verified_away_probes(
    clauses: Sequence[int], target: str,
    home: Dict[int, List[Dict[str, Any]]], guest: Dict[int, List[Dict[str, Any]]],
    scenes: Sequence[Dict[str, Any]], ono: Sequence[int], groups: Sequence[int],
    tids: Dict[int, List[int]], excluded: set[int],
    verify: Optional[Callable[[int, float, float], Dict[str, Any]]] = None,
) -> Dict[int, List[Dict[str, Any]]]:
    """缺角色时钟时，仅保留两侧独立命中且同一场景内连续互证的实词。"""
    result = {}
    run = []
    previous = None
    source = "B" if target == "A" else "A"

    def flush():
        if len(run) >= 3 and len({groups[i] for i in run}) >= 2:
            result.update((i, copy.deepcopy(guest[i])) for i in run)
            if verify is not None:
                followup(run[-1], *previous)
        run.clear()

    def followup(anchor, scene, dt, h_end, g_end):
        # 只再查紧邻的一行。两侧停顿长度可能不同，逐句使用客场实测边界，不递归扩展。
        pending = {}
        for ci in clauses[clauses.index(anchor) + 1:]:
            if ci >= len(groups) or groups[ci] == groups[anchor]:
                return
            if pending and groups[ci] != groups[next(iter(pending))]:
                break
            if ci in excluded or ono[ci] or len(tids[ci]) < 4:
                return
            h = _clause_summary(home.get(ci, []))
            if (h["skipped"] or h["score"] < -3. or not 0. <= h["st"] - h_end <= 5.
                    or h["en"] > scene[source + "_en"]):
                return
            v = verify(ci, h["st"] + dt, h["en"] + dt)
            if (not v["matched"] or v["sc_bal"] < -2.5 or v["adv"] < 3.2 or v["fg_overlap"] > .20
                    or v["start_sec"] < g_end or v["end_sec"] > scene[target + "_en"]
                    or v["end_sec"] - v["start_sec"] < .25 or len(v["tokens"]) != len(home[ci])):
                return
            pending[ci] = [dict(t, line_index=ci) for t in v["tokens"]]
            h_end, g_end = h["en"], v["end_sec"]
        if len(pending) >= 2:
            result.update(pending)

    for ci in clauses:
        if ci in excluded:
            flush()
            continue
        if ono[ci]:
            continue
        h = _clause_summary(home.get(ci, []))
        g = _clause_summary(guest.get(ci, []))
        if (ci >= len(groups) or len(tids[ci]) < 5 or h["skipped"] or g["skipped"]
                or min(h["score"], g["score"]) < -2.5 or min(h["dur"], g["dur"]) < .35):
            flush()
            continue
        # 场景时差只验证已有边界，不能代替缺失的客场发音。
        dt = g["st"] - h["st"]
        matches = [s for s in scenes
                   if s[source + "_st"] <= h["st"] and h["en"] <= s[source + "_en"]
                   and s[target + "_st"] <= g["st"] and g["en"] <= s[target + "_en"]
                   and abs(dt - (s["dt_AB"] if target == "A" else -s["dt_AB"])) <= .20]
        if len(matches) != 1 or abs(g["en"] - h["en"] - dt) > .20:
            flush()
            continue
        if run:
            scene, last_dt, h_end, g_end = previous
            if (matches[0] is not scene or abs(dt - last_dt) > .12
                    or not 0. <= h["st"] - h_end <= 10. or not 0. <= g["st"] - g_end <= 10.):
                flush()
        run.append(ci)
        previous = (matches[0], dt, h["en"], g["en"])
    flush()
    return result


def _recover_clock_gaps(
    out: Dict[int, List[Dict[str, Any]]], target: str,
    home: Dict[int, List[Dict[str, Any]]], guest: Dict[int, List[Dict[str, Any]]],
    scenes: Sequence[Dict[str, Any]], clocks: Sequence[Dict[str, Any]],
    ono: Sequence[int], tids: Dict[int, List[int]], excluded: set[int],
    verify: Callable[[int, float, float], Dict[str, Any]],
    groups: Sequence[int] = (),
) -> None:
    """角色时钟缺失或提前结束时，核验两侧独立命中的实词。只采用客轨原始边界。"""
    if not scenes:
        return
    source = "B" if target == "A" else "A"
    # 以秒表示的帧边界相减会有微小舍入误差，容差含端点。
    end_tolerance = 11 * FRAME_SEC + 1e-8
    occupied = [(r["st"], r["en"]) for r in map(_clause_summary, out.values()) if not r["skipped"]]
    anchors = {}
    pending = []
    for ci, tokens in out.items():
        if ci in excluded or ono[ci] or len(tids[ci]) < 6 or not _clause_summary(tokens)["skipped"]:
            continue
        h = _clause_summary(home.get(ci, []))
        g = _clause_summary(guest.get(ci, []))
        if (h["skipped"] or g["skipped"] or h["score"] < -2.5 or g["score"] < -3.05
                or min(h["dur"], g["dur"]) < .35 or abs(h["dur"] - g["dur"]) > end_tolerance):
            continue
        # 保留 HMM 的静音判定，包括分段边缘的最大搜索余量。
        mid = .5 * (h["st"] + h["en"])
        if any(s["src_st"] - 22. <= mid <= s["src_en"] + 22. for s in clocks):
            continue
        if any(g["st"] < end and g["en"] > start for start, end in occupied):
            continue
        shifts = [s["dt_AB"] if target == "A" else -s["dt_AB"] for s in scenes
                  if s[source + "_st"] <= h["st"] and h["en"] <= s[source + "_en"]
                  and s[target + "_st"] <= g["st"] and g["en"] <= s[target + "_en"]]
        if len(shifts) != 1 or abs(g["st"] - h["st"] - shifts[0]) > .11:
            continue
        if g["score"] < -2.5:
            # 弱客轨仅允许同一行的强锚点向后延续一句。两端都须在两帧内，禁止递推。
            if (ci < len(groups) and ci > 0 and groups[ci-1] == groups[ci]
                    and len(tids[ci]) >= 10 and h["score"] >= -2.
                    and max(abs(g[t] - h[t] - shifts[0]) for t in ("st", "en")) <= .04 + 1e-8):
                pending.append((ci, h, g, shifts[0]))
            continue
        check = verify(ci, h["st"] + shifts[0], h["en"] + shifts[0])
        if not check["matched"] or check["adv"] < 5. or abs(check["end_sec"] - g["en"]) > end_tolerance:
            continue
        # 长句前半被另一人遮挡时，要求两侧全句边界更紧，且客轨仍有完整的一秒以上尾音。
        full = check["sc_bal"] >= -3.4 and abs(check["start_sec"] - g["st"]) <= .46
        tail = (len(tids[ci]) >= 16 and min(h["score"], g["score"]) >= -2.
                and abs(h["dur"] - g["dur"]) <= .06 and check["sc_bal"] >= -4.5
                and check["adv"] >= 6. and check["start_sec"] >= g["st"]
                and check["end_sec"] - check["start_sec"] >= max(1., .45 * g["dur"]))
        if full or tail:
            out[ci] = copy.deepcopy(guest[ci])
            occupied.append((g["st"], g["en"]))
            if full:
                anchors[ci] = (g["en"], shifts[0])
    for ci, h, g, dt in pending:
        if ci-1 not in anchors:
            continue
        end, previous_dt = anchors[ci-1]
        if (dt != previous_dt or not 0. <= g["st"] - end <= 2.
                or any(g["st"] < b and g["en"] > a for a, b in occupied)):
            continue
        check = verify(ci, h["st"] + dt, h["en"] + dt)
        if (check["matched"] and check["adv"] >= 5. and check["sc_bal"] >= -3.4
                and abs(check["start_sec"] - g["st"]) <= .46
                and abs(check["end_sec"] - g["en"]) <= end_tolerance):
            out[ci] = copy.deepcopy(guest[ci])
            occupied.append((g["st"], g["en"]))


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
        # 峰值确认沿用 Viterbi 的断点，不能跨长停顿借用另一段的强峰。
        u += 1
        while u < U and int(states[u]) == st_s and u_gaps[u] <= max_gap_sec:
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
        # 已裁成局部坐标，标明窗口以便不可达时放弃本次联合候选。
        frame_window=(0, L),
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


def _repair_shared_inversions(
    run: Sequence[Dict[str, Any]], dst: str,
    target: Dict[int, List[Dict[str, Any]]], source: Dict[int, List[Dict[str, Any]]],
    cl: Sequence[int], sides: Sequence[Optional[str]], ono_flags: Sequence[int],
    alignment_tokens: Sequence[Sequence[str]], duration: float,
) -> int:
    """只处理本轮部分投影新造成的倒序。保留跨剪辑跳转，整组验证后才写回。"""
    src = "B" if dst == "A" else "A"
    forward, reverse = f"cov_{src}2{dst}", f"cov_{dst}2{src}"
    local = f"proj_{dst}_toks"
    fixed = 0
    for j in range(1, len(run)):
        left, right = run[j - 1], run[j]
        if not left[forward] or not right[forward] or left[forward][1] is not right[forward][1]:
            continue
        seg = right[forward][1]
        if not seg["src_st"] <= right[f"st{src}"] <= seg["src_en"]:
            continue
        a = _clause_summary(target[left["ci"]])
        b = _clause_summary(target[right["ci"]])
        if (a["skipped"] or b["skipped"] or a["st"] <= b["st"]
                or left[f"st{dst}"] > right[f"st{dst}"]
                or b["st"] >= right[f"st{dst}"] or a["st"] != left[f"st{dst}"]):
            continue

        # 第一种：弱同步边界挡住前句，但相邻两句在本侧都核验成功。
        verified = left[local] is not None and right[local] is not None
        lower_bound = -1
        if verified:
            if left[f"sc{dst}"] >= -3.40 or left[f"sc_{dst}_at_{src}"] <= left[f"sc{dst}"]:
                continue
        else:
            # 第二种：反向映射已结束，夹在两个同段投影之间的残留句仍留在旧轴。
            i = j - 1
            while i >= 0 and run[i][reverse] is None and run[i][forward] and run[i][forward][1] is seg:
                item = run[i]
                cur = _clause_summary(target[item["ci"]])
                if cur["skipped"] or cur["st"] != item[f"st{dst}"]:
                    break
                i -= 1
            if i < 0 or i == j - 1:
                continue
            prev = run[i]
            anchor = _clause_summary(target[prev["ci"]])
            if (anchor["skipped"] or not prev[forward] or prev[forward][1] is not seg
                    or anchor["st"] == prev[f"st{dst}"] or anchor["st"] >= b["st"]):
                continue
            lower_bound = prev["k"]

        # 逆向收集被越过的同角色语义邻句。只允许同一条真实覆盖曲线，禁止跨段外推。
        pending = {}
        next_st = b["st"]
        next_src = right[f"st{src}"]
        for k in range(right["k"] - 1, -1, -1):
            ci = cl[k]
            if ono_flags[ci]:
                continue
            old = _clause_summary(target.get(ci, []))
            if old["skipped"]:
                continue
            if old["st"] <= next_st:
                if old["en"] > next_st + 0.20:
                    pending.clear()
                break
            if sides[k] != "SHARED" or k <= lower_bound or len(pending) >= 3:
                pending.clear()
                break
            peer = _clause_summary(source.get(ci, []))
            t = 0.5 * (peer["st"] + peer["en"])
            if (peer["skipped"] or not seg["src_st"] <= t <= seg["src_en"]
                    or peer["st"] > next_src or next_src - peer["en"] > 8.0):
                pending.clear()
                break
            if not verified or k != left["k"]:
                # 纯时间投影不覆盖长实词的有效对齐，也不能越过双侧清晰的同步边界。
                if ((not verified and len(alignment_tokens[ci]) > 2)
                        or (verified and min(old["score"], peer["score"]) >= -3.40)
                        or (len(alignment_tokens[ci]) > 2 and max(old["score"], peer["score"]) >= -3.40)):
                    pending.clear()
                    break
                dt = eval_dt_curve(seg, t)
                if peer["st"] + dt < 0 or peer["en"] + dt > duration:
                    pending.clear()
                    break
                candidate = _project_clause_tokens(source[ci], ci, dt, duration)
            else:
                candidate = left[local]
            inf = _clause_summary(candidate or [])
            if inf["skipped"] or inf["en"] > next_st + 0.20 or inf["st"] >= next_st:
                pending.clear()
                break
            pending[ci] = candidate
            next_st, next_src = inf["st"], peer["st"]
        if left["ci"] in pending:
            target.update(pending)
            fixed += len(pending)
    return fixed


def _reuses_other_phones(
    phones: str, times: np.ndarray, speaker: str,
    track: Dict[str, Dict[int, List[Dict[str, Any]]]], ono_flags: Sequence[int],
) -> bool:
    """若至少一半音素已被同一时刻另一角色的相同读音解释，不能作为独立证据。"""
    pad = 2 * FRAME_SEC
    nearby = [
        tok for other, lines in track.items() if other != speaker
        for i, line in lines.items() if not ono_flags[i]
        for tok in line if not tok.get("skipped") and tok.get("token")
        and tok["original_end"] >= times[0] - pad and tok["original_start"] <= times[-1] + pad
    ]
    reused = sum(any(c in tok["token"] and tok["original_start"] - pad <= t <= tok["original_end"] + pad
                     for tok in nearby) for c, t in zip(phones, times))
    return reused * 2 >= len(phones)


def _recover_masked_shared(
    spk_to_clauses: Dict[str, List[int]],
    spk_sides: Dict[str, List[Optional[str]]],
    tracks: Sequence[Dict[str, Dict[int, List[Dict[str, Any]]]]],
    per_spk_dt: Dict[Tuple[str, str], List[Dict[str, Any]]],
    contexts: Sequence[Dict[str, Any]],
    channels: Sequence[Sequence[np.ndarray]],
    advantages: Sequence[np.ndarray],
    alignment_tokens: Sequence[Sequence[str]],
    ono_flags: Sequence[int],
    tids: Dict[int, List[int]],
) -> int:
    """两轨短句都误吸到同一长句时，核验紧邻的独立发音。

    双轨的位置同时更新，返回实际移动的子句数。冲突时只在原首词记录审听依据。
    """
    if len(spk_to_clauses) < 2:
        return 0
    # 在最终的两个时间轴上建索引。只让前后有可靠边界的空档参与，不能跨删剪猜时差。
    spans = {}
    shared = set()
    for spk, clauses in spk_to_clauses.items():
        for ci, side in zip(clauses, spk_sides.get(spk, ())):
            if ono_flags[ci]:
                continue
            pair = tuple(_clause_summary(tr.get(spk, {}).get(ci, [])) for tr in tracks)
            spans[ci] = pair
            if side == "SHARED" and all(not x["skipped"] and x["dur"] > 0 for x in pair):
                shared.add(ci)

    windows = []
    for spk, clauses in spk_to_clauses.items():
        visible = [i for i in clauses if i in spans]
        for prev, host in zip(visible, visible[1:]):
            if prev not in shared or host not in shared or len(alignment_tokens[host]) < 5:
                continue
            if all(min(p["score"], h["score"]) >= -3.60 and 0.24 <= h["st"] - p["en"] <= 1.50
                   for p, h in zip(spans[prev], spans[host])):
                windows.append((spk, prev, host))

    def recover_predecessor(spk, ci, block, host, candidates):
        """短句的候选越过同角色前句时，尝试把两句作为一组恢复。只返回提案。"""
        prior = [i for i in spk_to_clauses[spk] if i < ci and i in spans]
        if len(prior) < 2 or prior[-1] != block or not set(prior[-2:]) <= shared:
            return None
        anchor = prior[-2]
        words, ids = alignment_tokens[block], tids[block]
        if len(words) < 3 or sum(map(len, words)) != len(ids) or not all(words):
            return None
        paths = []
        for n, (v, seg) in enumerate(candidates):
            old, ref = spans[block][n], spans[anchor][n]
            original = tracks[n][spk][block]
            # 前句首词很弱，且自身也被同一个长句覆盖。不能挪走正常的叠声。
            if (ref["score"] < -2.5 or old["st"] - ref["en"] < 8.
                    or original[0].get("score", 0.) > -4.5 or original[0].get("_shared_overlap")
                    or old["st"] < v["start_sec"] or old["en"] > spans[ci][n]["st"]
                    or old["en"] - spans[host][n]["st"] < .5 * old["dur"]
                    or ref["en"] < seg["src_st"]):
                return None
            path = _stereo_phone_path(channels[n], ids, ref["en"], v["start_sec"] - .20)
            if path is None:
                return None
            times, _ = path
            if _reuses_other_phones("".join(words), times, spk, tracks[n], ono_flags):
                return None
            if any(not spans[i][n]["skipped"] and spans[i][n]["en"] > times[0] for i in prior[:-1]):
                return None
            paths.append(path)

        # 时钟按角色、按方向独立估计，逐个音素双向核验，不能只核对句首。
        for n, (_, seg) in enumerate(candidates):
            if any(abs(t + eval_dt_curve(seg, t) - u) > .12
                   for t, u in zip(paths[n][0], paths[1 - n][0])):
                return None
        proposed = []
        for times, scores in paths:
            tokens = []
            pos = 0
            for word in words:
                stop = pos + len(word)
                st, en = float(times[pos]), float(times[stop - 1] + FRAME_SEC)
                tokens.append(dict(token=word, line_index=block, original_start=st, original_end=en,
                                   start=_format_time(st), end=_format_time(en),
                                   score=float(scores[pos:stop].mean()), stage="shared_stereo"))
                pos = stop
            proposed.append(tokens)
        return proposed

    fixed = 0
    for spk, clauses in spk_to_clauses.items():
        for ci in clauses:
            if ci not in shared or len(alignment_tokens[ci]) != 2 or len(tids[ci]) < 3:
                continue
            pair = spans[ci]
            # 部分重叠可能是真叠声。要求两边完整落在另一角色的同一长句内且靠近句首。
            hits = [(p, h) for other, p, h in windows if other != spk and all(
                0 <= x["st"] - y["st"] <= 1.0 and x["en"] <= y["en"]
                for x, y in zip(pair, spans[h]))]
            if len(hits) != 1:
                continue
            prev, host = hits[0]
            candidates = []
            for n, side in enumerate("AB"):
                lo, hi = spans[prev][n]["en"], spans[host][n]["st"]
                cov = _eval_dt_curve_for_segs(per_spk_dt.get((spk, side), ()), pair[n]["st"], pad=0.)
                if cov is None or lo < cov[1]["src_st"] or pair[n]["en"] > cov[1]["src_en"]:
                    break
                if abs(pair[n]["st"] + cov[0] - pair[1 - n]["st"]) > 0.24:
                    break
                v = slice_ctc_verify_clause(
                    alignment_tokens[ci], contexts[n], channels[n], advantages[n],
                    lo, hi, 0., tid_seq=tids[ci], build_tokens=True,
                )
                if (not v["matched"] or v["sc_bal"] < -3.0 or v["adv"] < 3.2
                        or v["start_sec"] < lo - FRAME_SEC or v["end_sec"] > hi + FRAME_SEC
                        or len(v["tokens"]) != len(alignment_tokens[ci])):
                    break
                candidates.append((v, cov[1]))
            if len(candidates) != 2:
                continue
            # 长句本身也会产生高分假匹配，额外要求两侧空档中的独立起音满足同一角色时钟。
            if any(abs(v["start_sec"] + eval_dt_curve(seg, v["start_sec"])
                       - candidates[1 - n][0]["start_sec"]) > 0.12
                   for n, (v, seg) in enumerate(candidates)):
                continue

            blocks = [i for i, info in spans.items() if i != ci and any(
                not x["skipped"] and min(x["en"], v["end_sec"]) - max(x["st"], v["start_sec"]) > 0.08
                for x, (v, _) in zip(info, candidates))]
            blocks.extend(i for i in clauses if i < ci and i in spans and i not in blocks and any(
                not x["skipped"] and v["start_sec"] <= x["st"] < old["st"]
                for x, old, (v, _) in zip(spans[i], pair, candidates)))
            proposal = None
            if len(blocks) == 1:
                proposal = recover_predecessor(spk, ci, blocks[0], host, candidates)
            if blocks and proposal is None:
                for tr, (v, _) in zip(tracks, candidates):
                    tr[spk][ci][0]["_shared_overlap"] = dict(
                        other_clause=host, blocking_clause=blocks[0],
                        candidate_start=round(v["start_sec"], 3), candidate_end=round(v["end_sec"], 3),
                        candidate_score=round(v["sc_bal"], 2),
                    )
                continue
            if proposal is not None:
                for tr, tokens in zip(tracks, proposal):
                    tr[spk][blocks[0]] = tokens
                spans[blocks[0]] = tuple(_clause_summary(tokens) for tokens in proposal)
                fixed += 1
            for tr, (v, _) in zip(tracks, candidates):
                tr[spk][ci] = [dict(t, line_index=ci) for t in v["tokens"]]
            spans[ci] = tuple(_clause_summary(tr[spk][ci]) for tr in tracks)
            fixed += 1
    return fixed


def _repair_jump_prefix(
    ids: Sequence[int], begin: int, owner: Dict[int, Optional[str]],
    tracks: Sequence[Dict[int, List[Dict[str, Any]]]], groups: Sequence[int],
    tids: Dict[int, List[int]], excluded: set[int], n: int, dt: float,
    verify: Callable[[int, int, float, float], Dict[str, Any]],
) -> None:
    """紧邻倒跳之前，若整行挤在极弱的短空档，核验被它挤掉的前一行末句。"""
    if begin < 4:
        return
    k = begin - 1
    while k and groups[ids[k-1]] == groups[ids[begin-1]]:
        k -= 1
    if k < 2 or not 2 <= begin - k <= 5:
        return
    anchor, tail = ids[k-2:k]
    weak = ids[k:begin]
    shared = owner[tail] == "SHARED"
    route = "SHARED" if shared else "AB"[n]
    if (groups[anchor] != groups[tail] or len(tids[tail]) < 6 or not any(len(tids[i]) >= 6 for i in weak)
            or any(i in excluded or owner[i] != route for i in ids[k-2:begin])):
        return
    src, dst = tracks[n], tracks[1-n]
    a, b, h, nxt = map(_clause_summary, (src[anchor], dst[anchor], src[tail], src[ids[begin]]))
    peer_tail = _clause_summary(dst[tail])
    if shared:
        if (peer_tail["skipped"] or peer_tail["score"] < -2.5
                or abs(peer_tail["st"] - h["st"] - dt) > .10
                or abs(peer_tail["en"] - h["en"] - dt) > .10):
            return
    elif not peer_tail["skipped"]:
        return
    if (any(r["skipped"] for r in (a, b, h, nxt))
            or min(a["score"], b["score"], h["score"]) < (-3. if shared else -2.5)
            or abs(b["st"] - a["st"] - dt) > .10 or b["en"] > h["st"] + dt
            or not 0. <= h["st"] - a["en"] <= 2. or not .4 <= nxt["st"] - h["en"] <= 3.):
        return
    for i in weak:
        r, peer = _clause_summary(src[i]), _clause_summary(dst[i])
        if (r["skipped"] or r["score"] > -7. or r["st"] < h["en"] or r["en"] > nxt["st"]
                or (not peer["skipped"] and peer["score"] > (-5.2 if shared else -7.))):
            return
    v = verify(1-n, tail, h["st"] + dt, h["en"] + dt)
    if (not v["matched"] or v["sc_bal"] < -2.5 or v["adv"] < 6.
            or abs(v["start_sec"] - h["st"] - dt) > .12 or abs(v["end_sec"] - h["en"] - dt) > .12):
        return
    for i in weak:
        if len(tids[i]) >= 4:
            for j, shift in ((n, 0.), (1-n, dt)):
                v = verify(j, i, h["en"] + shift, nxt["st"] + shift)
                if not v["matched"] or v["sc_bal"] >= -4.:
                    return
    if not shared:
        dst[tail] = _project_clause_tokens(src[tail], tail, dt, nxt["st"] + dt)
        for token in dst[tail]:
            token["_mp_home"] = False
    for i in weak:
        for tr in tracks:
            tr[i] = _make_skipped_clause_tokens([t["token"] for t in tr[i]], i)


def _repair_shared_jump(
    clauses: Sequence[int], sides: Sequence[Optional[str]],
    tracks: Sequence[Dict[int, List[Dict[str, Any]]]], clocks: Sequence[Sequence[Dict[str, Any]]],
    groups: Sequence[int], ono: Sequence[int], tids: Dict[int, List[int]], excluded: set[int],
    joint: Callable, verify: Callable[[int, int, float, float], Dict[str, Any]],
) -> int:
    """主场切入共享段倒跳，或共享段内整行单侧失配时，在双向时差一致的两锚点内逐行重验。"""
    if not all(clocks) or len(clauses) != len(sides) or any(i >= len(groups) for i in clauses):
        return 0
    owner = dict(zip(clauses, sides))
    ids = [ci for ci in clauses if not ono[ci]]
    repaired = 0

    def span(n, ci):
        return _clause_summary(tracks[n].get(ci, []))

    def supported(n, i, st, en, threshold):
        v = verify(n, i, st, en)
        return (v["matched"] and v["sc_bal"] >= threshold and v["adv"] >= 5.
                and abs(v["start_sec"] - st) <= .5 and abs(v["end_sec"] - en) <= .5)

    for k in range(1, len(ids) - 2):
        pivot, first = ids[k:k+2]
        if (owner[pivot] != "SHARED" or owner[first] != "SHARED"
                or owner[ids[k-1]] not in ("A", "B", "SHARED") or first >= len(groups)
                or groups[ids[k-1]] != groups[pivot] or groups[pivot] == groups[first]):
            continue
        continuous = owner[ids[k-1]] == "SHARED"
        if continuous:
            n = int(span(1, pivot)["score"] > span(0, pivot)["score"])
        else:
            n = 0 if owner[ids[k-1]] == "A" else 1
        prev, other, cur = span(n, pivot), span(1-n, pivot), span(n, first)
        if (any(x["skipped"] for x in (prev, other, cur)) or prev["score"] < -2.
                or cur["score"] > -3. or len(tids[pivot]) < 5):
            continue
        if not continuous and (prev["st"] - cur["st"] < 2. or prev["st"] - other["st"] < 2.):
            continue
        begin = k - 1
        while begin and groups[ids[begin-1]] == groups[pivot]:
            begin -= 1
        lead = ids[begin:k+1]
        if continuous and any(owner[i] != "SHARED" or span(1-n, i)["skipped"]
                              or span(1-n, i)["score"] > -4. for i in lead):
            continue
        if any(owner[i] not in ("AB"[n], "SHARED") or span(n, i)["skipped"]
               or span(n, i)["score"] < -2.5 or len(tids[i]) < 4 for i in lead):
            continue
        if any(span(n, i)["en"] > span(n, j)["st"] + .05 for i, j in zip(lead, lead[1:])):
            continue
        # 找下一对真正清楚的同步锚点。中间有可靠实词、缺失句或换场就放弃。
        stop = k + 1
        while stop < len(ids) and stop <= k + 12:
            ci = ids[stop]
            pair = [span(j, ci) for j in range(2)]
            if (owner[ci] != "SHARED" or any(r["skipped"] for r in pair)
                    or max(r["score"] for r in pair) > -3.):
                break
            stop += 1
        if stop >= len(ids) or stop > k + 12 or stop < k + 3:
            continue
        anchor = ids[stop]
        right, peer = span(n, anchor), span(1-n, anchor)
        if (owner[anchor] != "SHARED" or right["skipped"] or peer["skipped"]
                or min(right["score"], peer["score"]) < -2.5 or len(tids[anchor]) < 5
                or not 1. <= right["st"] - prev["en"] <= 20.
                or excluded.intersection(ids[begin:stop+1])):
            continue
        dt = peer["st"] - right["st"]
        start = span(n, lead[0])["st"]
        if continuous:
            # 同一角色两轨仍按台本顺序前进，但弱句已挤到上一行的实际发音内。
            if (not all(span(1-n, i)["score"] <= -4. for i in ids[k+1:stop])
                    or span(1-n, first)["st"] >= prev["en"] + dt or cur["st"] < prev["en"]):
                continue
        elif abs(other["st"] - prev["st"] - dt) < 2.5:
            continue
        points = (start, prev["en"], right["st"])
        if any(not (cov := _eval_dt_curve_for_segs(clocks[j], t + offset, pad=0.))
               or abs(cov[0] - shift) > .12
               for j, offset, shift in ((n, 0., dt), (1-n, dt, -dt)) for t in points):
            continue
        # 用角色曲线定位，避免把锚点本身的几帧偏差带给整行。
        dt = _eval_dt_curve_for_segs(clocks[n], prev["en"], pad=0.)[0]
        end = next((j for j in range(k+2, stop) if groups[ids[j]] != groups[first]), stop)
        line, rest = ids[k+1:end], ids[end:stop]
        if len(line) < 2 or sum(len(tids[i]) for i in line) < 10:
            continue
        lo, hi = prev["en"], right["st"]
        if start + dt < 0. or not all(supported(1-n, i, span(n, i)["st"] + dt, span(n, i)["en"] + dt,
                             -4.2 if i == pivot else -3.2) for i in lead):
            continue
        result = joint(n, line, lo, hi, dt)
        if not result or any(i not in result for i in line):
            continue
        # 联合解码只给候选位置。整行须有一侧逐句可辨，另一侧至少两个独立命中。
        spans = [_clause_summary(result[i][0]) for i in line]
        if (any(r["skipped"] or r["dur"] < .15 for r in spans)
                or spans[0]["st"] < lo or spans[-1]["en"] > hi
                or any(a["en"] > b["st"] for a, b in zip(spans, spans[1:]))
                or not all(supported(n, i, r["st"], r["en"], -3.3) for i, r in zip(line, spans))
                or sum(supported(1-n, i, r["st"]+dt, r["en"]+dt, -3.3)
                       for i, r in zip(line, spans)) < 2):
            continue
        # 残段被挤进上一行且两轨都弱时，再逐句复核剩余空档，保护实际念出的词。
        gap = hi - spans[-1]["en"]
        if rest and (gap > .06 * sum(len(tids[i]) for i in rest)
                     or any(span(n, i)["st"] >= spans[-1]["en"] or
                            max(span(j, i)["score"] for j in range(2)) > -4. for i in rest)):
            continue
        if rest:
            checks = (verify(j, i, spans[-1]["en"] + shift, hi + shift)
                      for i in rest for j, shift in ((n, 0.), (1-n, dt)))
            if any(not v["matched"] or v["sc_bal"] >= -3.5 for v in checks):
                continue
        _repair_jump_prefix(ids, begin, owner, tracks, groups, tids, excluded, n, dt, verify)
        for i in lead:
            tracks[1-n][i] = _project_clause_tokens(tracks[n][i], i, dt, peer["st"])
            for token in tracks[1-n][i]:
                token["_mp_home"] = owner[i] == "SHARED"
        for i in line:
            tracks[n][i], tracks[1-n][i] = result[i]
            for tr in tracks:
                for token in tr[i]:
                    token["_mp_home"] = True
        for i in rest:
            for tr in tracks:
                tr[i] = _make_skipped_clause_tokens([t["token"] for t in tr[i]], i)
        repaired += 1
    return repaired


def _repair_shared_boundaries(
    clauses: Sequence[int],
    sides: Sequence[Optional[str]],
    tracks: Sequence[Dict[int, List[Dict[str, Any]]]],
    curves: Sequence[Sequence[Dict[str, Any]]],
    waves: Sequence[Optional[np.ndarray]],
    emissions: Sequence[np.ndarray],
    words: Sequence[Sequence[str]],
    tids: Dict[int, List[int]],
    ono_flags: Sequence[int],
    line_group: Sequence[int] = (),
) -> Tuple[int, int]:
    """仅在双轨原声可互证时修复重复短语倒序、孤立拖音和句尾漂移。"""
    if any(w is None or w.ndim != 2 or not w.size for w in waves) or not all(curves):
        return 0, 0
    lines = [(i, side) for i, side in zip(clauses, sides) if not ono_flags[i]]
    spans = {i: [_clause_summary(tr.get(i, [])) for tr in tracks] for i, _ in lines}
    fixed = [0, 0]

    def set_times(n, ci, bounds):
        for token, (st, en) in zip(tracks[n][ci], bounds):
            token.update(original_start=st, original_end=en, start=_format_time(st),
                         end=_format_time(en), stage="shared_waveform")
        spans[ci][n] = _clause_summary(tracks[n][ci])
        fixed[n] += 1

    # 同行首尾重复时，首句修正可能占用末句的旧位置，中间句仍在首句之前。
    # 只有对侧三段按序独立发音、本侧逐段波形也吻合时，才能整体恢复后两段。
    for k in range(len(lines) - 2):
        group = lines[k:k + 3]
        first, middle, last = ids = [i for i, _ in group]
        if (last >= len(line_group) or last != first + 2
                or not line_group[first] == line_group[middle] == line_group[last]
                or any(side != "SHARED" for _, side in group)
                or words[first] != words[last] or len(tids[first]) < 3
                or any(x["skipped"] for i in ids for x in spans[i])):
            continue
        for dst in (0, 1):
            src = 1 - dst
            a, b, c = (spans[i][dst] for i in ids)
            if (b["en"] >= a["st"] or abs(a["st"] - c["st"]) > FRAME_SEC
                    or abs(a["en"] - c["en"]) > FRAME_SEC or a["score"] < -2.5
                    or max(b["score"], c["score"]) >= -3.4):
                continue
            if any(len(tr[i]) != len(words[i]) or tr[i][0].get("_shared_overlap")
                   for tr in tracks for i in ids):
                continue
            p, q, r = (spans[i][src] for i in ids)
            if (min(p["score"], q["score"], r["score"]) < -4.
                    or min(p["dur"], q["dur"], r["dur"]) < .30
                    or not 0. <= q["st"] - p["en"] <= 2.2 or not 0. <= r["st"] - q["en"] <= 2.2):
                continue
            dt = a["st"] - p["st"]
            if (abs(p["en"] + dt - a["en"]) > .06 or q["st"] + dt < a["en"]
                    or any(not spans[i][dst]["skipped"] and spans[i][dst]["st"] < r["en"] + dt
                           for i, _ in lines[k + 3:k + 4])):
                continue
            if not all(any(seg["src_st"] <= p["st"] + off and r["en"] + off <= seg["src_en"]
                           and all(abs(eval_dt_curve(seg, x["st"] + off) - shift) <= .06 for x in (p, q, r))
                           for seg in curves[n]) for n, off, shift in ((src, 0., dt), (dst, dt, -dt))):
                continue
            # 短句补足相关窗。两端各加 60 ms，仍须在同一采样偏移通过首、中、尾检查。
            def matches(x):
                pad = .06 if x["dur"] < .375 else 0.
                return _waveform_matches(waves[src], waves[dst], x["st"] - pad, x["en"] + pad, dt)

            if all(matches(x) for x in (p, q, r)):
                for i in (middle, last):
                    set_times(dst, i, [(t["original_start"] + dt, t["original_end"] + dt)
                                       for t in tracks[src][i]])
                break

    for k, (ci, side) in enumerate(lines):
        if side != "SHARED" or any(x["skipped"] for x in spans[ci]):
            continue
        tokens = words[ci]
        if any(len(tr[ci]) != len(tokens) or tr[ci][0].get("_shared_overlap") for tr in tracks):
            continue
        if (len(tokens) == 1 and len(tokens[0]) >= 2 and tokens[0][-1] in "aeiou"
                and tokens[0][-1] == tokens[0][-2] and tids[ci] and 0 < k < len(lines) - 1):
            # 拖音不参与估算时差。仅使用紧邻的同角色可靠长句给出的候选，
            # 即使切点附近两条时钟都存在，也必须由拖音本身的波形定夺。
            neighbors = (lines[k - 1], lines[k + 1])
            left, right = (spans[i] for i, _ in neighbors)
            if any(x["skipped"] for x in left + right) or any(x["dur"] > .50 for x in spans[ci]):
                continue
            offsets = set()
            for i, tag in neighbors:
                a, b = spans[i]
                if tag == "SHARED" and len(tids[i]) >= 5 and min(a["score"], b["score"]) >= -2.5:
                    offsets.add(round((b["st"] - a["st"]) / FRAME_SEC) * FRAME_SEC)
            if not offsets:
                continue
            proposals = []
            for n, old in enumerate(spans[ci]):
                span = _held_vowel_span(waves[n], emissions[n], tids[ci][-1], old["st"], old["en"])
                if span is None:
                    continue
                for shift in offsets:
                    dt = shift if n == 0 else -shift
                    st, en = span
                    pair = [(st, en), (st + dt, en + dt)]
                    if n:
                        pair.reverse()
                    if not all(left[j]["en"] <= x and y <= right[j]["st"] and
                               any(seg["src_st"] - 5 <= x and y <= seg["src_en"] + 5
                                   and abs(x + eval_dt_curve(seg, x) - pair[1-j][0]) < .06
                                   for seg in curves[j]) for j, (x, y) in enumerate(pair)):
                        continue
                    if _waveform_matches(waves[n], waves[1-n], st, en, dt):
                        proposals.append(pair)
            if proposals and all(np.allclose(p, proposals[0], atol=.06, rtol=0) for p in proposals):
                for n, span in enumerate(proposals[0]):
                    set_times(n, ci, [span])
            continue

        if len(tokens) < 5:
            continue
        # 句首相符但句尾错开时，不让整句中心的同步判定掩盖尾部漂移。
        src = int(spans[ci][1]["dur"] < spans[ci][0]["dur"])
        dst = 1 - src
        a, b = spans[ci][src], spans[ci][dst]
        if (a["score"] < -2.2 or b["score"] > -2.25 or b["dur"] - a["dur"] < .45
                or not .5 <= a["dur"] <= 5.):
            continue
        # 两个方向都要有完整覆盖，存在重叠时钟时以两边实测句首消歧。
        shifts = {round(eval_dt_curve(seg, a["st"]) / FRAME_SEC) * FRAME_SEC
                  for seg in curves[src] if seg["src_st"] <= a["st"] and a["en"] <= seg["src_en"]
                  and abs(eval_dt_curve(seg, a["en"]) - eval_dt_curve(seg, a["st"])) < .04
                  and abs(a["st"] + eval_dt_curve(seg, a["st"]) - b["st"]) <= .06}
        if len(shifts) != 1:
            continue
        dt = shifts.pop()
        if not any(seg["src_st"] <= a["st"] + dt and a["en"] + dt <= seg["src_en"]
                   and abs(eval_dt_curve(seg, a["st"] + dt) + dt) < .06
                   and abs(eval_dt_curve(seg, a["en"] + dt) + dt) < .06 for seg in curves[dst]):
            continue
        if not _waveform_matches(waves[src], waves[dst], a["st"], a["en"], dt):
            continue
        # 保留本侧已对准的前缀，首个偏离的词元起才使用对侧对应位置。
        bounds = []
        drifted = False
        for x, y in zip(tracks[src][ci], tracks[dst][ci]):
            st, en = x["original_start"] + dt, x["original_end"] + dt
            drifted |= max(abs(st - y["original_start"]), abs(en - y["original_end"])) > .10
            bounds.append((st, en) if drifted else (y["original_start"], y["original_end"]))
        if all(x[1] <= y[0] + 1e-6 for x, y in zip(bounds, bounds[1:])):
            set_times(dst, ci, bounds)
    return fixed[0], fixed[1]


def _recover_shared_ono(
    groups: Dict[str, List[int]],
    sides: Dict[str, List[Optional[str]]],
    tracks: Sequence[Dict[str, Dict[int, List[Dict[str, Any]]]]],
    curves: Dict[Tuple[str, str], List[Dict[str, Any]]],
    waves: Sequence[Optional[np.ndarray]],
    emissions: Sequence[np.ndarray],
    words: Sequence[Sequence[str]],
    tids: Dict[int, List[int]],
    ono: Sequence[int],
) -> int:
    """复核带鼻音收尾的拖音。只接受一轨叠声、另一轨能单独听到的同一发音。"""
    if any(w is None or w.ndim != 2 or not w.size for w in waves):
        return 0

    def overlaps(n, spk, st, en):
        for other, lines in tracks[n].items():
            if other == spk:
                continue
            for i, line in lines.items():
                if ono[i]:
                    continue
                info = _clause_summary(line)
                if not info["skipped"] and min(en, info["en"]) - max(st, info["st"]) > .08:
                    yield other, i, info["st"]

    fixed = 0
    for spk, indices in groups.items():
        tags = sides.get(spk, ())
        if any(spk not in tr for tr in tracks):
            continue
        for k in range(1, min(len(indices), len(tags)) - 1):
            prev, ci, nxt = indices[k-1:k+2]
            if not ono[ci] or ono[prev] or ono[nxt] or any(s != "SHARED" for s in tags[k-1:k+2]):
                continue
            if len(words[ci]) != 2 or words[ci][1] != "n":
                continue
            vowel = words[ci][0]
            ids = tids[ci]
            if (len(vowel) < 2 or vowel[0] not in "aeiou" or len(set(vowel)) != 1
                    or len(ids) != len(vowel) + 1):
                continue
            lines = [tr[spk].get(ci, []) for tr in tracks]
            if any(len(line) != 2 for line in lines):
                continue
            old = [_clause_summary(line) for line in lines]
            valid = [n for n in range(2) if not old[n]["skipped"]]
            if not valid:
                continue
            src = max(valid, key=lambda n: old[n]["score"])
            ref = old[src]
            if ref["score"] < -4. or ref["dur"] < .18:
                continue
            span = _held_vowel_span(waves[src], emissions[src], ids[0], ref["st"], ref["en"])
            if span is None:
                continue
            start, vowel_end = span
            nasal = lines[src][1]["original_start"]
            if not (start + .32 <= nasal <= vowel_end + .12 and nasal < ref["en"]
                    and .44 <= ref["en"] - start <= 1.8):
                continue

            # 只用实词和已求出的角色时差，不让拟声反过来决定场景归属。
            cov = _eval_dt_curve_for_segs(curves.get((spk, "AB"[src]), ()), start, pad=0.)
            if not cov or ref["en"] > cov[1]["src_en"]:
                continue
            dt = round(cov[0] / FRAME_SEC) * FRAME_SEC
            if not _waveform_matches(waves[src], waves[1-src], start, ref["en"], dt):
                continue
            proposals = []
            occupied = []
            for n, tr in enumerate(tracks):
                offset = 0. if n == src else dt
                st, mid, en = start + offset, nasal + offset, ref["en"] + offset
                rev = _eval_dt_curve_for_segs(curves.get((spk, "AB"[n]), ()), st, pad=0.)
                expected = dt if n == src else -dt
                if (not rev or en > rev[1]["src_en"] or abs(rev[0] - expected) > .04
                        or abs(eval_dt_curve(rev[1], en) - expected) > .04
                        or (not old[n]["skipped"] and abs(old[n]["en"] - en) > .16)):
                    break
                before, after = (_clause_summary(tr[spk].get(i, [])) for i in (prev, nxt))
                if (before["skipped"] or after["skipped"] or st < before["en"] or en > after["st"]
                        or min(st - before["en"], after["st"] - en) > .8
                        or max(before["score"], after["score"]) < -2.5):
                    break
                # 两侧均须先有持续元音、再有鼻音。只对齐到一个孤立元音峰不足以保留。
                a, b, c = (round(t / FRAME_SEC) for t in (st, mid, en))
                body = emissions[n][a:b, ids[0]]
                tail = emissions[n][b-3:c+3, ids[-1]]
                if (len(body) < 16 or not len(tail) or np.mean(body > -5.) < .65
                        or not np.any(tail > -5.)):
                    break
                occupied.append(list(overlaps(n, spk, st, en)))
                proposals.append([
                    dict(token=w, line_index=ci, original_start=x, original_end=y,
                         start=_format_time(x), end=_format_time(y), score=float(score),
                         stage="shared_ono_waveform")
                    for w, x, y, score in zip(words[ci], (st, mid), (mid, en), (body.mean(), tail.max()))
                ])
            if len(proposals) != 2 or sum(map(len, occupied)) != 1:
                continue
            # 另一人也必须能在对侧找到，且其实际时差与拟声不同，避免重复使用同一发音。
            n = 0 if occupied[0] else 1
            other, index, other_start = occupied[n][0]
            peer = _clause_summary(tracks[1-n].get(other, {}).get(index, []))
            expected = dt if n == src else -dt
            if peer["skipped"] or abs(peer["st"] - other_start - expected) < .25:
                continue
            for tr, proposal in zip(tracks, proposals):
                tr[spk][ci] = proposal
            fixed += 1
    return fixed


def _weak_cut_prefix(
    clauses: Sequence[int], k: int, synced: set[int],
    src: Dict[int, List[Dict[str, Any]]], dst: Dict[int, List[Dict[str, Any]]],
    clocks: Sequence[Dict[str, Any]], groups: Sequence[int], ono: Sequence[int],
    absent: Callable[[int, float], bool],
) -> List[int]:
    """已确认剪辑之前，找被同步容差误收的连续弱句。两端实测时差须支持同一处删剪。"""
    if k < 3 or clauses[k] >= len(groups) or groups[clauses[k-1]] != groups[clauses[k]]:
        return []

    def pair(j):
        return [_clause_summary(track.get(clauses[j], [])) for track in (src, dst)]

    left = k - 1
    while left in synced and k - left <= 5:
        a, b = pair(left)
        if a["skipped"] or b["skipped"] or a["score"] < -2.5 or b["score"] > -5.2:
            break
        left -= 1
    right = next((j for j in range(k+1, len(clauses)) if not ono[clauses[j]]), None)
    if left not in synced or right not in synced or k - left < 3:
        return []
    shifts = []
    for j in (left, right):
        a, b = pair(j)
        if (a["skipped"] or b["skipped"] or min(a["score"], b["score"]) < -3.6
                or max(a["score"], b["score"]) < -2.5 or min(a["dur"], b["dur"]) < .35):
            return []
        dt = b["st"] - a["st"]
        if abs(b["en"] - a["en"] - dt) > 11 * FRAME_SEC + 1e-8 or not any(
            s["src_st"] <= a["st"] and a["en"] <= s["src_en"]
            and abs(eval_dt_curve(s, a["st"]) - dt) <= .12 for s in clocks
        ):
            return []
        shifts.append(dt)
    weak = clauses[left+1:k]
    if shifts[0] - shifts[1] < 2.5 or not all(absent(i, dt) for i in weak for dt in shifts):
        return []
    return list(weak)


def _verified_clock_inversion(ids, source, target, dt, candidate):
    """仅在目标轨倒序，且前后同角色发音独立支持同一时差时，允许核验短句。"""
    a, b, c = [_clause_summary(source.get(i, [])) for i in ids]
    x, y, z = [_clause_summary(target.get(i, [])) for i in ids]
    p = _clause_summary(candidate)
    if any(v["skipped"] or v["dur"] <= 0 for v in (a, b, c, x, y, z, p)):
        return False
    return (
        y["en"] < x["st"] and a["en"] <= b["st"] and b["en"] <= c["st"]
        and x["en"] <= p["st"] < p["en"] <= z["st"]
        and b["st"]-a["en"] <= 6. and c["st"]-b["en"] <= 1.5
        and min(a["score"], b["score"], c["score"], x["score"], z["score"]) >= -3.4
        and max(abs(x["st"]-a["st"]-dt), abs(z["st"]-c["st"]-dt)) <= .15
        and abs(p["st"]-b["st"]-dt) <= .2 and abs(p["en"]-b["en"]-dt) <= .35
    )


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
    enable_ono_gate: bool = True,
    ownership: Optional[Dict[str, Dict[int, Dict[str, Any]]]] = None,
) -> Dict[str, int]:
    """非循环双视角 SHARED 物理同步一致性修复（原地更新 refined_A / refined_B）：
    - 先处理两视角 SHARED 块违背已验证物理时钟 |t_A - t_B - dt_AB| > 2.5s
      或在无同步空档单侧坍塌的情况；
    - 以真实台词文本双视角 CTC 交叉打分 + 零串音 H_1hot 连续段联合判决（杜绝 H_hyb 自相关循环偏差）；
    - 严守不伤好句守卫（清晰未抢音句 sc >= -2.50 绝不被更弱对侧覆盖）；
    - 支持单侧剪辑幽灵精准剔除、单侧漂移投影修复及模糊闷音段双视角联合重对齐；
    - 核验两侧同步但被另一角色长句完全覆盖的短句，存在顺序冲突时仅标记审听；
    - 通过原声互证短拖音和长句尾界。启用拟声过滤时，给独立可辨的拟声留下核验标记。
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
            cA = contention_fraction(it["stA"], it["enA"], it["scA"], oth_A)
            cB = contention_fraction(it["stB"], it["enB"], it["scB"], oth_B)
            it["cA"], it["cB"] = cA, cB
            it["z1_A2B"] = z1_A2B.get(idx_i, -1.0)
            it["z1_B2A"] = z1_B2A.get(idx_i, -1.0)

            # 两个方向都用投影定位搜索窗。两轨停顿可不同，高分匹配应采用目标轨的 token 边界。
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
                        if float(vr["sc_bal"]) >= -3.40:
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
                        if float(vr["sc_bal"]) >= -3.40:
                            proj_B_span = (float(vr["start_sec"]), float(vr["end_sec"]))
                            proj_B_toks = [dict(r, line_index=ci) for r in vr["tokens"]]

            it["sc_A_at_B"], it["sc_B_at_A"] = sc_A_at_B, sc_B_at_A
            it["proj_A"], it["proj_B"] = proj_A_span, proj_B_span
            it["proj_A_toks"], it["proj_B_toks"] = proj_A_toks, proj_B_toks
            # 只复核本轮已验证的矛盾候选，不用纠偏结果回填原型或再次拟合时差。
            peer = conflicting_clock(per_spk_dt, spk, (it["stA"]+it["enA"])/2,
                                     (it["stB"]+it["enB"])/2)
            if peer and len(tids) >= 3 and len(clause_speakers[ci]) == 1:
                it["clock_conflict"] = peer
                if ownership is not None:
                    ownership[spk][ci].update(clock_conflict=peer, anchor=False, role="uncertain")
                # 仅在另一角色明确遮蔽、且独立 CTC 确认投影更好时加强原有竞争惩罚。
                if cA >= .45 and cB < .15 and proj_A_toks and sc_A_at_B > it["scA"]+.5:
                    cA = 1.
                if cB >= .45 and cA < .15 and proj_B_toks and sc_B_at_A > it["scB"]+.5:
                    cB = 1.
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

        def drop_cut_prefix(k: int, dst: str) -> None:
            """同一行后句被单侧剪走时，复核容差内误吸到另一角色的句首。"""
            if k - 1 not in synced_A:
                return
            if dst == "A":
                target, source, other, clocks = refined_A[spk], refined_B[spk], oth_A, segs_B2A
                ctx, peer, channels, adv = ctx_A, ctx_B, ch_A, adv_A
            else:
                target, source, other, clocks = refined_B[spk], refined_A[spk], oth_B, segs_A2B
                ctx, peer, channels, adv = ctx_B, ctx_A, ch_B, adv_B
            src_wav, dst_wav = peer.get("_stereo_wav"), ctx.get("_stereo_wav")

            def absent(i, dt):
                if src_wav is None or dst_wav is None:
                    return False
                h = _clause_summary(source[i])
                st, en = h["st"] + dt, h["en"] + dt
                if (st < FRAME_SEC or en + FRAME_SEC > dst_wav.shape[1] / 16000
                        or _waveform_matches(src_wav, dst_wav, h["st"], h["en"], dt)):
                    return False
                v = slice_ctc_verify_clause(
                    alignment_tokens[i], ctx, channels, adv, st, en, .50, tid_seq=clause_tid_seqs[i])
                return not v["matched"] or v["sc_bal"] <= -5.4

            prefix = _weak_cut_prefix(cl, k, set(synced_A), source, target, clocks,
                                      line_group, ono_clause_flags, absent)
            if prefix:
                for i in prefix:
                    target[i] = _make_skipped_clause_tokens(alignment_tokens[i], i)
                stats["dropped_" + dst] += len(prefix)
                return
            ci, tail = cl[k - 1], cl[k]
            if (tail >= len(line_group) or line_group[ci] != line_group[tail]
                    or (k >= 2 and line_group[cl[k - 2]] == line_group[ci])):
                return
            weak = _clause_summary(target.get(ci, []))
            head, rest = (_clause_summary(source.get(i, [])) for i in (ci, tail))
            if (weak["skipped"] or weak["score"] > -5.2 or weak["dur"] <= 0.
                    or head["skipped"] or rest["skipped"] or min(head["score"], rest["score"]) < -2.5
                    or head["dur"] < .375 or not 0. <= rest["st"] - head["en"] <= 2.2
                    or not any(st <= weak["st"] and weak["en"] <= en and sc >= -2.5
                               for st, en, sc in other)):
                return
            # 时钟交界处可能有多个合法投影。只在整行有唯一时钟时处理。
            segs = [s for s in clocks if s["src_st"] <= rest["en"] and s["src_en"] >= head["st"]]
            if len(segs) != 1 or segs[0]["src_st"] > head["st"] or segs[0]["src_en"] < rest["en"]:
                return
            dt = eval_dt_curve(segs[0], .5 * (head["st"] + head["en"]))
            st, en = head["st"] + dt, head["en"] + dt
            if (src_wav is None or dst_wav is None or st < FRAME_SEC
                    or en + FRAME_SEC > dst_wav.shape[1] / 16000 or head["en"] > src_wav.shape[1] / 16000
                    or abs(st - weak["st"]) < 1. or _waveform_matches(src_wav, dst_wav, head["st"], head["en"], dt)):
                return
            check = slice_ctc_verify_clause(
                alignment_tokens[ci], ctx, channels, adv, st, en, .50, tid_seq=clause_tid_seqs[ci],
            )
            if check["matched"] and check["sc_bal"] > -5.4:
                return
            target[ci] = _make_skipped_clause_tokens(alignment_tokens[ci], ci)
            stats["dropped_" + dst] += 1

        for run in runs:
            k_first, k_last = int(run[0]["k"]), int(run[-1]["k"])
            prev_sks = [sk for sk in sync_ks if sk < k_first]
            next_sks = [sk for sk in sync_ks if sk > k_last]
            a_lo = synced_A[prev_sks[-1]][1] - 0.3 if prev_sks else -1.0
            a_hi = synced_A[next_sks[0]][0] + 0.3 if next_sks else dur_A + 1.0
            proj_min_A = a_lo - .5
            proj_min_B = synced_B[prev_sks[-1]][1] - .8 if prev_sks else -1.5
            b_hi = synced_B[next_sks[0]][0] + 0.3 if next_sks else dur_B + 1.0

            # 首个共享块之前也可能已有可靠的同角色主场发音。跨侧投影不能倒退到它之前。
            if not prev_sks:
                for kk in range(k_first - 1, -1, -1):
                    if ono_clause_flags[cl[kk]] or sides[kk] not in ("A", "B"):
                        continue
                    home = refined_A if sides[kk] == "A" else refined_B
                    prev = _clause_summary(home[spk].get(cl[kk], []))
                    if prev["skipped"] or prev["score"] < -3.40:
                        continue
                    if sides[kk] == "A":
                        proj_min_A = prev["en"]
                    else:
                        proj_min_B = prev["en"]
                    break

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
                        if all_cut_A:
                            drop_cut_prefix(x["k"], "A")
                    elif x["proj_A"] is not None:
                        if len(run) == 1 and x["proj_A_toks"] is None and x["scA"] >= -3.40:
                            continue
                        if x["scA"] >= -2.50 and x["cA"] < 0.30 and x["scB"] < x["scA"] - 0.50 and x["sc_A_at_B"] < x["scA"]:
                            continue
                        nst, nen = x["proj_A"]
                        if proj_min_A <= nst and nen <= a_hi + 0.5:
                            toks_new = x["proj_A_toks"] or _project_clause_tokens(
                                refined_B[spk].get(ci), ci, float(x["cov_B2A"][0]), dur_A
                            )
                            if toks_new is not None:
                                refined_A[spk][ci] = toks_new
                                stats["fixed_A"] += 1
                stats["fixed_A"] += _repair_shared_inversions(
                    run, "A", refined_A[spk], refined_B[spk], cl, sides,
                    ono_clause_flags, alignment_tokens, dur_A,
                )
            elif (-mean_ev_B) >= min_margin:
                all_cut_B = (mean_scB <= -5.2 and mean_scA >= -4.4 and mean_scB_proj <= -5.4 and mean_z1_A2B < 0.40)
                for x in run:
                    ci = int(x["ci"])
                    if all_cut_B or (x["kind"] == "UNSYNCED" and x["scB"] <= -5.0):
                        refined_B[spk][ci] = _make_skipped_clause_tokens(alignment_tokens[ci], ci)
                        stats["dropped_B"] += 1
                        if all_cut_B:
                            drop_cut_prefix(x["k"], "B")
                    elif x["proj_B"] is not None:
                        if len(run) == 1 and x["proj_B_toks"] is None and x["scB"] >= -3.40:
                            continue
                        if x["scB"] >= -2.50 and x["cB"] < 0.30 and x["scA"] < x["scB"] - 0.50 and x["sc_B_at_A"] < x["scB"]:
                            continue
                        nst, nen = x["proj_B"]
                        if proj_min_B <= nst and nen <= b_hi + 0.5:
                            toks_new = x["proj_B_toks"] or _project_clause_tokens(
                                refined_A[spk].get(ci), ci, float(x["cov_A2B"][0]), dur_B
                            )
                            if toks_new is not None:
                                refined_B[spk][ci] = toks_new
                                stats["fixed_B"] += 1
                stats["fixed_B"] += _repair_shared_inversions(
                    run, "B", refined_B[spk], refined_A[spk], cl, sides,
                    ono_clause_flags, alignment_tokens, dur_B,
                )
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

        # 组级修复可能只挪动前一句，遗留短句仍与另一角色的时钟吻合。
        # 复用已算出的双向 CTC 结果。独立检查原声，不用新落点支持下一次修复。
        pending = []
        for it in bad_items:
            if not it.get("clock_conflict"):
                continue
            k, ci = it["k"], it["ci"]
            prev = next((i for i in reversed(cl[:k]) if not ono_clause_flags[i]), None)
            nxt = next((i for i in cl[k+1:] if not ono_clause_flags[i]), None)
            if (prev is None or nxt is None or line_group[ci] != line_group[nxt]
                    or len(alignment_tokens[ci]) > 3 or len(clause_tid_seqs[nxt]) < 3):
                continue
            for src, dst, source, target, ctx_s, ctx_t in (
                ("B", "A", refined_B[spk], refined_A[spk], ctx_B, ctx_A),
                ("A", "B", refined_A[spk], refined_B[spk], ctx_A, ctx_B),
            ):
                candidate = it[f"proj_{dst}_toks"]
                cov = it[f"cov_{src}2{dst}"]
                if not candidate or not cov or it[f"sc_{src}_at_{dst}"] >= -3.4:
                    continue
                dt = cov[0]
                wav_s, wav_t = ctx_s.get("_stereo_wav"), ctx_t.get("_stereo_wav")
                if (wav_s is None or wav_t is None
                        or _clause_summary(source[ci])["st"] != it[f"st{src}"]
                        or _clause_summary(target[ci])["st"] != it[f"st{dst}"]
                        or not _verified_clock_inversion((prev, ci, nxt), source, target, dt, candidate)
                        or not _waveform_matches(wav_s, wav_t, it[f"st{src}"], it[f"en{src}"], dt)):
                    continue
                pending.append((dst, target, ci, candidate))
        for dst, target, ci, candidate in pending:
            target[ci] = candidate
            stats["fixed_" + dst] += 1
            if ownership is not None:
                ownership[spk][ci]["corrected_side"] = dst
    recovered = _recover_masked_shared(
        spk_to_clauses, spk_sides, (refined_A, refined_B), per_spk_dt,
        (ctx_A, ctx_B), (ch_A, ch_B), (adv_A, adv_B),
        alignment_tokens, ono_clause_flags, clause_tid_seqs,
    )
    stats["fixed_A"] += recovered
    stats["fixed_B"] += recovered
    for spk, clauses in spk_to_clauses.items():
        fixed_a, fixed_b = _repair_shared_boundaries(
            clauses, spk_sides.get(spk, []), (refined_A.get(spk, {}), refined_B.get(spk, {})),
            [per_spk_dt.get((spk, s), []) for s in "AB"],
            (ctx_A.get("_stereo_wav"), ctx_B.get("_stereo_wav")), (coop_A_np, coop_B_np),
            alignment_tokens, clause_tid_seqs, ono_clause_flags,
            line_group,
        )
        stats["fixed_A"] += fixed_a
        stats["fixed_B"] += fixed_b
    if enable_ono_gate:
        verified = _recover_shared_ono(
            spk_to_clauses, spk_sides, (refined_A, refined_B), per_spk_dt,
            (ctx_A.get("_stereo_wav"), ctx_B.get("_stereo_wav")), (coop_A_np, coop_B_np),
            alignment_tokens, clause_tid_seqs, ono_clause_flags,
        )
        stats["fixed_A"] += verified
        stats["fixed_B"] += verified
    return stats



