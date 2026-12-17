# -*- coding: utf-8 -*-
"""FA-ASMR V2 — 纯净后处理与时间戳聚合模块

负责：
1. Pre-expansion 跨度回映射与单行起止聚合
2. 选择性长静音吸附（Selective Silence Snapping）
3. 严格单调无重叠时间轴保障
"""
from __future__ import annotations

import numpy as np
from typing import Iterable, List, Tuple, Dict, Any, Optional, Sequence

from fa_asmr.aligners.align_acoustic import compute_track_noise_floor
from fa_asmr.aligners.align_utils import _PUNCT_RE, _format_time

FRAME_SEC: float = 0.02
_CONTINUABLE_PHONEMES = frozenset({"a", "i", "u", "e", "o", "n"})


def _get_max_consonant_lead_sec(consonant_str: str) -> float:
    """计算假名音节中辅音声母相对韵母元音的最大生理提前量 (秒)。

    参考语音学文献与生理发音统计：
    - 清擦音族 (/s/, /sh/, /f/, /h/): 80~180ms，上限 220ms
    - 破擦音族 (/ts/, /ch/, /j/, /z/): 80~150ms，上限 180ms
    - 塞音族 (/t/, /k/, /p/, /b/, /d/, /g/): 40~100ms，上限 150ms
    - 鼻音/流音/半元音 (/m/, /n/, /r/, /w/, /y/): 上限 150ms
    """
    if not consonant_str:
        return 0.20
    c_low = consonant_str.lower()
    if c_low.startswith(("sh", "s", "f", "h")):
        return 0.22
    if c_low.startswith(("ts", "ch", "j", "z")):
        return 0.18
    if c_low.startswith(("t", "k", "p", "b", "d", "g")):
        return 0.15
    if c_low.startswith(("m", "n", "r", "w", "y")):
        return 0.15
    # 非典型或多字符辅音组合仍需返回有限的保守上限，避免调用方
    # 在元音起振点回溯时收到 None 并触发 TypeError。
    return 0.15


def _is_isolated_gasp_line(raw_tokens: List[str]) -> bool:
    """判定当前行是否为独立促音惊叹句（如 ......っ!）。

    特征：包含促音 ('* 或 *)，且没有任何元音 (a, i, u, e, o)。
    """
    if not raw_tokens:
        return False
    joined = "".join(raw_tokens).lower()
    if any(v in joined for v in "aiueo"):
        return False
    return all(t in {"'*", "*", "'"} for t in raw_tokens)


def _snap_isolated_gasp_db(
    tok_s: float,
    tok_e: float,
    prev_speech_end: float,
    next_speech_start: float,
    frame_rms_db: Any,
    frame_duration: float = FRAME_SEC,
    min_gasp_sec: float = 0.06,  # 60ms
    max_gasp_sec: float = 0.45,  # 450ms 严格时间上限，防止误判为长杂音/长水声
    lead_margin_sec: float = 0.25,
    trail_margin_sec: float = 0.15,
) -> Tuple[float, float]:
    """对独立促音惊叹句（如 ......っ!）进行短脉冲声学吸附。"""
    rms = np.asarray(frame_rms_db)
    total_frames = len(rms)

    search_st = prev_speech_end + lead_margin_sec
    search_en = next_speech_start - trail_margin_sec
    if search_en <= search_st + min_gasp_sec:
        return tok_s, tok_e

    st_f = max(0, int(round(search_st / frame_duration)))
    en_f = min(total_frames, int(round(search_en / frame_duration)))
    window_rms = rms[st_f:en_f]
    if len(window_rms) < 3:
        return tok_s, tok_e

    local_floor_db = float(np.percentile(window_rms, 25))
    burst_thr_db = max(local_floor_db + 8.0, -60.0)

    min_f = int(round(min_gasp_sec / frame_duration))
    max_f = int(round(max_gasp_sec / frame_duration))

    bursts = []
    in_b = False
    b_st = 0
    for idx, val in enumerate(window_rms):
        if val >= burst_thr_db and not in_b:
            in_b = True
            b_st = idx
        elif val < burst_thr_db and in_b:
            in_b = False
            dur_f = idx - b_st
            if min_f <= dur_f <= max_f:
                p_val = np.max(window_rms[b_st:idx])
                bursts.append((st_f + b_st, st_f + idx, p_val))

    if in_b:
        dur_f = len(window_rms) - b_st
        if min_f <= dur_f <= max_f:
            p_val = np.max(window_rms[b_st:])
            bursts.append((st_f + b_st, st_f + len(window_rms), p_val))

    if bursts:
        bursts.sort(key=lambda x: x[2], reverse=True)
        best_st_f, best_en_f, _ = bursts[0]
        new_s = best_st_f * frame_duration
        new_e = best_en_f * frame_duration
        return new_s, max(new_s + 0.15, new_e)

    # 未检测到符合时长的短爆发，退化为紧贴下一句前 0.6s
    fallback_s = max(search_st, next_speech_start - 0.60)
    fallback_e = fallback_s + 0.20
    return fallback_s, fallback_e


def _build_raw_index_map(kept_indices, n_raw):
    """原始 token 下标 → canonical token 下标。

    被 _canonicalize_line_tokens 过滤掉的 token 继承「前一个」canonical token 的时间；
    位于首个 canonical 之前的 token 继承首个 canonical。保证输出条数 == 输入 token 数，
    调用方按下标对齐时不会整体错位。
    """
    if n_raw <= 0:
        return []
    mapping = [None] * n_raw
    ptr = 0
    last = None
    for j in range(n_raw):
        if ptr < len(kept_indices) and kept_indices[ptr] == j:
            last = ptr
            ptr += 1
        mapping[j] = last
    first = next((m for m in mapping if m is not None), None)
    if first is not None:
        for j in range(n_raw):
            if mapping[j] is not None:
                break
            mapping[j] = first
    return mapping


def _post_process_tokens(
    grouped_spans: List[List[Any]],
    lines: List[Dict[str, Any]],
    frame_duration: float = FRAME_SEC,
    frame_rms_db: Optional[Any] = None,
    silence_threshold_db: Optional[float] = None,
    enable_silence_snap: bool = True,
) -> List[Dict[str, Any]]:
    """将全局 CTC 的 token spans 映射并聚合成逐行结果。

    输出条数严格等于各行原始 token 数之和（lines[i]["n_raw"]），
    调用方按下标与输入 text_tokens 一一对应。
    """
    raw_results = []

    for li, (spans, pl) in enumerate(zip(grouped_spans, lines)):
        nt_orig = len(pl.get("tokens", []))
        if nt_orig == 0:
            continue

        st = float(min(s.start for s in spans)) * frame_duration
        en = float(max(s.end for s in spans)) * frame_duration

        # 行级选择性长静音吸附：若整句台词前导在深静音中且超过 0.5s，吸附至起振点前 120ms
        if enable_silence_snap and frame_rms_db is not None and silence_threshold_db is not None:
            rms = np.asarray(frame_rms_db)
            total_f = len(rms)
            st_f = max(0, int(round(st / frame_duration)))
            en_f = min(total_f, int(round(en / frame_duration)))
            if st_f < total_f and rms[st_f] <= silence_threshold_db:
                active_f = st_f
                while active_f < en_f and rms[active_f] <= silence_threshold_db:
                    active_f += 1
                silence_dur = (active_f - st_f) * frame_duration
                if silence_dur >= 0.5 and active_f < en_f:
                    speech_sec = active_f * frame_duration
                    st = max(st, speech_sec - 0.12)

        n_raw = int(pl.get("n_raw", nt_orig))
        raw_tokens = pl.get("raw_tokens") or pl["tokens"]

        # 独立促音惊叹句（如 ......っ!）短脉冲物理声学吸附：
        # 若整行仅包含促音且无任何元音，CTC 会在静音中向左塌缩至上一句尾。
        # 此时以前后句发音边界为屏障，在静音带中严格搜索 60ms~450ms 的信噪比突跃短脉冲。
        is_gasp = _is_isolated_gasp_line(raw_tokens)

        if is_gasp and frame_rms_db is not None:
            prev_en = float(max(s.end for s in grouped_spans[li - 1])) * frame_duration if li > 0 else 0.0
            next_st = float(min(s.start for s in grouped_spans[li + 1])) * frame_duration if (li + 1 < len(grouped_spans) and len(grouped_spans[li + 1]) > 0) else en
            st, en = _snap_isolated_gasp_db(st, en, prev_en, next_st, frame_rms_db, frame_duration)
        idx_map = _build_raw_index_map(pl.get("orig_idx"), n_raw)
        ii_folds = pl.get("ii_folds") or []
        first_to_second = {f: s for f, s in ii_folds}
        second_to_first = {s: f for f, s in ii_folds}

        ranges = pl.get("token_id_ranges")
        # 逐 token 真实物理时间映射（短句句首 ii 紧耦合平分，多音素 token 跨度聚合，其余保留 CTC 真实发音起止与声学时长）
        for j in range(n_raw):
            tok_score = None
            branch_phones = None
            if is_gasp:
                tok_s = st
                tok_e = en
            else:
                ci = idx_map[j] if j < len(idx_map) else None
                if ci is None:
                    ci = 0
                ci = min(ci, len(spans) - 1)
                if ranges and ci < len(ranges):
                    st_id, en_id = ranges[ci]
                    st_id = min(st_id, len(spans) - 1)
                    en_id = min(max(st_id + 1, en_id), len(spans))
                    tok_s = float(spans[st_id].start) * frame_duration
                    tok_e = float(spans[en_id - 1].end) * frame_duration
                    # 多音素 token 的置信度取跨度内最弱一帧（最不利原则）：
                    # 只要有一个音素塌陷，整 token 不可信。
                    unit_spans = spans[st_id:en_id]
                    tok_score = float(min(s.score for s in unit_spans))
                    if any(hasattr(s, "branch_phones") for s in unit_spans):
                        branch_phones = tuple(
                            phone for s in unit_spans
                            for phone in getattr(s, "branch_phones", ((s.token, s.start, s.end),))
                        )

                    # 方案 1：元音起振点反向锚定法 (Vowel Onset Time Back-Tracking)
                    # 若假名音节包含辅音声母 + 韵母元音，辅音起点严格受限于元音起振点前生理上限 max_lead 秒，
                    # 杜绝清擦音/破擦音/塞音在静音区向左漫延与提前抢跑。
                    c_tok = pl["tokens"][ci] if ci < len(pl.get("tokens", [])) else ""
                    chars = list(c_tok)
                    first_vowel_offset = -1
                    for k, ch in enumerate(chars):
                        if ch in {"a", "i", "u", "e", "o"}:
                            first_vowel_offset = k
                            break
                    # 主读音的辅音长度和元音位置不能用于裁剪胜出的备选读音。
                    if branch_phones is None and first_vowel_offset > 0 and (st_id + first_vowel_offset) < len(spans):
                        v_span = spans[st_id + first_vowel_offset]
                        vowel_onset = float(v_span.start) * frame_duration
                        c_str = "".join(chars[:first_vowel_offset])
                        max_lead = _get_max_consonant_lead_sec(c_str)
                        earliest_allowed = vowel_onset - max_lead
                        if tok_s < earliest_allowed:
                            tok_s = earliest_allowed
                else:
                    span = spans[ci]
                    tok_s = float(span.start) * frame_duration
                    tok_e = float(span.end) * frame_duration
                    tok_score = float(span.score)
            if tok_s < st:
                tok_s = st

            # 处理每个由标点分割的短句句首 ii 折叠还原：平分物理长音区间
            if j in first_to_second:
                tot_dur = max(tok_e - tok_s, 2 * frame_duration)
                mid = tok_s + tot_dur * 0.5
                tok_e = mid
            elif j in second_to_first:
                tot_dur = max(tok_e - tok_s, 2 * frame_duration)
                mid = tok_s + tot_dur * 0.5
                tok_s = mid
                tok_e = tok_s + tot_dur * 0.5
            else:
                if tok_e < tok_s + frame_duration:
                    tok_e = tok_s + frame_duration

            raw_results.append({
                "token": raw_tokens[j] if j < len(raw_tokens) else "",
                "original_start": tok_s,
                "original_end": tok_e,
                "line_index": li,
                "stage": "global_ctc",
                # CTC 对齐置信度（log-softmax 尺度，越接近 0 越可信）。
                # 供下游「拟声词守门器」做声学证伪；is_gasp 行无独立 span 分数，
                # 用 0.0 占位（gasps 走独立的物理吸附判定，不经守门器）。
                "score": (tok_score if tok_score is not None else 0.0),
            })
            if branch_phones is not None:
                raw_results[-1]["_alt_pron"] = True
                raw_results[-1]["_phone_spans"] = branch_phones

    return raw_results


def _to_2d_f32(arr: Any) -> Optional[np.ndarray]:
    if arr is None:
        return None
    if hasattr(arr, "detach"):
        np_arr = arr.detach().cpu().numpy()
    else:
        np_arr = np.asarray(arr)
    if np_arr.ndim == 3:
        np_arr = np_arr[0]
    if np_arr.ndim != 2 or np_arr.shape[0] <= 0 or np_arr.shape[1] <= 1:
        return None
    return np_arr.astype(np.float32, copy=False)


def _norm_speaker_key(spk: Any) -> Any:
    if not spk:
        return None
    if isinstance(spk, (list, tuple)):
        cleaned = tuple(str(x).strip() for x in spk if str(x).strip())
        return cleaned if cleaned else None
    s = str(spk).strip()
    return (s,) if s else None


def extend_clause_tail_ends(
    results: List[Dict[str, Any]],
    emission_L: Any,
    emission_R: Any,
    rms_l: Any,
    rms_r: Any,
    tok_dict: Dict[str, int],
    *,
    blank: int = 0,
    ignored_classes: Iterable[int] = (),
    floor_l: Optional[float] = None,
    floor_r: Optional[float] = None,
    clause_speakers: Optional[Sequence[Any]] = None,
    frame_duration: float = FRAME_SEC,
    max_extend_sec: float = 1.80,
    safety_gap_sec: float = 0.04,
    min_nb_prob: float = 0.50,
    max_blank_gap: float = 5.8,
    bridge_min_nb_prob: float = 0.35,
    bridge_max_blank_gap: float = 7.2,
    refractory_bridge_frames: int = 3,
    min_strong_frames: int = 2,
    rms_floor_margin_db: float = 6.0,
    abs_rms_floor_db: float = -52.0,
    max_rms_drop_db: float = 17.0,
) -> Dict[str, Any]:
    """基于「去 Blank 条件分布 + 同耳道物理能量门控」延续 CTC 1 帧截断的句尾拖声。

    MMS-FA + LoRA 因 CTC 尖峰效应，绝大多数音素仅持续 1~2 帧（20~40ms），但实测表明
    在真实句尾拖声区间内，剥离 <blank> 后的条件概率 P(v | !blank) 仍稳定维持在 85%~98%，
    与纯静音区间存在清晰鸿沟。本函数在保证不重叠下一句、不吃进静音的前提下，将可延续
    有声尾音（元音 a/i/u/e/o 与鼻音 n）精确延伸至真实收声帧。

    原地更新 results 中受影响 token 的 original_end（以及已存在的 end 字段），返回统计摘要。
    """
    summary: Dict[str, Any] = {
        "extended_clauses": 0,
        "total_added_sec": 0.0,
        "max_added_sec": 0.0,
    }
    if not results or not tok_dict:
        return summary

    em_L = _to_2d_f32(emission_L)
    em_R = _to_2d_f32(emission_R)
    if em_L is None and em_R is None:
        return summary
    if em_L is None:
        em_L = em_R
    elif em_R is None:
        em_R = em_L

    rms_L_arr = np.asarray(rms_l, dtype=np.float32) if rms_l is not None else None
    rms_R_arr = np.asarray(rms_r, dtype=np.float32) if rms_r is not None else None
    if rms_L_arr is None and rms_R_arr is None:
        return summary
    if rms_L_arr is None:
        rms_L_arr = rms_R_arr
    elif rms_R_arr is None:
        rms_R_arr = rms_L_arr

    T = min(int(em_L.shape[0]), int(em_R.shape[0]), int(rms_L_arr.shape[0]), int(rms_R_arr.shape[0]))
    C = min(int(em_L.shape[1]), int(em_R.shape[1]))
    if T <= 2 or C <= 2:
        return summary

    fl_L = float(compute_track_noise_floor(rms_L_arr[:T])) if floor_l is None else float(floor_l)
    fl_R = float(compute_track_noise_floor(rms_R_arr[:T])) if floor_r is None else float(floor_r)

    blank_id = int(blank)
    ignored = {int(c) for c in ignored_classes}
    valid_ids = [c for c in range(C) if c != blank_id and c not in ignored]
    if len(valid_ids) < 2:
        return summary
    valid_ids_arr = np.asarray(valid_ids, dtype=np.int64)
    id_to_col = {cid: idx for idx, cid in enumerate(valid_ids)}

    continuable_ids = {
        int(tok_dict[ch])
        for ch in _CONTINUABLE_PHONEMES
        if ch in tok_dict and int(tok_dict[ch]) in id_to_col
    }
    if not continuable_ids:
        return summary

    # 1. 按 line_index 归组为子句记录（保持原有顺序，不做重排）
    clauses_by_li: Dict[int, List[int]] = {}
    clause_order: List[int] = []
    for idx, r in enumerate(results):
        li = int(r.get("line_index", 0))
        if li not in clauses_by_li:
            clauses_by_li[li] = []
            clause_order.append(li)
        clauses_by_li[li].append(idx)

    clause_meta: List[Dict[str, Any]] = []
    for li in clause_order:
        idxs = clauses_by_li[li]
        active_idxs = [
            i for i in idxs
            if not results[i].get("skipped")
            and results[i].get("original_start") is not None
            and results[i].get("original_end") is not None
        ]
        if not active_idxs:
            continue

        cl_st = min(float(results[i]["original_start"]) for i in active_idxs)
        cl_en = max(float(results[i]["original_end"]) for i in active_idxs)
        if not (np.isfinite(cl_st) and np.isfinite(cl_en)) or cl_en <= 0.0:
            continue

        # 确定末音素及其所在 token 下标
        last_tid: Optional[int] = None
        last_tok_idx: Optional[int] = None
        eval_frames: List[Tuple[int, int, int]] = []  # (tid, f0, f1) for dominant ear estimation

        for i in active_idxs:
            r = results[i]
            p_spans = r.get("_phone_spans")
            if p_spans:
                for tid, ps, pe in p_spans:
                    tid_i = int(tid)
                    if tid_i in id_to_col and int(pe) > int(ps):
                        eval_frames.append((tid_i, int(ps), int(pe)))
                        last_tid = tid_i
                        last_tok_idx = i
            elif not r.get("_alt_pron"):
                cleaned = _PUNCT_RE.sub("", str(r.get("token", ""))).lower()
                cids = [int(tok_dict[ch]) for ch in cleaned if ch in tok_dict and int(tok_dict[ch]) in id_to_col]
                if cids:
                    f0 = max(0, min(T - 1, int(round(float(r["original_start"]) / frame_duration))))
                    f1 = max(f0 + 1, min(T, int(round(float(r["original_end"]) / frame_duration))))
                    eval_frames.append((cids[-1], f0, f1))
                    last_tid = cids[-1]
                    last_tok_idx = i

        # 判定本句末段主耳道（优先看末 4 个音素，兼容句中换耳）
        ear = "L"
        if eval_frames:
            tail_eval = eval_frames[-4:]
            sc_L_list = []
            sc_R_list = []
            for tid_i, f0, f1 in tail_eval:
                c0 = max(0, min(T - 1, f0))
                c1 = max(c0 + 1, min(T, f1))
                sc_L_list.append(float(np.mean(em_L[c0:c1, tid_i])))
                sc_R_list.append(float(np.mean(em_R[c0:c1, tid_i])))
            if float(np.mean(sc_R_list)) > float(np.mean(sc_L_list)):
                ear = "R"

        spk_key = None
        if clause_speakers is not None and 0 <= li < len(clause_speakers):
            spk_key = _norm_speaker_key(clause_speakers[li])

        clause_meta.append({
            "li": li,
            "idxs": idxs,
            "active_idxs": active_idxs,
            "st": cl_st,
            "en": cl_en,
            "last_tid": last_tid,
            "last_tok_idx": last_tok_idx,
            "ear": ear,
            "spk": spk_key,
        })

    if not clause_meta:
        return summary

    # 按起点排序索引，方便快速查找后续碰撞边界（同角色 或 同耳道他角）
    by_start = sorted(clause_meta, key=lambda c: (c["st"], c["en"]))
    max_ext_f = max(0, int(round(float(max_extend_sec) / frame_duration)))
    safety_f = max(0, int(round(float(safety_gap_sec) / frame_duration)))

    for cm in clause_meta:
        last_tid = cm["last_tid"]
        last_tok_idx = cm["last_tok_idx"]
        if last_tid is None or last_tok_idx is None or last_tid not in continuable_ids:
            continue

        cur_en = float(cm["en"])
        en_f = int(round(cur_en / frame_duration))
        if en_f <= 0 or en_f >= T:
            continue

        # 计算安全上界：不越过同角色下一句起点，也不越过同耳道其他角色下一句起点
        ceil_sec = min(cur_en + float(max_extend_sec), float(T * frame_duration))
        cur_spk = cm["spk"]
        cur_ear = cm["ear"]
        for other in by_start:
            if other["li"] == cm["li"]:
                continue
            ost = float(other["st"])
            if ost >= ceil_sec + float(safety_gap_sec):
                break
            if ost < cur_en - 0.02:
                continue
            same_spk = (cur_spk is None and other["spk"] is None) or (cur_spk is not None and other["spk"] == cur_spk)
            same_ear = (other["ear"] == cur_ear)
            if same_spk or same_ear:
                cand_ceil = ost - float(safety_gap_sec)
                if cand_ceil < ceil_sec:
                    ceil_sec = cand_ceil

        ceil_f = min(T, en_f + max_ext_f, int(np.floor((ceil_sec + 1e-6) / frame_duration)))
        if ceil_f <= en_f + min_strong_frames - 1:
            continue

        if cur_ear == "L":
            em_dom, rms_dom, fl_dom = em_L, rms_L_arr, fl_L
        else:
            em_dom, rms_dom, fl_dom = em_R, rms_R_arr, fl_R

        # 句尾参考音量（取原 CTC 末帧及前一帧较高值，并随拖尾主峰动态更新，确保衰减超过 17 dB 立刻收止）
        ref_f0 = max(0, en_f - 2)
        tail_peak_rms = float(np.max(rms_dom[ref_f0:en_f]))
        base_rms_floor = max(fl_dom + float(rms_floor_margin_db), float(abs_rms_floor_db))

        # 仅对候选窗口 [en_f : ceil_f] 计算去 Blank 条件概率，极低开销
        em_win = em_dom[en_f:ceil_f]
        sub = em_win[:, valid_ids_arr]  # (W, V)
        mx = np.max(sub, axis=1, keepdims=True)
        ex = np.exp(sub - mx)
        nb_probs = ex / np.sum(ex, axis=1, keepdims=True)

        v_col = id_to_col[last_tid]
        blk_vec = em_win[:, blank_id]
        v_vec = em_win[:, last_tid]
        gap_vec = blk_vec - v_vec
        pv_vec = nb_probs[:, v_col]
        top1_cols = np.argmax(nb_probs, axis=1)
        top1_probs = nb_probs[np.arange(len(em_win)), top1_cols]
        rms_win = rms_dom[en_f:ceil_f]

        strong_count = 0
        last_strong_off = -1
        weak_streak = 0

        for off in range(len(em_win)):
            rms_v = float(rms_win[off])
            if rms_v > tail_peak_rms:
                tail_peak_rms = rms_v
            if rms_v < max(base_rms_floor, tail_peak_rms - float(max_rms_drop_db)):
                break

            pv = float(pv_vec[off])
            gap = float(gap_vec[off])
            t1_col = int(top1_cols[off])
            t1_prob = float(top1_probs[off])
            is_top1 = (t1_col == v_col)

            # 若其他明确音素接管（新字起音），立即终止，防止吞下一音素
            if not is_top1:
                t1_id = int(valid_ids[t1_col])
                t1_gap = float(blk_vec[off] - em_win[off, t1_id])
                if t1_prob >= 0.55 or t1_gap <= 4.0:
                    break

            is_strong = (is_top1 and pv >= float(min_nb_prob) and gap <= float(max_blank_gap))
            if is_strong:
                strong_count += 1
                last_strong_off = off
                weak_streak = 0
                continue

            # CTC 尖峰后前 1~3 帧常见短暂不应期低谷，允许桥接，但必须后续出现真强延续才生效
            in_refractory = (off < int(refractory_bridge_frames) and strong_count == 0)
            is_bridge = (
                is_top1
                and pv >= float(bridge_min_nb_prob)
                and gap <= float(bridge_max_blank_gap)
            )
            if in_refractory and is_bridge:
                continue

            # 拖尾中段允许单帧轻微抖动（不计入最终结束帧，除非后面重新出现强帧）
            weak_streak += 1
            if strong_count > 0 and weak_streak <= 1 and is_bridge:
                continue
            break

        if strong_count >= int(min_strong_frames) and last_strong_off >= 0:
            new_en_f = en_f + last_strong_off + 1
            new_en = min(ceil_sec, float(new_en_f * frame_duration))
            added = new_en - cur_en
            if added >= frame_duration - 1e-6:
                # 更新末音素 token 及紧随其后的尾部非发音/标点继承 token
                for idx_tok in cm["active_idxs"]:
                    if idx_tok < last_tok_idx:
                        continue
                    tok_r = results[idx_tok]
                    old_e = float(tok_r["original_end"])
                    if idx_tok == last_tok_idx or abs(old_e - cur_en) <= 1e-3:
                        tok_r["original_end"] = new_en
                        if "end" in tok_r:
                            tok_r["end"] = _format_time(new_en)
                        # 同步保持 _phone_spans_ref 一致性（若下游检查到位移不会误判为平移）
                        if "_phone_spans_ref" in tok_r and tok_r.get("_phone_spans_ref") is not None:
                            ref_s, _ = tok_r["_phone_spans_ref"]
                            tok_r["_phone_spans_ref"] = (ref_s, new_en)

                summary["extended_clauses"] += 1
                summary["total_added_sec"] += added
                if added > summary["max_added_sec"]:
                    summary["max_added_sec"] = added

    return summary
