# -*- coding: utf-8 -*-
"""语法 × 声学联合重分段（syntax + acoustic DP re-segmentation）。

设计动机
--------
1. 纯标点切分在两类常见 ASMR 台本上都有死角：
   - 官方台本一行过长（40~60 字）且缺少标点：纯标点切不开，导致字幕爆屏；
   - 慢语速 ASMR 声优在格助词（如「沈黙に、包まれていたい」）后喘气停顿 >1s：
     纯声学阈值一刀切下去会把完整的动宾/补谓结构劈成半截残片。
2. 本模块结合 UniDic 形态素语法边界（`syntax_break.py`）与 CTC 真实发音时间戳，
   对每个原始台本行内部运行全局最优动态规划（DP）断行：
   - 严格保留原始台本的大行边界（`\n`），绝不跨台本行吞并；
   - 在超长行上自动寻找最优语法从句界（接续助词、条件形、无标点句末、主题助词等）
     结合声学气口均衡拆分，绝不劈词、绝不劈注音块、绝不制造孤儿短残片；
   - 对格助词紧接直接谓语的弱黏着逗号（如「沈黙に、包まれていたい」）提供保护，
     不因普通换气停顿把一句话劈成两半；
   - 当 `fugashi`/UniDic 不可用或显式关闭 `enable_syntax=False` 时平滑降级为标点+声学 DP。

纯函数，无副作用；不依赖音频，只依赖已对齐的时间与文本。
"""
from __future__ import annotations

import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import fa_asmr.text.clause as clause
from fa_asmr.text.clause import F

# 易错拟声判定不可用时的降级告警只打一次（见 _is_ono_span）
_ONO_IMPORT_WARNED = False

_RUBY_SURFACE_RE = re.compile(r"\{([^|]+)\|[^}]+\}")
_WORD_CHAR_RE = re.compile(r"[\u3041-\u309F\u30A0-\u30FF\u4E00-\u9FFF\u3400-\u4DBF々A-Za-z0-9Ａ-Ｚａ-ｚ０-９ー]")


def _is_cut_candidate(item: dict) -> bool:
    return clause.is_punct_cut_point(item)


def _nearest_time(result_list, rl_time, idx, direction):
    """direction=-1 向左 / +1 向右，返回 (start_sec, end_sec) 或 None。
    严格行内有界：绝不越过换行符 \n 跨行偷时间，杜绝句末标点被误判为空白间隙而插换行吞字。
    """
    step = -1 if direction < 0 else 1
    j = idx + step
    while 0 <= j < len(result_list):
        if result_list[j].get("orig") == "\n":
            break
        if j in rl_time:
            return rl_time[j]
        j += step
    return None


def _nearest_time_in_range(
    result_list: Sequence[Dict[str, Any]],
    rl_time: Dict[int, Tuple[float, float]],
    start: int,
    end: int,
    from_right: bool,
) -> Optional[Tuple[float, float]]:
    """在 [start, end) 区间内找最靠左或最靠右的带时间 token。"""
    rng = range(end - 1, start - 1, -1) if from_right else range(start, end)
    for j in rng:
        if result_list[j].get(F.ONO_DROPPED):
            continue
        if j in rl_time:
            return rl_time[j]
    return None


def _item_visible_word_len(item: Dict[str, Any]) -> int:
    """计算单个 result_list 项的可见正文字符数（按屏幕上实际看到的字数计）。"""
    if item.get(F.ONO_DROPPED) or item.get(F.RUBY_PLACEHOLDER):
        return 0
    orig = item.get("orig", "")
    if not orig or orig == "\n":
        return 0
    if _is_cut_candidate(item):
        return 0
    raw = str(clause.src_text(item) or "")
    if not raw or raw == "\n":
        return 0
    surf = _RUBY_SURFACE_RE.sub(r"\1", raw)
    return len(_WORD_CHAR_RE.findall(surf))


def _measure_phrase_chars(result_list, start_idx: int) -> int:
    """向右测量下一个子句直到标点或行尾的可见字符数。"""
    count = 0
    j = start_idx
    while j < len(result_list):
        it = result_list[j]
        orig = it.get("orig", "")
        if orig == "\n":
            break
        if _is_cut_candidate(it):
            break
        if orig and not it.get(F.RUBY_PLACEHOLDER, False):
            count += len(orig)
        j += 1
    return count


def _is_ono_span(result_list, start_idx: int, end_idx: Optional[int] = None) -> bool:
    """该子句是否为【易错拟声行】—— True / False，只有两种。"""
    from fa_asmr.text.clause import is_voicing_mark as _is_voicing_mark, ono_token_surface as _ono_token_surface
    toks = []
    j = start_idx
    while j < len(result_list):
        if end_idx is not None and j >= end_idx:
            break
        it = result_list[j]
        orig = it.get("orig", "")
        if orig == "\n":
            break
        if end_idx is None and _is_cut_candidate(it):
            break
        if it.get(F.ONO_DROPPED):
            j += 1
            continue
        if it.get("pron") and orig:
            toks.append(_ono_token_surface(it))
        elif toks and _is_voicing_mark(it):
            toks.append("゛")
        j += 1
    if not toks:
        return False
    try:
        from fa_asmr.text.ono_filter import is_easy_ono
    except ImportError as e:
        global _ONO_IMPORT_WARNED
        if not _ONO_IMPORT_WARNED:
            _ONO_IMPORT_WARNED = True
            print(
                f"  ⚠ [resegment] 易错拟声判定不可用（{type(e).__name__}: {e}），"
                "已降级为「一律非拟声」——类型边界切分失效。",
                file=sys.stderr,
            )
        return False
    return is_easy_ono("".join(toks))


def _span_speaker(
    result_list: Sequence[Dict[str, Any]],
    start: int,
    end: int,
    from_right: bool,
) -> Optional[Tuple[str, ...]]:
    rng = range(end - 1, start - 1, -1) if from_right else range(start, end)
    for j in rng:
        it = result_list[j]
        if it.get(F.ONO_DROPPED):
            continue
        if it.get(F.SPK):
            return tuple(it[F.SPK])
    return None


def _resegment_single_line(
    result_list: Sequence[Dict[str, Any]],
    ln_s: int,
    ln_e: int,
    rl_time: Dict[int, Tuple[float, float]],
    hard_thr_sec: float,
    soft_gap_sec: float,
    max_line_chars: int,
    ono_max_line_chars: int,
    enable_syntax: bool,
    tagger: Any,
) -> List[Dict[str, Any]]:
    """对单个原始台本行 [ln_s, ln_e) 执行语法 × 声学联合 DP 断行。"""
    if ln_e <= ln_s + 1:
        return list(result_list[ln_s:ln_e])

    # 1) 预计算每个下标的可见正文字符前缀和
    n_len = ln_e - ln_s
    prefix_vis = [0] * (n_len + 1)
    for k in range(n_len):
        prefix_vis[k + 1] = prefix_vis[k] + _item_visible_word_len(result_list[ln_s + k])
    total_vis = prefix_vis[n_len]
    if total_vis == 0:
        return list(result_list[ln_s:ln_e])

    # 2) 收集候选切点（下标表示在 rl[cut_idx] 之后插 \n，对应切片边界 boundary = cut_idx + 1）
    syntax_map: Dict[int, Dict[str, Any]] = {}
    if enable_syntax:
        try:
            from fa_asmr.text.syntax_break import score_result_list_line
            syntax_map = score_result_list_line(result_list, ln_s, ln_e, tagger=tagger)
        except Exception:
            syntax_map = {}

    # 补充标点团块尾切点，确保即使纯标点/非日文/特殊符号也能被识别
    punct_cuts: Dict[int, Dict[str, Any]] = {}
    idx = ln_s
    seen_vis = 0
    while idx < ln_e:
        it = result_list[idx]
        seen_vis += _item_visible_word_len(it)
        if _is_cut_candidate(it) and seen_vis > 0:
            j = idx
            while j + 1 < ln_e and _is_cut_candidate(result_list[j + 1]):
                j += 1
            if j < ln_e - 1 and prefix_vis[j + 1 - ln_s] < total_vis:
                cluster = "".join(str(clause.src_text(result_list[p]) or "") for p in range(idx, j + 1))
                has_strong = any(c in "。！？!?" for c in cluster)
                has_expr = any(c in "♡♥♪☆★" for c in cluster)
                has_ellip = any(c in "…‥―—" for c in cluster)
                if has_strong:
                    punct_cuts[j] = {"score": 1.25, "is_strong_end": True, "is_punct": True, "reason": "punct_strong"}
                elif has_expr:
                    punct_cuts[j] = {"score": 0.90, "is_strong_end": True, "is_punct": True, "reason": "punct_expr"}
                elif has_ellip:
                    punct_cuts[j] = {"score": 0.65, "is_strong_end": False, "is_punct": True, "reason": "punct_ellipsis"}
                else:
                    punct_cuts[j] = {"score": 0.55, "is_strong_end": False, "is_punct": True, "reason": "punct_comma"}
            idx = j + 1
            continue
        idx += 1

    # 合并候选切点：若某标点切点已在 syntax_map 中，优先使用带 UniDic 语境精调后的得分（如沈黙に、的弱黏着降权）
    merged_cuts: Dict[int, Dict[str, Any]] = {}
    for rl_i, info in punct_cuts.items():
        if rl_i in syntax_map:
            merged_cuts[rl_i] = syntax_map[rl_i]
        else:
            merged_cuts[rl_i] = info
    if enable_syntax:
        for rl_i, info in syntax_map.items():
            if rl_i not in merged_cuts:
                # 仅吸收真正有用的非标点语法边界（避免把行首/行尾空段切出）
                vis_l = prefix_vis[rl_i + 1 - ln_s]
                vis_r = total_vis - vis_l
                if vis_l > 0 and vis_r > 0:
                    merged_cuts[rl_i] = info

    if not merged_cuts:
        return list(result_list[ln_s:ln_e])

    # 构造 DP 节点列表：nodes[0] = ln_s, nodes[-1] = ln_e, 中间节点为 cut_rl_idx + 1
    sorted_cut_idxs = sorted(merged_cuts.keys())
    nodes: List[int] = [ln_s] + [c + 1 for c in sorted_cut_idxs] + [ln_e]
    m_nodes = len(nodes)

    # 预计算每个内部切点 k (1 <= k <= m_nodes - 2) 的声学停顿、说话人切换、拟声切换与语法特征
    cut_info: List[Optional[Dict[str, Any]]] = [None] * m_nodes
    has_any_trigger = False
    line_is_ono = _is_ono_span(result_list, ln_s, ln_e)
    line_soft_lim = ono_max_line_chars if line_is_ono else max_line_chars
    if total_vis > line_soft_lim:
        has_any_trigger = True

    for k in range(1, m_nodes - 1):
        cut_rl_idx = nodes[k] - 1
        info = merged_cuts[cut_rl_idx]
        syn = float(info["score"])
        is_punct = bool(info.get("is_punct", False))
        is_strong_end = bool(info.get("is_strong_end", False))

        # 两侧最近有时间 token（在整行内寻找即可，绝不跨原换行）
        prev_t = _nearest_time_in_range(result_list, rl_time, ln_s, nodes[k], from_right=True)
        next_t = _nearest_time_in_range(result_list, rl_time, nodes[k], ln_e, from_right=False)
        gap_sec = max(0.0, next_t[0] - prev_t[1]) if (prev_t is not None and next_t is not None) else 0.0

        spk_l = _span_speaker(result_list, nodes[k - 1], nodes[k], from_right=True)
        spk_r = _span_speaker(result_list, nodes[k], nodes[k + 1], from_right=False)
        spk_changed = (spk_l is not None and spk_r is not None and spk_l != spk_r)

        type_changed = False
        if is_punct:
            ono_l = _is_ono_span(result_list, nodes[k - 1], nodes[k])
            ono_r = _is_ono_span(result_list, nodes[k], nodes[k + 1])
            type_changed = (ono_l != ono_r)

        if (
            spk_changed
            or (is_punct and is_strong_end and gap_sec >= 0.65)
            or (is_punct and syn >= 0.35 and gap_sec >= hard_thr_sec)
            or (is_punct and syn < 0.0 and gap_sec >= max(2.0, hard_thr_sec + 1.0))
            or (not is_punct and syn >= 0.70 and gap_sec >= max(1.15, hard_thr_sec + 0.15))
            or (type_changed and gap_sec >= soft_gap_sec)
        ):
            has_any_trigger = True

        cut_info[k] = {
            "syn": syn,
            "is_punct": is_punct,
            "is_strong_end": is_strong_end,
            "gap": gap_sec,
            "spk_changed": spk_changed,
            "type_changed": type_changed,
            "reason": info.get("reason", ""),
        }

    # 快路径：整行舒适不超长、且行内无任何需要切分的停顿/换人/类型界 -> 原样完整保留
    if not has_any_trigger:
        return list(result_list[ln_s:ln_e])

    # 3) 预计算每个内部切点的「落刀代价 cut_cost」与「未切跨越惩罚 skip_penalty」
    cut_cost = [0.0] * m_nodes
    skip_penalty = [0.0] * m_nodes

    for k in range(1, m_nodes - 1):
        ci = cut_info[k]
        assert ci is not None
        syn = ci["syn"]
        gap = ci["gap"]
        is_punct = ci["is_punct"]
        is_strong_end = ci["is_strong_end"]

        if ci["spk_changed"]:
            cut_cost[k] = 0.0
            skip_penalty[k] = 1000.0
            continue

        # 落刀代价（越小越鼓励在此切；有声学停顿则大幅降低切分成本）
        if is_strong_end and is_punct:
            cut_cost[k] = max(0.15, 1.10 - 1.25 * gap)
        elif is_strong_end:
            cut_cost[k] = max(0.45, 1.75 - 1.50 * gap)
        elif syn >= 0.70:
            cut_cost[k] = (
                max(0.35, 1.50 - 1.40 * gap)
                if is_punct
                else max(0.85, 2.35 - 1.65 * gap)
            )
        elif syn >= 0.35:
            cut_cost[k] = (
                max(0.75, 2.15 - 1.40 * gap)
                if is_punct
                else max(1.55, 3.30 - 1.55 * gap)
            )
        elif syn >= 0.0:
            cut_cost[k] = (
                max(1.20, 2.80 - 1.30 * gap)
                if is_punct
                else max(2.60, 5.00 - 1.35 * gap)
            )
        else:
            # 弱黏着格助词逗号（如「沈黙に、包まれていたい」）：高落刀门槛，保护主谓/动宾完整
            cut_cost[k] = max(3.60, 6.20 - 1.15 * max(0.0, gap - 0.50))

        # 跨越惩罚（如果在一段内部把该切点吞掉不切，会付出多少声学/语义连贯代价）
        sp = 0.0
        if is_strong_end and is_punct:
            if gap >= 0.65:
                sp += 3.80 + 3.20 * (gap - 0.65)
            elif gap >= soft_gap_sec:
                sp += 1.20
        elif is_punct and syn >= 0.35:
            if gap >= hard_thr_sec:
                sp += 3.40 + 2.60 * (gap - hard_thr_sec)
        elif is_punct and syn < 0.0:
            # 格助词紧接直接谓语：容忍慢语速换气，仅在真正超长停顿 (>=2.0s) 时才驱动切分
            thr_tight = max(2.00, hard_thr_sec + 1.00)
            if gap >= thr_tight:
                sp += 2.60 + 2.20 * (gap - thr_tight)
        elif (not is_punct) and syn >= 0.70:
            thr_syn = max(1.15, hard_thr_sec + 0.15)
            if gap >= thr_syn:
                sp += 3.00 + 2.20 * (gap - thr_syn)

        if ci["type_changed"] and (gap >= soft_gap_sec or is_punct):
            sp += 3.20

        skip_penalty[k] = sp

    # 跨越惩罚前缀和，O(1) 查询段 (a, b) 内部未切开的所有切点惩罚之和
    prefix_skip = [0.0] * (m_nodes + 1)
    for k in range(m_nodes):
        prefix_skip[k + 1] = prefix_skip[k] + skip_penalty[k]

    def _seg_cost(a: int, b: int) -> float:
        s_idx, e_idx = nodes[a], nodes[b]
        vis = prefix_vis[e_idx - ln_s] - prefix_vis[s_idx - ln_s]
        if vis <= 0:
            return 100.0

        is_whole_line = (a == 0 and b == m_nodes - 1)
        seg_ono = _is_ono_span(result_list, s_idx, e_idx)
        soft_lim = ono_max_line_chars if seg_ono else max_line_chars
        hard_lim = soft_lim + 6

        # 1) 超长惩罚
        len_pen = 0.0
        if vis > soft_lim:
            if vis <= hard_lim:
                len_pen = 0.55 * ((vis - soft_lim) ** 1.65)
            else:
                len_pen = 0.55 * (6.0 ** 1.65) + 3.00 * ((vis - hard_lim) ** 1.50)

        # 2) 孤儿短残片惩罚（拆行时严防把句尾 3~6 字单独劈成残片）
        short_pen = 0.0
        if not is_whole_line and not seg_ono:
            # 判断本段是否为相对独立的完整短句/感叹呼唤（两侧有强句界或大停顿）
            left_strong = (a == 0) or (
                cut_info[a] is not None
                and (cut_info[a]["is_strong_end"] or cut_info[a]["gap"] >= hard_thr_sec or cut_info[a]["type_changed"])
            )
            right_strong = (b == m_nodes - 1) or (
                cut_info[b] is not None
                and (cut_info[b]["is_strong_end"] or cut_info[b]["gap"] >= hard_thr_sec or cut_info[b]["type_changed"])
            )
            # 若左侧切点是弱黏着/低分切点，对右侧孤立短残片加倍惩罚（防止「沈黙に、| 包まれていたい。」）
            left_weak = (
                a > 0
                and cut_info[a] is not None
                and cut_info[a]["syn"] < 0.35
                and cut_info[a]["gap"] < max(2.0, hard_thr_sec + 1.0)
            )
            if vis <= 3:
                short_pen = 2.0 if (left_strong and right_strong) else 4.2
            elif vis <= 5:
                short_pen = 0.9 if (left_strong and right_strong) else 2.5
            elif vis <= 7 and (not left_strong or left_weak):
                short_pen = 1.4 if left_weak else 0.7

        # 3) 段内跨越未切的大停顿/换人/句末惩罚
        internal_skip = prefix_skip[b] - prefix_skip[a + 1]

        # 4) 拆行时的轻微长度均衡引导：偏好 10~20 字的舒适行宽，避免 25+7 这种头重脚轻
        balance_pen = 0.0
        if not is_whole_line and not seg_ono and total_vis > soft_lim:
            ideal = min(float(soft_lim) - 4.0, max(11.0, total_vis / max(2, int((total_vis + soft_lim - 1) // soft_lim))))
            balance_pen = 0.015 * ((vis - ideal) ** 2)

        return len_pen + short_pen + internal_skip + balance_pen

    # 4) 动态规划求全局最小总代价切分路径
    INF = 1e18
    dp = [INF] * m_nodes
    prev_node = [-1] * m_nodes
    dp[0] = 0.0

    for b in range(1, m_nodes):
        best_cost = INF
        best_a = 0
        for a in range(b):
            c_cut = cut_cost[a] if a > 0 else 0.0
            cand = dp[a] + c_cut + _seg_cost(a, b)
            if cand < best_cost:
                best_cost = cand
                best_a = a
        dp[b] = best_cost
        prev_node[b] = best_a

    # 回溯切分边界
    boundaries: List[int] = []
    cur = m_nodes - 1
    while cur > 0:
        a = prev_node[cur]
        if a > 0:
            boundaries.append(nodes[a])
        cur = a
    boundaries.reverse()

    if not boundaries:
        return list(result_list[ln_s:ln_e])

    # 按回溯出的边界拼装结果，并在切点处插入 F.INSERTED 换行符
    out_line: List[Dict[str, Any]] = []
    seg_s = ln_s
    for b_idx in boundaries:
        out_line.extend(result_list[seg_s:b_idx])
        out_line.append({"orig": "\n", "type": 0, "pron": "", F.INSERTED: True})
        seg_s = b_idx
    out_line.extend(result_list[seg_s:ln_e])
    return out_line


def apply_punctuation_resegment(
    result_list,
    rl_time,
    frame_sec: float = 0.02,
    thr_frames: int = 50,
    max_line_chars: int = 22,
    soft_gap_frames: int = 20,
    ono_max_line_chars: int = 32,
    enable_syntax: bool = True,
    tagger: Any = None,
) -> list:
    """语法 × 声学联合智能重分段（全局 DP）：
    1. 严格保留原始台本的大行边界（\\n），绝不擅自跨行吞并台本；
    2. 结合 UniDic 语法边界权重与 CTC 真实声学停顿，在行内求全局最优断行：
       - 超长行（即使缺少标点）可在接续助词、条件形、无标点句界等自然语法处优雅拆分；
       - 格助词紧接直接谓语的弱黏着逗号（如「沈黙に、包まれていたい」）受到保护，
         不因常规换气停顿把完整句子劈成孤立残片；
       - 拟声行使用更宽上限 `ono_max_line_chars`，并在拟声/实词类型边界处倾向切分；
    3. 绝不劈裂 `{漢字|かな}` 注音块或连续标点团块；单子句无合法切点时绝不生硬截断假名。
    """
    if not result_list:
        return []

    hard_thr_sec = float(thr_frames) * float(frame_sec)
    soft_gap_sec = float(soft_gap_frames) * float(frame_sec)

    eff_tagger = tagger
    if enable_syntax and eff_tagger is None:
        try:
            from fa_asmr.text.syntax_break import get_default_tagger
            eff_tagger = get_default_tagger()
        except Exception:
            eff_tagger = None

    out: List[Dict[str, Any]] = []
    n = len(result_list)
    ln_s = 0
    for i in range(n):
        if result_list[i].get("orig") == "\n":
            if i > ln_s:
                out.extend(
                    _resegment_single_line(
                        result_list=result_list,
                        ln_s=ln_s,
                        ln_e=i,
                        rl_time=rl_time,
                        hard_thr_sec=hard_thr_sec,
                        soft_gap_sec=soft_gap_sec,
                        max_line_chars=max_line_chars,
                        ono_max_line_chars=ono_max_line_chars,
                        enable_syntax=enable_syntax,
                        tagger=eff_tagger,
                    )
                )
            out.append(result_list[i])
            ln_s = i + 1

    if ln_s < n:
        out.extend(
            _resegment_single_line(
                result_list=result_list,
                ln_s=ln_s,
                ln_e=n,
                rl_time=rl_time,
                hard_thr_sec=hard_thr_sec,
                soft_gap_sec=soft_gap_sec,
                max_line_chars=max_line_chars,
                ono_max_line_chars=ono_max_line_chars,
                enable_syntax=enable_syntax,
                tagger=eff_tagger,
            )
        )

    return out
