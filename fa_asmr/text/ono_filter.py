# -*- coding: utf-8 -*-
"""FA-ASMR V2 — 拟声词错位处理（标记/决策分离版）

架构（两阶段）：
  ① mark_ono_candidates —— resegment 前打标记，不改数据
  ② decide_ono_deletions —— 最终行结构上决策删除

【唯一判据】is_easy_ono(surface) -> True / False，只有两种：
    易错拟声行 / 非易错拟声行
  判定顺序：
    1. 含汉字/英文/数字      -> False（不参与拟声判断）
    2. 命中黑名单词根        -> False（实词，是台词）
    3. 状声词（有可翻语义）   -> False（保留）
    4. ono_base.is_ono       -> True/False（单音素 + 词干 + 变换 + 黑名单）
  resegment / merge_short / ono_filter 全部调它，不各自写一套。

【结构判据】断裂 / 拉伸 / 内部撕裂 / 夹塞 / 坍缩 / 压扁
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

FRAME_SEC: float = 0.02

# ── 结构判据阈值（沿用旧版 5 轨实测精调）──
_GAP_THR: float = 2.5        # 断裂：与相邻发音 token 间隙（秒）
_DUR_THR: float = 3.0        # 拉伸：子句时长（秒）
_TIGHT_GAP: float = 0.2      # 紧贴三明治：与前后拟声的紧贴上限（秒）
_INNER_GAP_THR: float = 1.0  # 内部撕裂：子句内部相邻 token 的最大间隙（秒）
_COLLAPSE_SEC: float = 2.0   # 坍缩：单 token 独占时长（秒）
# 压扁（物理容量判据）：该行的显示窗口 < 物理上塞下这些内容所需的时长。
#   所需时长 = 假名数 × _MIN_KANA_SEC + 停顿点数 × _MIN_PAUSE_SEC
#   「停顿点」= 标点把假名串【分割出的段数 - 1】
#     （ん、チュッ、 切成 2 段 -> 1 个停顿点；
#       あ、い、う、 切成 3 段 -> 2 个停顿点）
# 用户案例：ん、チュッ、 显示窗口 0.16s，
#   需 4 字×0.10 + 1 停顿×0.30 = 0.7s —— 物理上塞不下，判定被压扁。
_MIN_KANA_SEC: float = 0.10    # 每个假名最少占用的时长（秒）
_MIN_PAUSE_SEC: float = 0.30   # 每个停顿点（标点分段处）最少占用的时长（秒）
_CLAUSE_SQUEEZE_KANA_SEC: float = 0.06  # 单拟声子句压扁下限（>=3 假名时每假名最少占 0.06s）
_LOW_SCORE_ABS: float = -4.8   # 声学低分绝对上限（CTC token 均值低于此值且低于基线）
_LOW_SCORE_DROP: float = 2.8   # 相对本轨非拟声实词中位分的跌落幅度
_MAX_CLAUSE_TOKENS: int = 12     # 子句 token 数上限（放宽以覆盖 じゅぶぶぶぶ / れろれろれろぉ 等长拟声）
_MAX_ONO_LINE_CHARS: int = 24    # 整行长度上限（字符）
# 易错拟声段「连接点」的时间邻近上限（秒）。
#   保留条件 = 类型相邻(N) 且 【上一句句尾 → 下一句句首】间隔 <= 此值。
#   超过说明该拟声其实悬空离台词很远（如 E 距上一句 N 达 5s+），不算连接，删。
_LINK_GAP_SEC: float = 3.0

# ── 拟声判定（用新架构）──
from fa_asmr.text.ono_base import (
    _DIGIT_RE,
    _KANJI_RE,
    _LATIN_RE,
    _has_kanji,
    is_easy_ono,
    is_ono as _is_ono_token,
)
from fa_asmr.text.ono_block_corpus import is_blocked as _is_blocked
# 子句概念已统一到 clause.py；本模块保留 is_clause_boundary 兼容入口。
import fa_asmr.text.clause as _clause
from fa_asmr.text.clause import F

# 公开导出（merge_short 等外部模块用）
is_ono_token = _is_ono_token
is_clause_boundary = _clause.is_clause_boundary





def _is_vague_pron(pron: str) -> bool:
    """该 token 的发音是否为「无明确辅音的模糊呻吟」（纯元音）。"""
    p = (pron or "").lower()
    if not p:
        return False
    return all(ch in "aiueo" for ch in p)


# ══════════════════════════════════════════════════════════════
# 阶段一【标记】resegment 前打标记，不改数据
# ══════════════════════════════════════════════════════════════

def mark_ono_candidates(
    result_list: List[Dict[str, Any]],
    alignment_results: Sequence[Dict[str, Any]],
    token_to_index_map: Dict[int, int],
    gap_threshold: float = _GAP_THR,
    dur_threshold: float = _DUR_THR,
    log_callback=None,
) -> Dict[str, Any]:
    """给可疑拟声子句打 `_ono_mark` 标记，**一个 token 都不删**。

    数据保持完整，后续 resegment / 短句合并才能切出真实的最终行结构；
    决策放到阶段三、在最终行结构上一次性做（见 decide_ono_deletions）。

    返回 {"records": [...], "scanned": N, "marked": M}。
    """
    def log(msg):
        if log_callback:
            log_callback(msg)

    if not result_list or not alignment_results:
        return {"scanned": 0, "marked": 0, "records": []}

    # flat alignment 下标 → 时间 & 声学得分
    flat_time: Dict[int, Tuple[float, float]] = {}
    flat_score: Dict[int, float] = {}
    for fi, r in enumerate(alignment_results):
        ri = token_to_index_map.get(fi)
        if ri is not None and r.get("original_start") is not None:
            flat_time[ri] = (float(r["original_start"]), float(r["original_end"]))
            sc = r.get("score")
            if sc is not None and not r.get("skipped"):
                try:
                    flat_score[ri] = float(sc)
                except (TypeError, ValueError):
                    pass

    # 重建对齐子句（换行/标点为界）—— 用全项目统一判据 is_clause_boundary
    clauses: List[List[int]] = []
    cur: List[int] = []
    for i, item in enumerate(result_list):
        if is_clause_boundary(item):
            if cur:
                clauses.append(cur)
                cur = []
            continue
        if item.get("pron"):
            cur.append(i)
    if cur:
        clauses.append(cur)

    # 把【子句结构 + 类型】存到 token 上，供 decide 阶段直接用，
    # 避免决策时再按标点重新切分重判（两处口径易打架）。
    #   _clause_head = 子句首个发音 token 的下标（同一子句内所有 token 相同）
    #   _clause_ono  = 该子句是否为易错拟声子句
    from fa_asmr.text.clause import clause_surface as _clause_surface

    for _cl in clauses:
        _surface = _clause_surface(result_list, _cl)
        _is_ono_cl = is_easy_ono(_surface)
        for _ri in _cl:
            result_list[_ri][F.CLAUSE_HEAD] = _cl[0]
            result_list[_ri][F.CLAUSE_ONO] = _is_ono_cl

    # 计算本轨非拟声实词的 CTC 声学得分中位值作为基线（无实词分时退回全部得分中位值）
    _real_scores = sorted(
        sc for ri, sc in flat_score.items()
        if not result_list[ri].get(F.CLAUSE_ONO, False)
    )
    if _real_scores:
        _base_med_score: Optional[float] = _real_scores[len(_real_scores) // 2]
    elif flat_score:
        _all_sc = sorted(flat_score.values())
        _base_med_score = _all_sc[len(_all_sc) // 2]
    else:
        _base_med_score = None
    _low_score_thr: Optional[float] = (
        min(_LOW_SCORE_ABS, _base_med_score - _LOW_SCORE_DROP)
        if _base_med_score is not None
        else None
    )

    all_pron_ri: List[int] = [ri for clause in clauses for ri in clause]
    pos_of = {ri: k for k, ri in enumerate(all_pron_ri)}

    def _crosses_newline(idx_a, idx_b):
        lo, hi = min(idx_a, idx_b), max(idx_a, idx_b)
        return any(result_list[k].get("orig") == "\n" for k in range(lo, hi))

    marked = 0
    scanned = 0
    records: List[Dict[str, Any]] = []

    for clause in clauses:
        head = clause[0]
        if result_list[head].get(F.ONO_MARK):
            continue

        # 子句级判定：走全项目统一判据 is_easy_ono
        # （含汉字/英文/数字排除 -> 黑名单拦实词 -> 状声词保留 -> ono_base 判定）
        surface = _clause_surface(result_list, clause)
        if not is_easy_ono(surface):
            continue
        # 错位拟声串都很短，长子句不判
        if len(clause) > _MAX_CLAUSE_TOKENS:
            continue

        timed = [ri for ri in clause if ri in flat_time]
        if not timed:
            continue
        scanned += 1
        st = flat_time[timed[0]][0]
        en = flat_time[timed[-1]][1]

        # 结构判据（与旧版相同）
        pk = pos_of.get(timed[0], 0)
        has_prev = (pk > 0 and all_pron_ri[pk - 1] in flat_time
                    and not _crosses_newline(all_pron_ri[pk - 1], timed[0]))
        gap_before = (st - flat_time[all_pron_ri[pk - 1]][1]) if has_prev else None
        nk = pos_of.get(timed[-1], len(all_pron_ri) - 1)
        has_next = (nk + 1 < len(all_pron_ri) and all_pron_ri[nk + 1] in flat_time)
        gap_after = (flat_time[all_pron_ri[nk + 1]][0] - en) if has_next else None

        fly_before = (gap_before is not None and gap_before > gap_threshold)
        fly_after = (gap_after is not None and gap_after > gap_threshold)
        flyaway = fly_before or fly_after
        eff_dur_thr = max(dur_threshold, 0.55 * len(timed))
        stretched = (en - st) > eff_dur_thr

        inner_gap = 0.0
        if len(timed) >= 2:
            times = [flat_time[ri] for ri in timed]
            for k in range(len(times) - 1):
                g = times[k + 1][0] - times[k][1]
                if g > inner_gap:
                    inner_gap = g
        torn = inner_gap > _INNER_GAP_THR

        prev_ono = False
        if has_prev:
            prev_ono = _is_ono_token(result_list[all_pron_ri[pk - 1]].get("orig", ""))
        next_ono = False
        if has_next:
            next_ono = _is_ono_token(result_list[all_pron_ri[nk + 1]].get("orig", ""))
        tight_sandwich = (prev_ono and next_ono
                          and gap_before is not None and gap_before < _TIGHT_GAP
                          and gap_after is not None and gap_after < _TIGHT_GAP)
        all_vague = bool(timed) and all(
            _is_vague_pron(result_list[ri].get("pron", "")) for ri in clause)

        # 声学极低分判据：几何时间正常但 CTC 根本没对上声音的硬凑拟声（跳过已波形验证的共享拟声）
        is_verified_ono = any(result_list[ri].get("_verified_ono") for ri in clause)
        cl_scores = [flat_score[ri] for ri in timed if ri in flat_score]
        mean_score = (sum(cl_scores) / len(cl_scores)) if cl_scores else None
        low_score = (
            not is_verified_ono
            and _low_score_thr is not None
            and mean_score is not None
            and mean_score < _low_score_thr
        )

        # 子句级压扁判据：>=3 假名的拟声子句被压进极窄窗口（如 ちゅぷぅ 4 字挤在 0.16s）
        surf_kana_len = sum(
            1 for ch in surface
            if ("\u3041" <= ch <= "\u309F") or ("\u30A0" <= ch <= "\u30FF") or ch in "ー～〜~"
        )
        squeezed_cl = (
            surf_kana_len >= 3
            and (en - st) < surf_kana_len * _CLAUSE_SQUEEZE_KANA_SEC
        )

        if flyaway or stretched or tight_sandwich or torn or all_vague or low_score or squeezed_cl:
            reason = []
            if flyaway:
                gb_s = f"{gap_before:.1f}" if gap_before is not None else "-"
                ga_s = f"{gap_after:.1f}" if gap_after is not None else "-"
                reason.append(f"断裂(前{gb_s}s/后{ga_s}s)")
            if stretched:
                reason.append(f"拉伸({en-st:.1f}s)")
            if tight_sandwich:
                reason.append(f"夹塞(前后拟声紧贴)")
            if torn:
                reason.append(f"内部撕裂({inner_gap:.1f}s)")
            if all_vague:
                reason.append("无明确发音(纯元音)")
            if low_score and mean_score is not None:
                reason.append(f"声学低分({mean_score:.2f})")
            if squeezed_cl:
                reason.append(f"子句压扁({en-st:.2f}s)")
            for ri in clause:
                result_list[ri][F.ONO_MARK] = True
                result_list[ri][F.ONO_REASON] = "；".join(reason)
            marked += 1
            records.append({
                "kind": "标记",
                "start": st,
                "text": surface,
                "reason": "；".join(reason),
            })
            log(f"  [拟声标记] 「{surface[:20]}」{'；'.join(reason)}")

    log(f"  ✨ 拟声标记(子句级): 扫描 {scanned} 句, 标记 {marked} 句")
    return {"scanned": scanned, "marked": marked, "records": records}


# ══════════════════════════════════════════════════════════════
# 阶段三【决策】最终行结构上决策删除
# ══════════════════════════════════════════════════════════════

def decide_ono_deletions(
    result_list: List[Dict[str, Any]],
    line_collapse_sec: float = _COLLAPSE_SEC,
    log_callback=None,
) -> Dict[str, Any]:
    """在【最终字幕结构】（resegment + merge_short 之后）上决策删除。

    规则：
      ① 行级结构异常：坍缩 / 抢时（沿用旧版）
      ② 行首易错拟声：无汉字 + 全是拟声 + 行首高危 + 非状声词 + 非语义 + 具语形
      ③ 已标记的子句（阶段一打的 `_ono_mark`）优先删除

    返回 {"dropped": N, "records": [...]}。
    """
    def log(msg):
        if log_callback:
            log_callback(msg)

    if not result_list:
        return {"dropped": 0, "records": []}

    # ── 按【最终字幕行】分组 ──
    # groups[li]      = 该行发音 token 的下标列表（用于时间/删除）
    # line_spans[li]  = 该行的完整区间 [start, end)（用于按 is_clause_boundary 切子句）
    groups: List[List[int]] = []
    line_spans: List[Tuple[int, int]] = []
    cur: List[int] = []
    seg_start = 0
    for i, it in enumerate(result_list):
        if it.get("orig") == "\n":
            groups.append(cur)
            line_spans.append((seg_start, i))
            cur = []
            seg_start = i + 1
        else:
            if it.get("pron"):
                cur.append(i)
    groups.append(cur)
    line_spans.append((seg_start, len(result_list)))

    def _to_sec(v):
        if v is None:
            return None
        if isinstance(v, (int, float)):
            return float(v)
        m = re.match(r"\[(\d+):(\d+)[.:](\d+)\]", str(v))
        if m:
            return int(m.group(1)) * 60 + int(m.group(2)) + int(m.group(3)) / 100.0
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    def _tok_time(i: int):
        s = _to_sec(result_list[i].get("start"))
        e = _to_sec(result_list[i].get("end"))
        if s is not None and e is not None:
            return (s, e)
        sv = result_list[i].get(F.ONO_SAVED)
        if sv:
            s2 = _to_sec(sv[0])
            e2 = _to_sec(sv[1])
            if s2 is not None and e2 is not None:
                return (s2, e2)
        return None

    def _times(g: List[int]):
        return [t for t in (_tok_time(i) for i in g) if t]

    def _is_easy_ono(li: int) -> bool:
        """第 li 行是否为【易错拟声行】—— 行内每个子句都是易错拟声子句才算。

        字幕行只有两种：① 易错拟声行（本函数 True）② 剩余的行（False）。
        含台词、含黑名单实词、无发音内容的行，都归②。

        **直接用阶段一存下的子句类型**（`_clause_ono`），不重新切分重判 ——
        子句划分与类型判定在 mark_ono_candidates 已按 is_clause_boundary 做过一次，
        这里再切一遍只会让两处口径打架。
        """
        if li < 0 or li >= len(groups):
            return False
        s, e = line_spans[li]
        seen = False
        for i in range(s, e):
            it = result_list[i]
            if it.get(F.ONO_DROPPED) or not it.get("pron"):
                continue
            if not it.get(F.CLAUSE_ONO, False):
                return False
            seen = True
        return seen

    def _line_need_sec(li: int) -> Optional[float]:
        """该行【物理上塞下这些内容】所需的最短时长（秒）。

        物理容量判据：
          所需时长 = 假名数 × _MIN_KANA_SEC + 停顿点数 × _MIN_PAUSE_SEC

        「停顿点」= 该行被标点【分割出的段数 - 1】。
        即：标点把假名串切成几段，段与段之间就有一个停顿（CTC blank）。

          ん、チュッ、      -> 切成 2 段（ん | チュッ）-> 1 个停顿点
          あ、い、う、      -> 切成 3 段（あ | い | う）-> 2 个停顿点
          はぁ、           -> 切成 1 段（标点在行尾，后面没有内容）-> 0 个停顿点

        每个停顿点至少要占 _MIN_PAUSE_SEC 的时长，否则两侧发音会被挤没。
        """
        g = groups[li]
        if not g:
            return None
        lo, hi = min(g), max(g)

        # 假名/汉字等可见字符（发音内容）
        kana = 0
        for i in g:
            o = result_list[i].get("orig", "")
            kana += len(o) if o else 0
        need = kana * _MIN_KANA_SEC

        # 停顿点 = 标点把内容切成的【段数 - 1】
        # 扫描整行（含非发音项），数「发音 token 段」的个数
        segs = 0
        in_seg = False
        for j in range(lo, hi + 1):
            it = result_list[j]
            if it.get("pron"):
                if not in_seg:
                    segs += 1
                    in_seg = True
            elif _clause.is_punct_symbol(it):
                # 标点 -> 断开当前段（换行由 is_punct_symbol 内部排除，
                # 它在此属行界而非停顿点）
                in_seg = False
        pauses = max(0, segs - 1)
        need += pauses * _MIN_PAUSE_SEC
        return need

    def _is_squeezed_ono(li: int) -> bool:
        """本行是否【被压扁】—— 窗口塞不下它的内容。

        判据（两条同时满足）：
          1. 本行是易错拟声行；
          2. 本行的显示窗口 < 物理所需时长（假名 × _MIN_KANA_SEC
             + 停顿点 × _MIN_PAUSE_SEC）—— 内容塞不下，必然错位。

        用户案例：ん、チュッ、 窗口 0.16s，
          需 4 字×0.10 + 1 停顿×0.30 = 0.70s —— 塞不下。
        """
        g = groups[li]
        if not g or not _is_easy_ono(li):
            return False
        ts = _times(g)
        if not ts:
            return False
        window = max(e for _, e in ts) - min(s for s, _ in ts)
        need = _line_need_sec(li)
        if need is None or need <= 0:
            return False
        return window < need

    def _ono_segments():
        """切出【夹在两段「剩余的行」之间的连续易错拟声行段】。

        字幕行只有两种：
          ① 易错拟声行 —— 由易错拟声子句组成（_is_easy_ono 为 True）
          ② 剩余的行   —— 其余全部（含台词行、非拟声行、无发音内容的行）

        返回 [(lo, hi), ...]：段内每行都是①，段的紧邻前行、后行都是②
        （行首/行尾也算②的边界）。

          ② 剩余行 | [① ① ①] | ② 剩余行
        """
        segs = []
        li = 0
        while li < len(groups):
            if not _is_easy_ono(li):
                li += 1
                continue
            lo = li
            hi = li
            while hi + 1 < len(groups) and _is_easy_ono(hi + 1):
                hi += 1
            segs.append((lo, hi))
            li = hi + 1
        return segs

    dropped = 0
    records: List[Dict[str, Any]] = []

    def _drop(ri):
        # 删除原因由返回值的 records[].reason 记录；不在 item 上挂冗余字段。
        nonlocal dropped
        it = result_list[ri]
        if "start" in it and F.ONO_SAVED not in it:
            it[F.ONO_SAVED] = (it.get("start"), it.get("end"))
        it.pop("start", None)
        it.pop("end", None)
        if not it.get(F.ONO_DROPPED):
            it[F.ONO_DROPPED] = True
            dropped += 1

    def _is_punct(idx):
        return _clause.is_punct_symbol(result_list[idx])

    def _touches_dropped(idx):
        for d in (-1, +1):
            j = idx + d
            while 0 <= j < len(result_list):
                o = result_list[j].get("orig", "")
                if o == "\n":
                    return True
                if result_list[j].get("pron"):
                    if result_list[j].get(F.ONO_DROPPED):
                        return True
                    break
                j += d
            else:
                return True
        return False

    def _cascade_punct(clause_ris):
        lo, hi = min(clause_ris), max(clause_ris)
        for j in range(lo - 1, max(-1, lo - 8), -1):
            if j < 0 or not _is_punct(j):
                break
            if _touches_dropped(j):
                _drop(j)
            else:
                break
        for j in range(hi + 1, min(len(result_list), hi + 8)):
            if j >= len(result_list) or not _is_punct(j):
                break
            if _touches_dropped(j):
                _drop(j)
            else:
                break

    def _drop_group(g: List[int], reason: str):
        nonlocal dropped
        alive = [i for i in g if not result_list[i].get(F.ONO_DROPPED)
                 and (result_list[i].get(F.CLAUSE_ONO, False)
                      or _is_ono_token(result_list[i].get("orig", "")))]
        if not alive:
            return
        surface = "".join(result_list[i].get("orig", "") for i in alive)
        # 整块黑名单兜底：token 拆成单字后逐个看都像拟声，整块才是实词
        if _is_blocked(surface):
            return
        ts = _times(g)
        for i in alive:
            _drop(i)
        _cascade_punct(alive)
        records.append({
            "kind": "决策",
            "start": ts[0][0] if ts else None,
            "text": surface,
            "reason": reason,
        })
        log(f"  [拟声删除·决策] 「{surface[:26]}」{reason}")

    # 第一优先：阶段一标记过的子句 —— **仅限最终字幕行首（及纯拟声行严重拉伸/撕裂）**
    #
    # 阶段一是【子句级、不限位置】判定，行中/行尾的子句也会被标记。
    # 在混合行（含真实台词）中，行中/行尾拟声不直接破坏台词出场时机、为字幕完整度保留不动；
    # 真正破坏观感的是【行首连续多个坏拟声】（例如「ジュるる…れろれろ…ぐぽ♡ 奥舐めながらぁ…」），
    # 只删第一个会把后续坏拟声留成新行首、导致真台词提前数秒出场。
    #
    # 因此按行类型精确区分：
    #   · 纯易错拟声行 -> 行首有 _ono_mark，或行内任意子句存在严重拉伸/内部撕裂，直接**整行删除**；
    #   · 混合行       -> 从行首第一个发音子句起，**连续剥离所有已标 _ono_mark 的易错拟声子句**，
    #                     一旦遇到未标记的正常拟声或实词立即停止（绝不误伤未标记的正常拟声，
    #                     也绝不动行中/行尾拟声）。
    def _is_severe_marked(ri: int) -> bool:
        it_m = result_list[ri]
        if not it_m.get(F.ONO_MARK) or it_m.get(F.ONO_DROPPED):
            return False
        rsn = str(it_m.get(F.ONO_REASON, "") or "")
        return ("拉伸" in rsn) or ("内部撕裂" in rsn)

    def _split_line_pron_clauses(li: int) -> List[List[int]]:
        """将第 li 行的发音 token 按子句边界切分为连续子句列表。"""
        s_ln, e_ln = line_spans[li]
        cls_list: List[List[int]] = []
        cur_cl: List[int] = []
        for idx_r in range(s_ln, e_ln):
            it_r = result_list[idx_r]
            if _clause.is_clause_boundary(it_r):
                if cur_cl:
                    cls_list.append(cur_cl)
                    cur_cl = []
                continue
            if it_r.get("pron") and not it_r.get(F.ONO_DROPPED):
                cur_cl.append(idx_r)
        if cur_cl:
            cls_list.append(cur_cl)
        return cls_list

    def _drop_marked_head_clause(cl_ris: List[int]) -> None:
        if not cl_ris:
            return
        lo_c, hi_c = cl_ris[0], cl_ris[-1]
        surface = "".join(result_list[r].get("orig", "") for r in cl_ris)
        if _is_blocked(surface):
            return
        ts = _times(cl_ris)
        for r in cl_ris:
            _drop(r)
        # 顺带清理该子句内部与紧随尾部附着的延音符/独立浊点/无读音促音，防止残留孤立「～」「゛」
        for j in range(lo_c, hi_c + 1):
            it_j = result_list[j]
            if not it_j.get(F.ONO_DROPPED) and not it_j.get("pron"):
                if _clause.is_prolong_mark(it_j) or _clause.is_voicing_mark(it_j) or it_j.get("orig") in ("っ", "ッ"):
                    _drop(j)
        j_tail = hi_c + 1
        while j_tail < len(result_list):
            it_t = result_list[j_tail]
            if it_t.get("orig") == "\n" or it_t.get("pron"):
                break
            if _clause.is_prolong_mark(it_t) or _clause.is_voicing_mark(it_t) or it_t.get("orig") in ("っ", "ッ"):
                _drop(j_tail)
                j_tail += 1
            else:
                break
        _cascade_punct(cl_ris)
        records.append({
            "kind": "决策",
            "start": ts[0][0] if ts else None,
            "text": surface,
            "reason": "混合行行首异常拟声(剥离)",
        })
        log(f"  [拟声删除·决策] 「{surface[:26]}」混合行行首异常拟声(剥离)")

    for _li, _g in enumerate(groups):
        if not _g:
            continue
        _line_clauses = _split_line_pron_clauses(_li)
        if not _line_clauses:
            continue
        if _is_easy_ono(_li):
            _head_marked = any(result_list[r].get(F.ONO_MARK) for r in _line_clauses[0])
            if _head_marked:
                _drop_group(_g, "纯拟声行首异常(整行删)")
            elif any(_is_severe_marked(r) for r in _g):
                _drop_group(_g, "纯拟声含拉伸/撕裂(整行删)")
        else:
            # 混合行：仅从行首起连续剥离已被阶段一标记的坏拟声子句，遇未标记项或实词立刻停手
            for _cl in _line_clauses:
                if all(
                    result_list[r].get(F.ONO_MARK)
                    and result_list[r].get(F.CLAUSE_ONO, False)
                    and not result_list[r].get(F.ONO_DROPPED)
                    for r in _cl
                ):
                    _drop_marked_head_clause(_cl)
                else:
                    break

    # 第二优先：行级结构异常
    #
    # ① 压扁段：夹在两个语义行之间的一整段连续拟声行，段内只要有【任一行】
    #    被压扁（窗口塞不下它的内容），说明这段时间轴整体错乱 —— 整段拟声行
    #    都不可信，全部删除。
    #      语义行 | [拟声A 拟声B 拟声C] | 语义行
    #                        ^被压扁          -> A B C 全删
    # ② 坍缩：单行内某 token 独占超长 -> 删该行及其后连续拟声行
    _seg_handled = set()
    for (lo, hi) in _ono_segments():
        squeezed_at = [j for j in range(lo, hi + 1) if _is_squeezed_ono(j)]
        if not squeezed_at:
            continue
        for j in range(lo, hi + 1):
            _drop_group(groups[j],
                        "压扁段(段内被压扁)" if j in squeezed_at else "压扁段连带")
            _seg_handled.add(j)

    for li, g in enumerate(groups):
        if li in _seg_handled:
            continue
        if not g or not _is_easy_ono(li):
            continue
        ts = _times(g)
        if not any((e - s) > line_collapse_sec for s, e in ts):
            continue
        _drop_group(g, "含坍缩token")
        for j in range(li + 1, len(groups)):
            ng = groups[j]
            if not ng:
                continue
            if not _is_easy_ono(j):
                break
            _drop_group(ng, "坍缩段连带")

    # 第三优先：连续易错拟声行段 [头段 / 尾段 / 中段] 连接点保留
    #
    # 只在【预生产的字幕行】上判定，不回到台本行 —— 行类型由该行原始发音构成决定：
    #   E 行 = 该行所有发音子句都是易错拟声子句（`_clause_ono` 全 True）
    #   N 行 = 其余全部（含台词、含实词、含清晰发音拟声、混排行）
    #
    # 规则：一段连续 E 行，只保留「与非易错行直接相邻」的行 ——
    #
    #   ① 中段（E 左右都有 N）：N | E E E E E | N  ->  N | E       E | N
    #      保留首尾各 1 行，中间全删。
    #   ② 头段（轨道开始处就是 E，右边接 N）：只有尾端 1 行能连上 N，前面全删。
    #   ③ 尾段（E 一直延伸到轨道结束，左边接 N）：只有首端 1 行能连上 N，后面全删。
    #   ④ 全弧（整轨都是 E、两侧都没有 N）：没有任何连接点，整弧删除。
    #
    # 这样既保住「台词行旁边那一声呻吟」的衔接感，又不留下悬在半空、
    # 离前后台词十几秒远的孤立拟声。
    def _survives(li: int) -> bool:
        g = groups[li]
        if not g:
            return False
        return any(not result_list[i].get(F.ONO_DROPPED) for i in g)

    def _line_span_time(li: int) -> Optional[Tuple[float, float]]:
        """该行存活发音内容的 [最早 start, 最晚 end]。无内容则 None。"""
        alive = [i for i in groups[li] if not result_list[i].get(F.ONO_DROPPED)]
        ts = _times(alive)
        if not ts:
            return None
        return (min(s for s, _ in ts), max(e for _, e in ts))

    def _neighbor_content(li: int, step: int) -> Optional[int]:
        """沿 step(-1 左 / +1 右) 找第一个【有存活发音内容】的行。

        跳过空行（无发音内容的行）—— 空行不能充当连接点，
        否则「E 空 E 空 E」里每个 E 都会被误判为「紧邻 N」而全部保留。
        """
        p = li + step
        while 0 <= p < len(groups):
            if _survives(p):
                return p
            p += step
        return None

    _li = 0
    while _li < len(groups):
        if not (_is_easy_ono(_li) and _survives(_li)):
            _li += 1
            continue
        lo = _li
        hi = _li
        while hi + 1 < len(groups) and _is_easy_ono(hi + 1) and _survives(hi + 1):
            hi += 1
        p = _neighbor_content(lo, -1)
        q = _neighbor_content(hi, 1)
        # 连接点必须【类型相邻】且【时间邻近】：
        #   按「上一句句尾 → 下一句句首」算真实间隔，> _LINK_GAP_SEC 视为悬空，不算连接。
        #   N 在前 E 在后：gap = E.start - N.end
        #   E 在前 N 在后：gap = N.start - E.end
        def _linked(n_li: int, e_li: int) -> bool:
            if n_li is None or _is_easy_ono(n_li):
                return False
            tn = _line_span_time(n_li)
            te = _line_span_time(e_li)
            if tn is None or te is None:
                return False
            if n_li < e_li:                     # N 在前
                gap = te[0] - tn[1]
            else:                               # N 在后
                gap = tn[0] - te[1]
            return gap <= _LINK_GAP_SEC

        has_prev_n = _linked(p, lo) if p is not None else False
        has_next_n = _linked(q, hi) if q is not None else False
        if not has_prev_n and not has_next_n:
            for j in range(lo, hi + 1):
                _drop_group(groups[j], "易错拟声段无连接点(整段删)")
        else:
            for j in range(lo, hi + 1):
                if (j == hi and has_next_n) or (j == lo and has_prev_n):
                    continue                      # 与 N 类型相邻且时间邻近，保留
                _drop_group(groups[j], "易错拟声段中间行(无连接)")
        _li = hi + 1

    if dropped:
        log(f"  ✨ 拟声决策删除: 共删 {dropped} token")
    return {"dropped": dropped, "records": records}
