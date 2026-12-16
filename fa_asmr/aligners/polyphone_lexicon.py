# -*- coding: utf-8 -*-
"""FA-ASMR Step 4 — 高频口语/ASMR 多音字并行读音词表与分支构建器。

设计原则
--------
1. 仅收录在真实日语 ASMR 语料中高频出现、且文本语境本身无法 100% 确定（需由音频声学证据择优）
   的多音字/词（如 私: わたし/あたし、方: ほう/かた、擦る: す/こす、止めて: と/や、
   出そう: で/だ、何: なに/なん、中: なか/ちゅう、良い: よ/い、本当: ほんと/ほんとう 等）。
2. 带上下文守卫（如 擦 仅在接 る/っ/て/た/り/れ/ら 时、出 仅在接 そ 时、止 仅在接 め 时、
   良 仅在接 い 时触发），避免在无歧义复合词中误建分支。
3. 用户通过 ``--ruby-map`` 显式覆写过的词条默认视为权威指定，不再附加备选分支。
4. 对「备选音素数更短」的分支施加 ``shorter_alt_guard``（按去重连续音素数差计），
   防止低音量耳语/气声段中较短分支靠 ``<blank>`` 偷跑。
"""
from __future__ import annotations

import re
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from fa_asmr.aligners.align_utils import _canonicalize_line_tokens
from fa_asmr.text.clause import F

# ── 规则定义 ─────────────────────────────────────────────────────────────
# 每条规则:
#   kanji_surface -> list of dict:
#     readings: tuple of (canonical_group_readings, alt_kana)
#       - 当主注音（归一化 ー/う 后）落入某组时，给出另一组作为备选读音
#     next_chars: Optional[str] — 若非 None，要求紧随该词后的下一个表层字属于该字符集
#     base_penalty: float — 进入备选分支的基础先验代价（平手/模糊时优先保留主读音）

_PROLONG_NORM_RE = re.compile(r"[ー～〜~]+")


def _norm_kana(s: str) -> str:
    """将片假名转为平假名并去除空白，便于匹配主读音。"""
    out = []
    for ch in (s or "").strip():
        cp = ord(ch)
        if 0x30A1 <= cp <= 0x30F6:
            out.append(chr(cp - 0x60))
        elif not ch.isspace():
            out.append(ch)
    return "".join(out)


def _collapsed_run_len(ids: Sequence[int]) -> int:
    """计算音素 ID 序列合并相邻重复后的有效长度（避免 hooooo 被当成 6 个音素）。"""
    if not ids:
        return 0
    cnt = 1
    prev = int(ids[0])
    for x in ids[1:]:
        xi = int(x)
        if xi != prev:
            cnt += 1
            prev = xi
    return cnt


# 每个条目:
#   (kanji, next_chars_or_None, group_a_set, alt_a_kana, group_b_set, alt_b_kana, base_penalty)
# 当主读音 ∈ group_a_set -> 备选 = alt_b_kana；
# 当主读音 ∈ group_b_set -> 备选 = alt_a_kana。
POLYPHONE_RULES: Tuple[Tuple[str, Optional[str], FrozenSet[str], str, FrozenSet[str], str, float], ...] = (
    # 第一人称：声优人设决定，文本无法分辨
    ("私", None, frozenset(("わたし",)), "わたし", frozenset(("あたし",)), "あたし", 0.60),
    # 方向/人称/做法：触り方 / あの方 / 気持ちいい方
    ("方", None, frozenset(("ほー", "ほう", "ほお")), "ほう", frozenset(("かた",)), "かた", 0.50),
    # 疑问词：何…？ / 何も / 何か
    ("何", None, frozenset(("なに",)), "なに", frozenset(("なん",)), "なん", 0.50),
    # 注意：「中 なか/ちゅう」已移除 —— 实测 v9e10 在耳语里会把「な」误判为「ちゅ」
    # （RJ01727329「お耳の中で」「皮の中に」实听均为 なか，但模型 ちゅう 得分高出 +6.6~+6.9），
    # 声学证据不可信，交由注音词表 + 人工审校处理。
    # 擦る/擦って：UniDic 在 ASMR 语境极易把 こすって 误标为 すって
    ("擦", "るってたりれら", frozenset(("す",)), "す", frozenset(("こす",)), "こす", 0.35),
    # 出そう：でそー（快出来）vs だそー（要射出来）
    ("出", "そ", frozenset(("で",)), "で", frozenset(("だ",)), "だ", 0.40),
    # 良い：よい vs いい
    ("良", "い", frozenset(("よ",)), "よ", frozenset(("い",)), "い", 0.45),
    # 止めて/止める：とめて vs やめて（ASMR 极高频歧义）
    ("止", "め", frozenset(("と",)), "と", frozenset(("や",)), "や", 0.45),
    # 開く/開いて：あく/あいて vs ひらく/ひらいて
    ("開", "くいけか", frozenset(("あ",)), "あ", frozenset(("ひら",)), "ひら", 0.45),
    # 言う/言って：いう/いって vs 口语 ゆう/ゆって
    ("言", "うっわえ", frozenset(("い",)), "い", frozenset(("ゆ",)), "ゆ", 0.60),
    # 行く/行こう：いく vs ゆく
    ("行", "くこけか", frozenset(("い",)), "い", frozenset(("ゆ",)), "ゆ", 0.70),
    # 嫌だ/嫌っ/嫌な：いやだ vs やだ
    ("嫌", "だっなで", frozenset(("いや",)), "いや", frozenset(("や",)), "や", 0.50),
    # 本当：ほんと vs ほんとう
    ("本当", None, frozenset(("ほんと",)), "ほんと", frozenset(("ほんとー", "ほんとう", "ほんとお")), "ほんとう", 0.40),
    # 貴方/貴女：あなた vs あんた
    ("貴方", None, frozenset(("あなた",)), "あなた", frozenset(("あんた",)), "あんた", 0.60),
    ("貴女", None, frozenset(("あなた",)), "あなた", frozenset(("あんた",)), "あんた", 0.60),
    # 明日：あす vs あした
    ("明日", None, frozenset(("あす",)), "あす", frozenset(("あした",)), "あした", 0.40),
    # 間：あいだ vs ま
    ("間", None, frozenset(("あいだ",)), "あいだ", frozenset(("ま",)), "ま", 0.60),
    # 身体：からだ vs しんたい
    ("身体", None, frozenset(("からだ",)), "からだ", frozenset(("しんたい",)), "しんたい", 0.70),
    # 触れる：ふれる vs さわれる
    ("触", "れ", frozenset(("さわ",)), "さわ", frozenset(("ふ",)), "ふ", 0.50),
    # 臭い：くさい vs におい
    ("臭", "い", frozenset(("くさ",)), "くさ", frozenset(("にお",)), "にお", 0.60),
    # 辛い：つらい vs からい
    ("辛", "い", frozenset(("つら",)), "つら", frozenset(("から",)), "から", 0.60),
)

_RULES_BY_KANJI: Dict[str, List[Tuple[Optional[str], Any, str, Any, str, float]]] = {}
for _k, _nxt, _ga, _aa, _gb, _ab, _pen in POLYPHONE_RULES:
    _RULES_BY_KANJI.setdefault(_k, []).append((_nxt, _ga, _aa, _gb, _ab, _pen))

_ALT_KANA_PRON_CACHE: Dict[str, List[str]] = {}


def _kana_to_pron_tokens(kana: str, hn_mod: Any) -> List[str]:
    """用 haruraw2norm 将备选假名转为罗马音 token 列表（带缓存）。"""
    cached = _ALT_KANA_PRON_CACHE.get(kana)
    if cached is not None:
        return list(cached)
    res = hn_mod.process_haruhi_line(kana, "jaen", 0, 1)
    prons = [str(x["pron"]) for x in res if x.get("pron")]
    _ALT_KANA_PRON_CACHE[kana] = prons
    return list(prons)


def lookup_polyphone_alt(
    surface: str,
    primary_kana: str,
    next_char: str = "",
) -> Optional[Tuple[str, float]]:
    """查询某汉字块是否存在合规备选读音，返回 (alt_kana, base_penalty) 或 None。"""
    rules = _RULES_BY_KANJI.get(surface)
    if not rules:
        return None
    pk = _norm_kana(primary_kana)
    if not pk:
        return None
    for nxt_allowed, ga, aa, gb, ab, pen in rules:
        if nxt_allowed is not None:
            if not next_char or next_char not in nxt_allowed:
                continue
        if pk in ga:
            return ab, float(pen)
        if pk in gb:
            return aa, float(pen)
    return None


def _collect_overridden_keys(
    ruby_map: Optional[Dict[str, Any]],
    script_path: Optional[str],
) -> Tuple[Set[str], Dict[int, Set[str]]]:
    """从规范化后的 ruby_map 提取全局与按行覆写过的表层汉字集合。"""
    if not isinstance(ruby_map, dict):
        return set(), {}
    global_ov: Set[str] = set()
    by_line_ov: Dict[int, Set[str]] = {}

    g = ruby_map.get("global")
    if isinstance(g, dict):
        global_ov.update(str(k) for k in g.keys())

    bf = ruby_map.get("by_file")
    if isinstance(bf, dict) and script_path:
        import os
        base = os.path.basename(script_path)
        stem = os.path.splitext(base)[0]
        for fk, fval in bf.items():
            if not isinstance(fval, dict):
                continue
            fks = str(fk)
            if fks in (base, stem) or (fks and fks in stem):
                fg = fval.get("global")
                if isinstance(fg, dict):
                    global_ov.update(str(k) for k in fg.keys())
                bl = fval.get("by_line")
                if isinstance(bl, dict):
                    for lno_k, ldict in bl.items():
                        try:
                            lno_i = int(lno_k)
                        except (TypeError, ValueError):
                            continue
                        if isinstance(ldict, dict):
                            by_line_ov.setdefault(lno_i, set()).update(str(k) for k in ldict.keys())
    return global_ov, by_line_ov


def extract_clause_alt_prons(
    result_list: Sequence[Dict[str, Any]],
    token_to_index_map: Dict[int, int],
    alignment_tokens: Sequence[Sequence[str]],
    hn_mod: Any,
    *,
    src_line_nos_by_rl: Optional[Sequence[int]] = None,
    ruby_map: Optional[Dict[str, Any]] = None,
    script_path: Optional[str] = None,
) -> List[List[Dict[str, Any]]]:
    """从 result_list 中提取各子句内多音字块的备选读音（子句内原始 token 坐标）。

    返回长度与 ``alignment_tokens`` 相同的列表 ``clause_alt_prons``，
    每个元素是该子句的备选分支字典列表：
      ``{"tok_start", "tok_end", "alt_tokens", "penalty", "surface", "primary", "alt"}``
    """
    n_clauses = len(alignment_tokens)
    out: List[List[Dict[str, Any]]] = [[] for _ in range(n_clauses)]
    if n_clauses == 0 or not result_list or not token_to_index_map:
        return out

    global_ov, by_line_ov = _collect_overridden_keys(ruby_map, script_path)

    # 建立 result_list 下标 -> (clause_idx, tok_idx_in_clause) 的反查表
    rl_to_clause_tok: Dict[int, Tuple[int, int]] = {}
    flat_cursor = 0
    for ci, cl_toks in enumerate(alignment_tokens):
        for ti in range(len(cl_toks)):
            rl_idx = token_to_index_map.get(flat_cursor)
            if rl_idx is not None:
                rl_to_clause_tok[rl_idx] = (ci, ti)
            flat_cursor += 1

    n_rl = len(result_list)
    i = 0
    while i < n_rl:
        item = result_list[i]
        # 只检查 {漢字|かな} 注音块首项（type == 2 且非占位符）
        if item.get("type") != 2 or item.get(F.RUBY_PLACEHOLDER):
            i += 1
            continue
        surface = str(item.get("orig", "") or "")
        # 剥离附在末尾的延音符用于查表（带延音时主注音也含延音，避免误改延音词）
        if not surface or surface not in _RULES_BY_KANJI:
            i += 1
            continue

        # 收集该注音块的全部占位符（紧邻的 _ruby_placeholder 项）
        j = i + 1
        while j < n_rl and result_list[j].get(F.RUBY_PLACEHOLDER):
            j += 1

        # 检查用户显式 --ruby-map 覆写
        if surface in global_ov:
            i = j
            continue
        if src_line_nos_by_rl is not None and i < len(src_line_nos_by_rl):
            lno = int(src_line_nos_by_rl[i])
            if surface in by_line_ov.get(lno, ()):
                i = j
                continue

        # 组装主读音假名
        primary_kana = "".join(str(result_list[k].get("ruby", "") or "") for k in range(i, j))
        # 查找紧跟在该块之后的第一个可见字符（用于上下文守卫）
        next_char = ""
        k_nxt = j
        while k_nxt < n_rl:
            orig_nxt = str(result_list[k_nxt].get("orig", "") or "")
            if orig_nxt == "\n":
                break
            if orig_nxt:
                next_char = orig_nxt[0]
                break
            k_nxt += 1

        hit = lookup_polyphone_alt(surface, primary_kana, next_char)
        if hit is None:
            i = j
            continue

        alt_kana, base_pen = hit
        # 验证该注音块的所有发音项落在同一个子句内且下标连续
        locs = [rl_to_clause_tok[k] for k in range(i, j) if k in rl_to_clause_tok]
        if not locs:
            i = j
            continue
        ci_set = {c for c, _ in locs}
        if len(ci_set) != 1:
            i = j
            continue
        ci = locs[0][0]
        t_indices = [t for _, t in locs]
        t_st, t_en = min(t_indices), max(t_indices) + 1
        if t_en - t_st != len(t_indices):
            i = j
            continue

        alt_tokens = _kana_to_pron_tokens(alt_kana, hn_mod)
        if not alt_tokens:
            i = j
            continue

        pk_norm = _norm_kana(primary_kana)
        # 特殊修复：「方」主注音为 ほー 时，haruraw2norm 会把 ー 展开成 6 音素 hooooo（强制 10 帧），
        # 导致语速稍快的真实「ほう」被 4 音素「かた」误压；同时挂一条无惩罚的紧凑「ほ」[h,o] 音系别名分支
        # 与高门槛「かた」(penalty=6.0) 同台竞争，实测可 100% 区分真实 ほう 与 かた。
        if surface == "方" and pk_norm == "ほー" and alt_kana == "かた":
            ho_tokens = _kana_to_pron_tokens("ほ", hn_mod)
            if ho_tokens:
                out[ci].append({
                    "tok_start": int(t_st),
                    "tok_end": int(t_en),
                    "alt_tokens": ho_tokens,
                    "penalty": 0.0,
                    "surface": surface,
                    "primary": pk_norm,
                    "alt": "ほ",
                    "is_alias": True,
                })
            base_pen = 6.0

        out[ci].append({
            "tok_start": int(t_st),
            "tok_end": int(t_en),
            "alt_tokens": alt_tokens,
            "penalty": float(base_pen),
            "surface": surface,
            "primary": pk_norm,
            "alt": alt_kana,
        })
        i = j

    return out


def build_flat_alt_branches(
    lines_info: Sequence[Dict[str, Any]],
    targets: Sequence[Sequence[int]],
    clause_alt_prons: Optional[Sequence[Sequence[Dict[str, Any]]]],
    tokenizer: Any,
    blank: int = 0,
    *,
    sub_indices: Optional[Sequence[int]] = None,
    shorter_alt_guard: float = 1.50,
) -> List[Dict[str, Any]]:
    """将子句级备选读音映射为全局展平音素坐标下的 ``alt_branches`` 列表。

    ``lines_info[li]`` 必须包含 ``orig_idx`` 与 ``token_id_ranges``（由 ``_canonicalize_line_tokens`` 产出）。
    ``sub_indices`` 为 Mode 2/3 子集对齐时各行对应的原始全局子句下标；单人模式传 ``None``（等价于 ``0..N-1``）。
    """
    if not clause_alt_prons or not targets:
        return []

    flat_branches: List[Dict[str, Any]] = []
    flat_offset = 0
    for li, line_ids in enumerate(targets):
        line_len = len(line_ids)
        src_ci = int(sub_indices[li]) if sub_indices is not None else li
        cl_alts = clause_alt_prons[src_ci] if (0 <= src_ci < len(clause_alt_prons)) else ()
        if cl_alts and li < len(lines_info):
            info = lines_info[li]
            orig_idx = info.get("orig_idx", ())
            id_ranges = info.get("token_id_ranges", ())
            # raw_tok_idx -> (id_st, id_en) within this line
            raw_to_id: Dict[int, Tuple[int, int]] = {}
            for k_c, r_idx in enumerate(orig_idx):
                if k_c < len(id_ranges):
                    raw_to_id[int(r_idx)] = (int(id_ranges[k_c][0]), int(id_ranges[k_c][1]))

            used_intervals: List[Tuple[int, int]] = []
            for br in cl_alts:
                r_st = int(br["tok_start"])
                r_en = int(br["tok_end"])
                spans = [raw_to_id[r] for r in range(r_st, r_en) if r in raw_to_id]
                if not spans:
                    continue
                id_st = min(a for a, _ in spans)
                id_en = max(b for _, b in spans)
                if id_en <= id_st or id_st < 0 or id_en > line_len:
                    continue
                # 同一精确区间允许挂载最多 2 条并行备选（如 ほー 的 ほ 别名 + かた），禁止部分重叠区间
                span_pair = (id_st, id_en)
                if any(
                    (u_st, u_en) != span_pair and min(id_en, u_en) > max(id_st, u_st)
                    for u_st, u_en in used_intervals
                ):
                    continue

                _, alt_ids, _, _ = _canonicalize_line_tokens(
                    list(br["alt_tokens"]), tokenizer, blank, fold_subclause_ii=False
                )
                if not alt_ids:
                    continue
                prim_ids = list(line_ids[id_st:id_en])
                if list(alt_ids) == prim_ids:
                    continue

                is_alias = bool(br.get("is_alias", False))
                # 较短备选分支防耳语 blank 偷跑守卫（音系别名如 ほー→ほ 旨在消除 ー 膨胀，不加 guard）
                if is_alias:
                    eff_pen = float(br.get("penalty", 0.0))
                else:
                    prim_rlen = _collapsed_run_len(prim_ids)
                    alt_rlen = _collapsed_run_len(alt_ids)
                    short_diff = max(0, prim_rlen - alt_rlen)
                    eff_pen = float(br.get("penalty", 0.50)) + float(short_diff) * float(shorter_alt_guard)

                if span_pair not in used_intervals:
                    used_intervals.append(span_pair)
                flat_branches.append({
                    "tok_start": int(flat_offset + id_st),
                    "tok_end": int(flat_offset + id_en),
                    "alt_ids": [int(x) for x in alt_ids],
                    "penalty": float(eff_pen),
                    "clause_idx": int(src_ci),
                    "local_line_idx": int(li),
                    "surface": str(br.get("surface", "")),
                    "primary": str(br.get("primary", "")),
                    "alt": str(br.get("alt", "")),
                    "is_alias": is_alias,
                })
        flat_offset += line_len

    return flat_branches
