# -*- coding: utf-8 -*-
"""日语语法边界分析（基于 UniDic / fugashi 形态素与文节结构）。

职责：
1. 纯函数式分析一行日文台本中每个安全切点的「语法可切分度 (syntax_score)」：
   - 强句界（句末标点 / 终助词 / 无标点谓语终止后开启新句）：+0.95 ~ +1.25
   - 强从句界（接续助词 けど/から/ので/たら/なら/ば/し/ながら/て/ても/ずに、接续词前、开引号前）：+0.70 ~ +0.85
   - 主题/呼唤界（系助詞 は/も、感动词、一般逗号/省略号）：+0.35 ~ +0.65
   - 弱黏着保护（格助詞 に/を/が/へ/と 紧接其直接谓语，如「沈黙に、包まれていたい」）：-0.35 ~ -0.80
   - 强黏着禁止（文节内部、助詞/助動詞/接尾辞/非自立补助动词前、连体修饰+名词、の+名词、接頭辞后）：-9.0
2. 将字符级语法边界精确映射回 ``result_list`` 的原子组索引，严格保障：
   - 绝不劈开 ``{漢字|かな}`` 注音块（`_ruby_placeholder` 归属前一个可见原子）；
   - 绝不劈开连续标点团块；
   - 绝不切在开引号/开括号之后或 `F.NO_CLAUSE_CUT` 顿号桥接处。
3. 当 ``fugashi`` 不可用时自动平滑降级为纯标点层级评分，零异常。
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import fa_asmr.text.clause as clause
from fa_asmr.text.clause import F

logger = logging.getLogger(__name__)

_TAGGER_UNSET = object()
_DEFAULT_TAGGER: Any = _TAGGER_UNSET

_STRONG_END_CHARS = frozenset("。！？!?")
_EXPRESSIVE_END_CHARS = frozenset("♡♥♪☆★")
_CLOSE_BRACKET_CHARS = frozenset("」』）)]】》〉”’")
_OPEN_BRACKET_CHARS = clause.OPEN_BRACKET_CHARS
_ELLIPSIS_CHARS = frozenset("…‥―—")
_COMMA_CHARS = frozenset("、，,・")
_ALL_PUNCT_CHARS = (
    _STRONG_END_CHARS
    | _EXPRESSIVE_END_CHARS
    | _CLOSE_BRACKET_CHARS
    | _ELLIPSIS_CHARS
    | _COMMA_CHARS
)

# 强从句接续助词（其后极适合拆长句）
_STRONG_CONJ_PARTICLES = frozenset(
    ("けど", "けれど", "けれども", "から", "ので", "たら", "なら", "ば", "し", "ながら", "つつ", "のに", "ものの", "ところ")
)
# 容易与直接谓语形成紧密动宾/补谓关系的格助词
_TIGHT_CASE_PARTICLES = frozenset(("に", "を", "が", "へ", "と"))
# 句末高频助动词（在无标点长句中，其后紧跟副词/形状词/代名词/接续词/感动词时通常是新句起点）
_SENT_END_AUX_CTYPES = ("助動詞-タイ", "助動詞-ダ", "助動詞-デス", "助動詞-マス", "助動詞-タ", "助動詞-ナイ")
# 绝不能作为右侧切点首字符的附着假名/促音/延音/浊点
_NO_START_RIGHT_CHARS = frozenset("っッぁぃぅぇぉァィゥェォゃゅょャュョゎヮー～〜~゛゜")

_RUBY_SURFACE_RE = re.compile(r"\{([^|]+)\|[^}]+\}")


def get_default_tagger() -> Any:
    """惰性获取缓存的 UniDic fugashi.Tagger；不可用时返回 None。"""
    global _DEFAULT_TAGGER
    if _DEFAULT_TAGGER is _TAGGER_UNSET:
        try:
            import fugashi
            _DEFAULT_TAGGER = fugashi.Tagger()
        except Exception as e:
            logger.warning("[syntax_break] fugashi/UniDic 不可用，已降级为标点断句: %s: %s", type(e).__name__, e)
            _DEFAULT_TAGGER = None
    return _DEFAULT_TAGGER


def _is_punct_surface(surf: str) -> bool:
    s = surf.strip()
    if not s:
        return True
    return all((c in _ALL_PUNCT_CHARS) or (c in _OPEN_BRACKET_CHARS) or c.isspace() for c in s)


def _extract_morphemes(text: str, tagger: Any) -> List[Dict[str, Any]]:
    """使用 UniDic 将文本切分为带字符偏移与词性特征的形态素列表。"""
    morphemes: List[Dict[str, Any]] = []
    pos = 0
    n = len(text)
    for w in tagger(text):
        surf = str(w.surface)
        if not surf:
            continue
        idx = text.find(surf, pos)
        if idx < 0:
            # 容错：某些空白字符被 tagger 跳过时顺序推进
            idx = pos
        end = min(n, idx + len(surf))
        f = getattr(w, "feature", None)
        pos1 = str(getattr(f, "pos1", "") or "") if f is not None else ""
        pos2 = str(getattr(f, "pos2", "") or "") if f is not None else ""
        c_type = str(getattr(f, "cType", "") or "") if f is not None else ""
        c_form = str(getattr(f, "cForm", "") or "") if f is not None else ""
        morphemes.append({
            "surface": surf,
            "start": idx,
            "end": end,
            "pos1": pos1,
            "pos2": pos2,
            "cType": c_type,
            "cForm": c_form,
        })
        pos = end
    return morphemes


def _fallback_punct_scores(text: str) -> Dict[int, Dict[str, Any]]:
    """无 UniDic 时的纯标点降级边界评分。"""
    scores: Dict[int, Dict[str, Any]] = {}
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch in _ALL_PUNCT_CHARS:
            j = i
            has_strong = False
            has_expr = False
            has_ellip = False
            has_comma = False
            while j < n and text[j] in _ALL_PUNCT_CHARS:
                c = text[j]
                if c in _STRONG_END_CHARS:
                    has_strong = True
                elif c in _EXPRESSIVE_END_CHARS:
                    has_expr = True
                elif c in _ELLIPSIS_CHARS:
                    has_ellip = True
                elif c in _COMMA_CHARS:
                    has_comma = True
                j += 1
            if 0 < j < n:
                if has_strong:
                    scores[j] = {"score": 1.25, "is_strong_end": True, "is_punct": True, "reason": "punct_strong"}
                elif has_expr:
                    scores[j] = {"score": 0.90, "is_strong_end": True, "is_punct": True, "reason": "punct_expr"}
                elif has_ellip:
                    scores[j] = {"score": 0.65, "is_strong_end": False, "is_punct": True, "reason": "punct_ellipsis"}
                elif has_comma:
                    scores[j] = {"score": 0.55, "is_strong_end": False, "is_punct": True, "reason": "punct_comma"}
            i = j
            continue
        if ch in _OPEN_BRACKET_CHARS and i > 0:
            scores.setdefault(i, {"score": 0.70, "is_strong_end": False, "is_punct": False, "reason": "open_bracket"})
        i += 1
    return scores


def _is_non_independent_attach(prev_m: Dict[str, Any], next_m: Dict[str, Any]) -> bool:
    """判定 next_m 是否属于依附于 prev_m 的非自立补助动词/形容词（文节内部，不可切）。"""
    if next_m["pos2"] != "非自立可能":
        return False
    p_pos1 = prev_m["pos1"]
    p_pos2 = prev_m["pos2"]
    p_surf = prev_m["surface"]
    p_cform = prev_m["cForm"]
    # 典型：て/で + いる/あげる/くれる/しまう/いく/くる/おく/みる/いい/ほしい
    if p_pos1 == "助詞" and (p_pos2 == "接続助詞" or p_surf in ("て", "で", "に", "と", "く", "は", "も")):
        return True
    # 典型：安心 + し(サ変非自立) / 静か + で + あっ(非自立) / 食べ + やすく
    if p_pos1 in ("名詞", "形状詞", "助動詞", "動詞", "形容詞"):
        if p_pos1 == "助動詞" or ("連用形" in p_cform) or ("未然形" in p_cform) or p_pos1 in ("名詞", "形状詞"):
            # 但若前词是独立终止形（例如「いたい」后跟「いい」另起一句），不强绑定
            if "終止形" not in p_cform:
                return True
    return False


def analyze_japanese_break_scores(
    text: str,
    tagger: Any = None,
) -> Dict[int, Dict[str, Any]]:
    """分析一行日文文本中每个词/标点边界的语法可切分度。

    返回 ``{char_offset: {"score": float, "is_strong_end": bool, "is_punct": bool, "reason": str}}``。
    仅包含 ``0 < char_offset < len(text)`` 的候选位置。
    """
    if not text or len(text) <= 1:
        return {}

    eff_tagger = tagger if tagger is not None else get_default_tagger()
    if eff_tagger is None:
        return _fallback_punct_scores(text)

    try:
        ms = _extract_morphemes(text, eff_tagger)
    except Exception as e:
        logger.warning("[syntax_break] UniDic 分词失败，已降级为标点断句: %s: %s", type(e).__name__, e)
        return _fallback_punct_scores(text)

    if len(ms) <= 1:
        return _fallback_punct_scores(text)

    n_m = len(ms)
    out: Dict[int, Dict[str, Any]] = {}

    # 预处理：为每个位置快速查找左侧最近的非标点实词/助词与右侧最近的非标点词
    prev_lex_idx: List[int] = [-1] * n_m
    last_lex = -1
    for i, m in enumerate(ms):
        if m["pos1"] != "補助記号" and not _is_punct_surface(m["surface"]):
            last_lex = i
        prev_lex_idx[i] = last_lex

    next_lex_idx: List[int] = [-1] * n_m
    nxt_lex = -1
    for i in range(n_m - 1, -1, -1):
        m = ms[i]
        if m["pos1"] != "補助記号" and not _is_punct_surface(m["surface"]):
            nxt_lex = i
        next_lex_idx[i] = nxt_lex

    last_strong_break = 0
    for i in range(n_m - 1):
        m_left = ms[i]
        m_right = ms[i + 1]
        offset = m_left["end"]
        if offset <= 0 or offset >= len(text):
            continue

        l_surf = m_left["surface"]
        r_surf = m_right["surface"]

        # 右侧是小促音/小假名/长音/浊点开头（如「あぁ|っ」）：绝不切分
        if r_surf and r_surf[0] in _NO_START_RIGHT_CHARS:
            continue

        # 跳过标点团块内部（标点必须整体归属左侧，在团块末尾统一打分）
        if _is_punct_surface(r_surf) and not any(c in _OPEN_BRACKET_CHARS for c in r_surf):
            continue
        # 开引号/开括号之后绝不切
        if any(c in _OPEN_BRACKET_CHARS for c in l_surf) and _is_punct_surface(l_surf):
            continue

        local_len = offset - last_strong_break

        # ── 情况 A：此处紧跟在标点团块之后 ────────────────────────────────
        if m_left["pos1"] == "補助記号" or _is_punct_surface(l_surf):
            # 回溯整个标点团块
            p_start = i
            while p_start > 0 and (
                ms[p_start - 1]["pos1"] == "補助記号" or _is_punct_surface(ms[p_start - 1]["surface"])
            ):
                if any(c in _OPEN_BRACKET_CHARS for c in ms[p_start - 1]["surface"]):
                    break
                p_start -= 1
            punct_cluster = "".join(ms[k]["surface"] for k in range(p_start, i + 1))

            has_strong = any(c in _STRONG_END_CHARS for c in punct_cluster)
            has_expr = any(c in _EXPRESSIVE_END_CHARS for c in punct_cluster)
            has_ellip = any(c in _ELLIPSIS_CHARS for c in punct_cluster)
            has_comma = any(c in _COMMA_CHARS for c in punct_cluster)

            pl = prev_lex_idx[p_start - 1] if p_start > 0 else -1
            nr = next_lex_idx[i + 1] if i + 1 < n_m else -1

            if has_strong:
                out[offset] = {"score": 1.25, "is_strong_end": True, "is_punct": True, "reason": "punct_strong"}
                last_strong_break = offset
                continue
            if has_expr:
                out[offset] = {"score": 0.90, "is_strong_end": True, "is_punct": True, "reason": "punct_expr"}
                last_strong_break = offset
                continue

            # 标点（逗号/省略号）结合两侧语法角色精调得分
            base_score = 0.65 if has_ellip else (0.55 if has_comma else 0.50)
            reason = "punct_ellipsis" if has_ellip else "punct_comma"

            if pl >= 0:
                w_pl = ms[pl]
                w_pl_prev = ms[pl - 1] if pl > 0 else None
                w_nr = ms[nr] if nr >= 0 else None

                # 1) 接续助词 + 逗号 / ても + 逗号 / ずに + 逗号 -> 极佳从句切点
                if w_pl["pos2"] == "接続助詞" or (
                    w_pl["pos2"] == "係助詞" and w_pl["surface"] in ("も", "は")
                    and w_pl_prev is not None and w_pl_prev["pos2"] == "接続助詞"
                ) or (
                    w_pl["surface"] == "に" and w_pl_prev is not None and w_pl_prev["surface"] == "ず"
                ):
                    base_score = max(base_score, 0.85)
                    reason = "punct_clause_conj"
                # 2) 终助词 + 省略号/逗号 -> 强句界
                elif w_pl["pos2"] == "終助詞":
                    base_score = max(base_score, 1.05)
                    reason = "punct_sentence_final"
                # 3) 感动词/呼唤语 + 逗号 -> 自然切点
                elif w_pl["pos1"] == "感動詞":
                    base_score = max(base_score, 0.65)
                    reason = "punct_interjection"
                # 4) 格助詞(に/を/が/へ/と) + 逗号 + 直接紧跟谓语动词/形容词 -> 强黏着保护！
                #    典型：「沈黙に、包まれていたい」「目を、閉じて」——切在这里会劈成半截话
                elif (
                    has_comma and not has_ellip
                    and w_pl["pos2"] == "格助詞"
                    and w_pl["surface"] in _TIGHT_CASE_PARTICLES
                    and w_nr is not None
                    and w_nr["pos1"] in ("動詞", "形容詞", "形状詞")
                ):
                    # 排除「だけで、」「ために、」「ように、」这类从句尾
                    is_clause_tail = (
                        w_pl_prev is not None
                        and w_pl_prev["surface"] in ("だけ", "ため", "よう", "ほど", "まま", "こと", "ところ")
                    )
                    if not is_clause_tail:
                        base_score = -0.35
                        reason = "punct_tight_case_pred"
                # 5) 格助詞「の」+ 逗号 + 名词 -> 极强黏着，不切
                elif (
                    has_comma and not has_ellip
                    and w_pl["pos2"] == "格助詞" and w_pl["surface"] == "の"
                    and w_nr is not None and w_nr["pos1"] in ("名詞", "代名詞")
                ):
                    base_score = -0.60
                    reason = "punct_tight_no_noun"

            out[offset] = {
                "score": base_score,
                "is_strong_end": (reason == "punct_sentence_final"),
                "is_punct": True,
                "reason": reason,
            }
            if base_score >= 0.50:
                last_strong_break = offset
            continue

        # ── 情况 B：无标点词隙（靠 UniDic 文节与语法结构打分）────────────
        # 开引号前是优良引语切点
        if any(c in _OPEN_BRACKET_CHARS for c in r_surf):
            out[offset] = {"score": 0.75, "is_strong_end": False, "is_punct": False, "reason": "before_open_bracket"}
            continue

        l_pos1, l_pos2, l_ctype, l_cform = m_left["pos1"], m_left["pos2"], m_left["cType"], m_left["cForm"]
        r_pos1, r_pos2 = m_right["pos1"], m_right["pos2"]

        # 1) 强黏着禁止区（文节内部 / 修饰直连 / 复合名词）
        if r_pos1 in ("助詞", "助動詞", "接尾辞"):
            continue
        if _is_non_independent_attach(m_left, m_right):
            continue
        if l_pos1 in ("接頭辞", "連体詞"):
            continue
        if l_pos2 == "格助詞" and l_surf == "の" and r_pos1 in ("名詞", "代名詞", "形状詞"):
            continue
        # 连体形修饰后续名词/代名词（如「穏やかな時間」「優しい声」「聞こえる音」）
        if "連体形" in l_cform and r_pos1 in ("名詞", "代名詞") and not (
            l_pos1 == "助動詞" and any(l_ctype.startswith(p) for p in _SENT_END_AUX_CTYPES)
            and r_pos1 == "代名詞"
        ):
            continue
        # 复合名词（如「耳+元」「時間+帯」），排除代名词开新句
        if l_pos1 == "名詞" and r_pos1 == "名詞":
            continue
        # 动词/形容词连用形直接粘后续动词/形容词（复合动词如「聞き+続ける」）
        if l_pos1 in ("動詞", "形容詞") and "連用形" in l_cform and r_pos1 in ("動詞", "形容詞"):
            continue
        # 形状詞 + だ/な 已由右侧助动词排除；副词「そんな/こんな」+ に 已由右侧助词排除

        # 2) 右侧是接续词（でも/だけど/しかし/そして/だから/それから…）-> 强从句界
        if r_pos1 == "接続詞":
            out[offset] = {"score": 0.80, "is_strong_end": False, "is_punct": False, "reason": "before_conjunction"}
            continue

        # 3) 左侧是终助词（よ/ね/な/わ/ぞ/ぜ/さ/か/かな/もん）-> 强句界
        if l_pos2 == "終助詞":
            out[offset] = {"score": 1.15, "is_strong_end": True, "is_punct": False, "reason": "final_particle"}
            last_strong_break = offset
            continue

        # 3b) 左侧是条件从句助动词仮定形（たら/だら/なら，如「されたら｜」「好きなら｜」）-> 强从句界
        if l_pos1 == "助動詞" and "仮定形" in l_cform:
            out[offset] = {"score": 0.85, "is_strong_end": False, "is_punct": False, "reason": "cond_aux_katei"}
            last_strong_break = offset
            continue

        # 4) 无标点独立谓语收束后紧跟新句（如「包まれていたい｜静かで穏やかな…」）
        #    注意：严禁把 連用形/未然形（如「静かで｜穏やかな」）误判为谓语收束！
        is_pred_end = (
            ("終止形" in l_cform and l_pos1 in ("動詞", "形容詞", "助動詞"))
            or (
                l_pos1 == "助動詞"
                and ("終止形" in l_cform or "連体形" in l_cform)
                and any(l_ctype.startswith(p) for p in _SENT_END_AUX_CTYPES)
                and r_pos1 in ("形状詞", "副詞", "代名詞", "感動詞", "連体詞")
            )
        )
        if is_pred_end:
            out[offset] = {"score": 0.95, "is_strong_end": True, "is_punct": False, "reason": "bare_sentence_end"}
            last_strong_break = offset
            continue

        # 5) 左侧是接续助词（から/けど/ので/たら/なら/ば/し/ながら/て/で）-> 强从句界
        if l_pos2 == "接続助詞":
            if l_surf in _STRONG_CONJ_PARTICLES:
                sc = 0.85
            elif l_surf in ("て", "で"):
                sc = 0.72
            else:
                sc = 0.75
            out[offset] = {"score": sc, "is_strong_end": False, "is_punct": False, "reason": "conj_particle"}
            last_strong_break = offset
            continue

        # 6) 复合从句尾：「ても」「ては」「ずに」「だけで」「ために」「ように」
        m_prev2 = ms[i - 1] if i > 0 else None
        if l_pos2 == "係助詞" and l_surf in ("も", "は") and m_prev2 is not None and m_prev2["pos2"] == "接続助詞":
            out[offset] = {"score": 0.85, "is_strong_end": False, "is_punct": False, "reason": "conj_temo_tewa"}
            last_strong_break = offset
            continue
        if l_surf == "に" and m_prev2 is not None and m_prev2["surface"] == "ず":
            out[offset] = {"score": 0.78, "is_strong_end": False, "is_punct": False, "reason": "conj_zuni"}
            last_strong_break = offset
            continue
        if l_pos2 == "格助詞" and m_prev2 is not None and m_prev2["surface"] in ("だけ", "ため", "よう", "ほど", "まま"):
            out[offset] = {"score": 0.65, "is_strong_end": False, "is_punct": False, "reason": "clause_adv_tail"}
            last_strong_break = offset
            continue

        # 7) 主题提示助词 は / も（按当前分句局部长度 local_len 判定，防止「私は」仅 2 字被切碎）
        if l_pos2 == "係助詞" and l_surf in ("は", "も"):
            # 排除「何も考えずに」「誰もいない」这类短否定呼应
            if m_prev2 is not None and m_prev2["surface"] in ("何", "誰", "どこ", "いつ", "もう"):
                continue
            if local_len >= 6:
                sc = 0.55
            elif local_len >= 4:
                sc = 0.35
            else:
                sc = 0.15
            out[offset] = {"score": sc, "is_strong_end": False, "is_punct": False, "reason": "topic_particle"}
            continue

        # 8) 感动词/呼唤语后（如「ねえ｜耳元で」）
        if l_pos1 == "感動詞":
            out[offset] = {"score": 0.50, "is_strong_end": False, "is_punct": False, "reason": "interjection"}
            continue

        # 9) 副助词（だけ/ばかり/まで/くらい/など）后
        if l_pos2 == "副助詞":
            out[offset] = {"score": 0.35, "is_strong_end": False, "is_punct": False, "reason": "adverbial_particle"}
            continue

        # 10) 格助词（に/を/が/で/へ/と/から/まで）
        if l_pos2 == "格助詞":
            if l_surf in _TIGHT_CASE_PARTICLES and r_pos1 in ("動詞", "形容詞", "形状詞"):
                # 紧贴直接谓语的格助词（如「沈黙に+包まれたい」「目を+閉じて」）：不作为无标点切点
                continue
            # 右侧是副词/连体词/新名词短语（如「時間が｜ゆっくりと」「耳元で｜囁いて」）：低优先级兜底切点
            sc = 0.28 if (local_len >= 5 and r_pos1 in ("副詞", "連体詞", "代名詞", "名詞")) else 0.12
            out[offset] = {"score": sc, "is_strong_end": False, "is_punct": False, "reason": "case_bunsetsu"}
            continue

        # 11) 副词后（如「ゆっくり｜流れて」「もう｜何も」）：仅作为极低优先级兜底
        if l_pos1 == "副詞" and local_len >= 6:
            out[offset] = {"score": 0.15, "is_strong_end": False, "is_punct": False, "reason": "adverb_boundary"}
            continue

    return out


def _item_display_text(item: Dict[str, Any]) -> str:
    """提取单个 result_list 项的显示文本（不含占位符与已删项）。"""
    if item.get(F.ONO_DROPPED) or item.get(F.RUBY_PLACEHOLDER):
        return ""
    raw = str(clause.src_text(item) or "")
    if not raw or raw == "\n":
        return ""
    return _RUBY_SURFACE_RE.sub(r"\1", raw)


def score_result_list_line(
    result_list: Sequence[Dict[str, Any]],
    line_start: int,
    line_end: int,
    tagger: Any = None,
) -> Dict[int, Dict[str, Any]]:
    """将一行 ``result_list[line_start:line_end]`` 的语法边界映射回安全的 token 下标。

    返回 ``{cut_after_rl_idx: {"score": float, "is_strong_end": bool, "is_punct": bool, "reason": str}}``。
    在 ``cut_after_rl_idx`` 之后插入 ``\\n`` 绝对不会劈裂注音块、标点团块或 ``F.NO_CLAUSE_CUT`` 桥接。
    """
    if line_end <= line_start + 1:
        return {}

    # 1) 构建「表面原子组」：每个可见项吞并紧随其后的 _ruby_placeholder，保证注音块不可分割
    parts: List[str] = []
    # char_end_offset -> last_rl_idx of this atomic group
    offset_to_rl_idx: Dict[int, int] = {}
    cur_len = 0
    i = line_start
    while i < line_end:
        it = result_list[i]
        if it.get("orig") == "\n":
            i += 1
            continue
        disp = _item_display_text(it)
        j = i + 1
        while j < line_end and result_list[j].get(F.RUBY_PLACEHOLDER, False):
            j += 1
        if disp:
            parts.append(disp)
            cur_len += len(disp)
            offset_to_rl_idx[cur_len] = j - 1
        i = j

    line_text = "".join(parts)
    if not line_text or len(line_text) <= 1:
        return {}

    char_scores = analyze_japanese_break_scores(line_text, tagger=tagger)
    if not char_scores:
        return {}

    mapped: Dict[int, Dict[str, Any]] = {}
    for ch_off, info in char_scores.items():
        rl_idx = offset_to_rl_idx.get(ch_off)
        if rl_idx is None or rl_idx >= line_end - 1:
            continue
        # 尊重短实词顿号桥接（NO_CLAUSE_CUT）与开括号保护
        it_cut = result_list[rl_idx]
        if it_cut.get(F.NO_CLAUSE_CUT):
            continue
        if clause.is_open_bracket(it_cut):
            continue
        # 绝不切在连续标点团块内部
        if clause.is_punct_cut_point(it_cut) and (rl_idx + 1 < line_end) and clause.is_punct_cut_point(result_list[rl_idx + 1]):
            continue
        mapped[rl_idx] = info

    return mapped
