# -*- coding: utf-8 -*-
"""UniDic 语法边界分析、语法 × 声学联合 DP 断行、防跨句末合并与保留原断句开关单元测试。"""
from __future__ import annotations

import os
import sys
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from fa_asmr.text.clause import F, src_text
import fa_asmr.text.syntax_break as sb
import fa_asmr.text.resegment as reseg
import fa_asmr.text.merge_short as ms


def _build_rl_from_lines(lines, extra_gaps=None):
    """用真实 haruraw2norm + 注音占位构造带模拟 CTC 时间戳的 result_list（不加载 dBert，纯轻量快速）。"""
    import fa_asmr.text.haruraw2norm as hn
    from fa_asmr.pipeline.pairing import _attach_source_spans
    from fa_asmr.pipeline.runner import _line_kana_counts

    extra_gaps = extra_gaps or {}
    rl = []
    for raw_line, ann_line in lines:
        toks = hn.process_haruhi_line(ann_line + "\n", "auto", 0, 1)
        counts, heads = _line_kana_counts(ann_line, toks)
        base = len(rl)
        for t, n, h in zip(toks, counts, heads):
            t[F.KANA_N] = n
            if h is not None:
                t[F.CLAUSE_HEAD] = base + h
        _attach_source_spans(toks, ann_line, raw_line)
        rl.extend(toks)
        rl.append({"orig": "\n", "type": 0, "pron": ""})

    rl_time = {}
    t_cur = 1.0
    acc_txt = ""
    for i, it in enumerate(rl):
        if it.get("orig") == "\n":
            for k_sub, g_sec in extra_gaps.items():
                if k_sub == "\n" or acc_txt.endswith(k_sub):
                    t_cur += g_sec
            acc_txt = ""
            continue
        if not it.get(F.RUBY_PLACEHOLDER):
            acc_txt += str(src_text(it) or "")
        if it.get("pron"):
            st = t_cur
            en = t_cur + 0.12
            it["start"] = st
            it["end"] = en
            rl_time[i] = (st, en)
            t_cur = en + 0.02
        for k_sub, g_sec in extra_gaps.items():
            if k_sub != "\n" and acc_txt.endswith(k_sub):
                t_cur += g_sec
                acc_txt += "\x00"
    return rl, rl_time


def _rl_to_lines(rl):
    lines = []
    buf = []
    for it in rl:
        if it.get("orig") == "\n":
            s = "".join(buf).strip()
            if s:
                lines.append(s)
            buf = []
        elif not it.get(F.RUBY_PLACEHOLDER) and not it.get(F.ONO_DROPPED):
            buf.append(str(src_text(it) or ""))
    if buf:
        s = "".join(buf).strip()
        if s:
            lines.append(s)
    return lines


class TestSyntaxBreakScores(unittest.TestCase):
    def test_protects_tight_case_predicate_and_bunsetsu_interior(self):
        s = "同じ夜であっても、私は沈黙に、包まれていたい。静かで穏やかな時間がゆっくりと流れていく。"
        sc = sb.analyze_japanese_break_scores(s)
        # 1) 「であっても、」是强从句界
        self.assertGreaterEqual(sc[9]["score"], 0.80)
        # 2) 「沈黙に、包まれていたい」的格助词逗号被降权保护
        self.assertLess(sc[15]["score"], 0.0)
        self.assertEqual(sc[15]["reason"], "punct_tight_case_pred")
        # 3) 「包まれていたい。」后是强句界
        self.assertTrue(sc[23]["is_strong_end"])
        self.assertGreaterEqual(sc[23]["score"], 1.20)
        # 4) 文节内部绝不出现切点：「静かで|穏やかな」「穏やかな|時間」「包ま|れて|いたい」
        self.assertNotIn(26, sc)  # 静かで|穏やかな
        self.assertNotIn(30, sc)  # 穏やかな|時間
        self.assertNotIn(17, sc)  # 包ま|れて

    def test_detects_bare_clauses_and_conditional_forms_without_punctuation(self):
        s1 = "同じであっても私は沈黙に包まれていたい静かで穏やかな時間がゆっくりと流れていく"
        sc1 = sb.analyze_japanese_break_scores(s1)
        self.assertIn(7, sc1)   # 同じであっても｜
        self.assertIn(19, sc1)  # 包まれていたい｜静かで
        self.assertTrue(sc1[19]["is_strong_end"])

        s2 = "あぁっ…そんなに優しくされたらおかしくなっちゃうよぉ"
        sc2 = sb.analyze_japanese_break_scores(s2)
        self.assertNotIn(2, sc2)  # 绝不在「あぁ|っ」切开
        self.assertIn(15, sc2)    # されたら｜おかしく
        self.assertGreaterEqual(sc2[15]["score"], 0.80)

    def test_graceful_fallback_when_tagger_unavailable(self):
        s = "大丈夫。すぐ終わるから、安心して。"
        sc = sb._fallback_punct_scores(s)
        self.assertTrue(sc[4]["is_strong_end"])
        self.assertIn(12, sc)


class TestSyntaxAcousticResegmentAndMerge(unittest.TestCase):
    def test_screenshot_case_neither_splits_predicate_nor_glues_next_sentence(self):
        """复现用户截图问题：句中格助词逗号停顿 1.4s 不劈出残尾，且上句句号后不粘连下一句。"""
        lines = [
            (
                "同じ夜であっても、私は沈黙に、包まれていたい。",
                "{同|おな}じ{夜|よる}であっても、{私|わたし}は{沈黙|ちんもく}に、{包|つつ}まれていたい。",
            ),
            (
                "静かで穏やかな時間がゆっくりと流れていく。",
                "{静|しず}かで{穏|おだ}やかな{時間|じかん}がゆっくりと{流|なが}れていく。",
            ),
        ]
        rl, rl_time = _build_rl_from_lines(
            lines,
            extra_gaps={"であっても、": 1.3, "沈黙に、": 1.4, "包まれていたい。": 0.2},
        )
        r1 = reseg.apply_punctuation_resegment(rl, rl_time)
        r1_lines = _rl_to_lines(r1)
        # resegment 绝不把「包まれていたい。」从「沈黙に、」后面孤立劈开
        self.assertFalse(any(ln == "包まれていたい。" for ln in r1_lines), f"unexpected orphan: {r1_lines}")

        r2 = ms.merge_short_lines(r1, max_chars=24, max_gap=1.5)
        r2_lines = _rl_to_lines(r2)
        # 最终两句严格分开，绝不把「包まれていたい。」与「静かで…」拼到一行
        self.assertEqual(
            r2_lines,
            [
                "同じ夜であっても、私は沈黙に、包まれていたい。",
                "静かで穏やかな時間がゆっくりと流れていく。",
            ],
        )

    def test_long_unpunctuated_line_splits_cleanly_on_syntax_boundary(self):
        """超长无标点单行按语法从句界均衡拆分，且不破坏注音块。"""
        lines = [
            (
                "ねえ、耳元で囁いてあげるから目を閉じてそのまま力を抜いて聞いていてね",
                "ねえ、{耳元|みみもと}で{囁|ささや}いてあげるから{目|め}を{閉|と}じてそのまま{力|ちから}を{抜|ぬ}いて{聞|き}いていてね",
            ),
        ]
        rl, rl_time = _build_rl_from_lines(lines)
        r1 = reseg.apply_punctuation_resegment(rl, rl_time)
        r1_lines = _rl_to_lines(r1)
        self.assertEqual(len(r1_lines), 2, f"expected 2 balanced lines, got: {r1_lines}")
        self.assertEqual("".join(r1_lines), lines[0][0])
        # 切点应落在自然接续助词（から / て）之后，且每行均 <= 24 字
        self.assertTrue(r1_lines[0].endswith(("から", "て")), f"unexpected cut: {r1_lines}")
        self.assertTrue(all(len(ln) <= 24 for ln in r1_lines), f"line too long: {r1_lines}")

        # 确认切分后注音块完整性：任何 _ruby_placeholder 前面不能是 \n
        for idx, it in enumerate(r1):
            if it.get(F.RUBY_PLACEHOLDER):
                self.assertGreater(idx, 0)
                self.assertNotEqual(r1[idx - 1].get("orig"), "\n")

    def test_long_unpunctuated_two_sentences_split_at_sentence_end(self):
        lines = [
            (
                "同じであっても私は沈黙に包まれていたい静かで穏やかな時間がゆっくりと流れていく",
                "{同|おな}じであっても{私|わたし}は{沈黙|ちんもく}に{包|つつ}まれていたい{静|しず}かで{穏|おだ}やかな{時間|じかん}がゆっくりと{流|なが}れていく",
            ),
        ]
        rl, rl_time = _build_rl_from_lines(lines)
        r1 = reseg.apply_punctuation_resegment(rl, rl_time)
        self.assertEqual(
            _rl_to_lines(r1),
            [
                "同じであっても私は沈黙に包まれていたい",
                "静かで穏やかな時間がゆっくりと流れていく",
            ],
        )

    def test_keep_script_lines_in_multispeaker_and_cli_parser(self):
        import fa_asmr.aligners.multispeaker as ams
        import fa_asmr_cli

        # 验证 CLI --keep-script-lines 选项可正常解析
        parser = fa_asmr_cli.build_parser()
        ns = parser.parse_args(["--audio", "a.wav", "--script", "a.txt", "--keep-script-lines"])
        self.assertTrue(ns.keep_script_lines)

        # 多人模式 keep_script_lines=True 严格禁止跨原台本行合并
        rl = [
            {"orig": "それまで", "type": 3, "pron": "soremade", "start": "[00:01:00]", "end": "[00:02:00]", F.KANA_N: 4, F.SPK: ("明灯",)},
            {"orig": "……", "type": 0, "pron": "", F.SPK: ("明灯",)},
            {"orig": "\n", "type": 0, "pron": ""},
            {"orig": "ガマン", "type": 3, "pron": "gaman", "start": "[00:02:20]", "end": "[00:03:00]", F.KANA_N: 3, F.SPK: ("明灯",)},
            {"orig": "……", "type": 0, "pron": "", F.SPK: ("明灯",)},
            {"orig": "\n", "type": 0, "pron": ""},
            {"orig": "なるほど", "type": 3, "pron": "naruhodo", "start": "[00:10:00]", "end": "[00:11:00]", F.KANA_N: 4, F.SPK: ("愛蘭",)},
            {"orig": "。", "type": 0, "pron": "", F.SPK: ("愛蘭",)},
            {"orig": "\n", "type": 0, "pron": ""},
        ]
        ar = [
            {"original_start": 1.00, "original_end": 2.00, "score": -0.5},
            {"original_start": 2.20, "original_end": 3.00, "score": -0.5},
            {"original_start": 10.00, "original_end": 11.00, "score": -0.5},
        ]
        tok_map = {0: 0, 1: 3, 2: 6}
        _, indep_rl = ams.post_process_and_merge_streams(
            result_list=rl,
            alignment_results=ar,
            token_to_index_map=tok_map,
            stream_clause_lists=[[0, 1], [2]],
            enable_ono_gate=False,
            enable_resegment=False,
            enable_merge_short=False,
            merge_short_chars=24,
            merge_short_gap=1.5,
            merge_ono_chars=40,
            merge_ono_gap=2.5,
            return_independent_rl=True,
            keep_script_lines=True,
        )
        srt = ams.build_independent_multispeaker_srt(indep_rl, line_end_extend=0.0)
        self.assertIn("【明灯】それまで……", srt)
        self.assertIn("【明灯】ガマン……", srt)
        self.assertNotIn("それまで……ガマン……", srt)


if __name__ == "__main__":
    unittest.main()
