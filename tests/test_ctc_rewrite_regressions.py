"""CTC 回归用例。合成发射矩阵只使用离线分词器，不加载声学模型。"""
import unittest
from unittest.mock import patch

import numpy as np

from fa_asmr.aligners import align, multispeaker_decoder
from fa_asmr.aligners.multipersp_segments import _joint_realign_shared_run
from fa_asmr.aligners.multispeaker_acoustic import _align_subset_clauses, _unmasked_clause_mean_score
from fa_asmr.aligners.multispeaker_decoder import MultiSpeakerCTCAligner
from fa_asmr.aligners.multispeaker_post import apply_skipped_ono_marks
from fa_asmr.aligners.multispeaker_schedule import _score_clause_phoneme_lr_diff
from fa_asmr.pipeline import runner
from fa_asmr.pipeline.ruby import load_ruby_map
from fa_asmr.pipeline.subtitles import build_standard_lrc
from fa_asmr.text import haruraw2norm as hn
from fa_asmr.text.clause import F
from tests.test_perf_bit_identity import _make_fake_ctx


class PipelineRegressionTests(unittest.TestCase):
    def test_mixed_skip_run_preserves_only_sandwiched_ono(self):
        items = [dict(pron="a", start="[00:00:00]", end="[00:01:00]"),
                 dict(pron="i"), dict(pron="u"),
                 dict(pron="e", start="[00:02:00]", end="[00:03:00]")]
        rows = [{}, dict(skipped=True, skip_reason="word"), dict(skipped=True, skip_reason="ono"), {}]
        self.assertEqual(apply_skipped_ono_marks(items, rows, {i: i for i in range(4)}), 1)
        self.assertTrue(items[1][F.ONO_DROPPED])
        self.assertNotIn("start", items[1])
        self.assertFalse(items[2].get(F.ONO_DROPPED))
        self.assertEqual(items[2]["start"], items[0]["end"])
        self.assertEqual(items[2]["end"], items[3]["start"])

    def test_skipped_dialogue_stays_out_of_same_line_subtitles(self):
        import torch
        import torchaudio

        text = "おはよう。おやすみなさい。こんにちは。"
        d = runner._tokenize_for_alignment(hn, text, [text], [()], [1], "01.txt")
        tokenizer = torchaudio.pipelines.MMS_FA.get_tokenizer()
        em = torch.full((1, 220, 30), -18.)
        em[:, :, 0] = 0.
        for ci, pos in [(0, 50), (2, 150)]:
            ids = align._canonicalize_line_tokens(
                d["alignment_tokens"][ci], tokenizer, 0, fold_subclause_ii=True
            )[1]
            for i, phone in enumerate(ids):
                em[0, pos+i*3:pos+i*3+2, phone] = 14.
        rows = align.align_audio_with_text(
            torch.zeros(2, 220*320), d["alignment_tokens"], precomputed_emission=(em, em),
            enable_silence_snap=False, line_group=d["line_group"], ono_clause_flags=d["ono_clause_flags"],
        )
        self.assertEqual({r["line_index"] for r in rows if r.get("skipped")}, {1})
        for resegment in (False, True):
            with self.subTest(resegment=resegment):
                rl, _ = runner._finalize_post_rl(
                    d["result_list"], rows, d["token_to_index_map"], [[0, 1, 2]],
                    False, True, resegment, resegment, 5, 1., 4, 1., lambda *_: None,
                )
                lrc = build_standard_lrc(rl)
                self.assertIn("おはよう", lrc)
                self.assertIn("こんにちは", lrc)
                self.assertNotIn("おやすみなさい", lrc)

    def test_ruby_map_and_alt_selection_resolve_same_physical_line(self):
        def alternatives(mapping, line=1):
            return runner._tokenize_for_alignment(
                hn, "{私|わたし}は", ["私は"], [()], [line], "101_test.txt", load_ruby_map(mapping)
            )["clause_alt_prons"][0]

        mapping = {"by_line": {"1": {"私": "わたし"}}}
        self.assertFalse(alternatives(mapping))
        self.assertTrue(alternatives(mapping, 2))
        self.assertTrue(alternatives({"by_file": {"01": mapping}}))
        self.assertFalse(alternatives({"by_file": {"101_TEST.TXT": mapping}}))

    def test_no_ono_gate_reaches_single_and_multispeaker_fallback(self):
        for multi in (False, True):
            with self.subTest(multi=multi), patch.object(runner, "_validate_pipeline_inputs", return_value=None), \
                    patch.object(runner, "read_text_auto_encoding", return_value=("あっ。", "utf-8")), \
                    patch.object(runner, "AutoRuby", return_value=None), \
                    patch.object(runner, "annotate_lines_with_overrides", return_value=(["あっ。"], 0)), \
                    patch.object(align, "align_audio_with_text", return_value=[]) as decode:
                _, _, err = runner.run_pipeline(
                    "01.txt", "01.wav", None, None, None, dev="cpu", persist_gpu=True,
                    enable_multi_order=multi, enable_ono_gate=False, echo_stdout=False,
                )
                self.assertTrue(decode.called, err)
                self.assertIs(decode.call_args.kwargs.get("enable_ono_skip"), False)


class DecoderRegressionTests(unittest.TestCase):
    def test_impossible_shared_window_preserves_existing_alignment(self):
        ctx, _ = _make_fake_ctx()
        em = np.full((60, 12), -9., dtype="f")
        em[:, 1] = -.1
        # 25 帧达到联合重对齐的窗口下限，但无法容纳 14 个重复的 a。
        candidate = _joint_realign_shared_run(
            [0], [["a"] * 14], [0], [0], None, [("A",)], ctx, em, em, .2, .7, 0.,
        )
        self.assertIsNone(candidate)

    def test_impossible_window_has_no_candidate(self):
        ctx, _ = _make_fake_ctx()
        em = np.full((3, 12), -9., dtype="f")
        em[:, 1] = -.1
        rows = _align_subset_clauses(
            [0], [["a", "a", "a"]], [0], [0], True, ctx, custom_emission_2d=em,
            enable_ono_skip=False, enable_word_skip=False, frame_window=(20, 23),
        )
        self.assertEqual(rows, {})
        with self.assertRaises(ValueError):
            MultiSpeakerCTCAligner(blank=0)(em, [[1, 1, 1]])
        with self.assertRaises(ValueError):
            MultiSpeakerCTCAligner(blank=0)(em[:0], [[1]])
        # 主读音不可达，备选仍可达。
        dec = MultiSpeakerCTCAligner(blank=0)
        dec(em, [[1, 1, 1]], alt_branches=[dict(tok_start=0, tok_end=3, alt_ids=[1])])
        self.assertTrue(dec._last_hit_mask.all())

    def test_shorter_alias_counts_each_real_phone_once(self):
        ctx, _ = _make_fake_ctx()
        ctx["clause_alt_prons"] = [[dict(tok_start=0, tok_end=3, alt_tokens=["a", "a"], is_alias=True)]]
        em = np.full((5, 12), -10., dtype="f")
        em[range(5), [0, 1, 0, 1, 0]] = -.05
        tokens = ["a", "i", "a"]
        row = _align_subset_clauses(
            [0], [tokens], [0], [0], False, ctx, custom_emission_2d=em,
            enable_inter_line_filler=False, frame_window=(0, 5),
        )[0]
        self.assertEqual([p for r in row for p in r["_phone_spans"]], [(1, 1, 2), (1, 3, 4)])
        score = _score_clause_phoneme_lr_diff(tokens, row, em, em, ctx["tokenizer"].dictionary, 0, set())
        self.assertEqual(score["valid_phonemes"], 2)
        self.assertEqual(score["coverage"], 1.)

    def test_real_alternative_phones_drive_channel_scores_only(self):
        ctx, _ = _make_fake_ctx()
        td = ctx["tokenizer"].dictionary
        td["d"] = 9
        for original, alt, ids in [("de", ["da"], [9, 1]), ("su", ["ko", "su"], [3, 5, 8, 6]),
                                   ("ka", ["a"], [1])]:
            with self.subTest(alt=alt):
                ctx["clause_alt_prons"] = [[dict(tok_start=0, tok_end=1, alt_tokens=alt, penalty=.4)]]
                em = np.full((80, 12), -10., dtype="f")
                em[:, 0] = -.05
                phones = []
                start = 30
                for j, tid in enumerate(ids):
                    end = start + 2 + j
                    em[start:end, 0] = -10.
                    em[start:end, tid] = -.05
                    phones.append((tid, start+20, end+20))
                    start = end + 1
                row = _align_subset_clauses(
                    [0], [[original]], [0], [0], False, ctx, custom_emission_2d=em,
                    enable_inter_line_filler=False, frame_window=(20, 100),
                )[0]
                self.assertEqual(row[0]["_phone_spans"], tuple(phones))
                left = np.pad(em, ((20, 0), (0, 0)))
                right = left.copy()
                right[50:20+start, :] = -3.
                delta = _score_clause_phoneme_lr_diff([original], row, left, right, td, 0, set())
                self.assertAlmostEqual(delta["diff"], 2.95, places=4)
                # 同一窗口切读不应改变跨候选的台本评分（RJ01621731 第 5 轨约 305 秒）。
                reference = [{k: v for k, v in row[0].items() if k in ("token", "original_start", "original_end")}]
                self.assertEqual(_unmasked_clause_mean_score(row, left, td),
                                 _unmasked_clause_mean_score(reference, left, td))

    def test_adjacent_alternatives_respect_ctc_repeat_rule(self):
        branches = [dict(tok_start=0, tok_end=2, alt_ids=[12, p], penalty=.4) for p in (2, 1)]
        branches.append(dict(tok_start=2, tok_end=4, alt_ids=[14, 1], penalty=.4))
        for decoder in (multispeaker_decoder._viterbi_multispeaker_duration,
                        multispeaker_decoder._viterbi_unified_parallel):
            with self.subTest(kernel=decoder.__name__), patch.object(
                multispeaker_decoder, "_viterbi_multispeaker_duration", decoder
            ):
                dec = MultiSpeakerCTCAligner(blank=0, intra_blank_penalty=0., subclause_blank_penalty=0.)
                for mid, gap, both in [(1, [], True), (2, [], True), (14, [], False), (14, [0], True)]:
                    branches[0]["alt_ids"] = [12, 14 if mid == 14 else 2]
                    labels = [12, mid] + gap + [14, 1]
                    em = np.full((len(labels), 16), -10., dtype="f")
                    em[range(len(labels)), labels] = -.05
                    dec(em, [[12, 3, 7, 5]], alt_branches=branches)
                    expected = -.05*len(labels) - .8
                    if both:
                        self.assertAlmostEqual(dec._last_viterbi_score, expected, places=5)
                        self.assertEqual(len(dec._last_chosen_alts), 2)
                    else:
                        self.assertLess(dec._last_viterbi_score, expected - 5.)
                    if not gap and mid == 1:
                        dec(em, [[12, 3, 7, 5]], alt_branches=branches,
                            min_blank_sep_frames=[0, 0, 1, 0, 0], blank_sep_penalty=20.)
                        self.assertLess(dec._last_viterbi_score, expected - 5.)
