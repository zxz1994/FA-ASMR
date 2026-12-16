# -*- coding: utf-8 -*-
"""Unit tests for Plan A furigana & phoneme conversion bug fixes."""
import unittest

from furigana.fa_asmr_converter import RubyAnnotator
from fa_asmr.text.haruraw2norm import (
    min_error_split,
    number_to_japanese,
    process_haruhi_line,
)


class TestFuriganaAndPhonemeFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ra = RubyAnnotator(verbose=False)

    def test_no_nested_braces_and_longest_match_override(self):
        # 風魔法 previously produced nested '{{風|かぜ}{魔法|まほー}|かぜまほー}'
        out_magic = self.ra.annotate("風魔法", use_yomikata=False)
        self.assertNotIn("{{", out_magic)
        self.assertEqual(out_magic, "{風|かぜ}{魔法|まほー}")

        # 御開帳 previously got split by 開帳 into '{御|お}{開帳|かいちょー}'
        out_kai = self.ra.annotate("御開帳", use_yomikata=False)
        self.assertEqual(out_kai, "{御開帳|ごかいちょー}")

        # 搾乳 previously got split by single-char '搾': 'しぼ' into '{搾|しぼ}{乳|にゅー}'
        out_milk = self.ra.annotate("搾乳", use_yomikata=False)
        self.assertIn("さくにゅー", out_milk)
        # While 搾る still reads しぼる (not UniDic's シメル)
        out_squeeze = self.ra.annotate("搾る", use_yomikata=False)
        self.assertEqual(out_squeeze, "{搾る|しぼる}")

    def test_cleaned_overrides_no_wrong_readings(self):
        # 想って previously hardcoded as '{想|そー}って'
        out_omo = self.ra.annotate("想って", use_yomikata=False)
        self.assertNotIn("そー", out_omo)
        self.assertIn("おも", out_omo)

        # 仰せ previously hardcoded as 'おっしゃせ'
        out_oose = self.ra.annotate("仰せの通り", use_yomikata=False)
        self.assertNotIn("おっしゃせ", out_oose)

        # 後背位 previously truncated to 'こーはい' (missing final い)
        out_kouhaii = self.ra.annotate("後背位", use_yomikata=False)
        self.assertEqual(out_kouhaii, "{後背位|こーはいい}")

    def test_yomikata_respects_author_ruby_and_normalizes_long_vowels(self):
        # Explicit author ruby {身体|しんたい} must NOT be overwritten by yomikata's からだ
        prot = RubyAnnotator._collect_ruby_occurrences("{身体|しんたい}が熱い")
        merged = RubyAnnotator._merge_yomi(
            "{身体|しんたい}が{熱|あつ}い",
            [("身体", "からだ")],
            protected_occurrences=prot,
        )
        self.assertEqual(merged, "{身体|しんたい}が{熱|あつ}い")

        # When yomikata DOES disambiguate a pure-kanji word (unprotected), normalize おう/ゅう -> ー
        merged_unprot = RubyAnnotator._merge_yomi(
            "{最中|もなか}に",
            [("最中", "さいちゅう")],
            protected_occurrences=set(),
        )
        self.assertEqual(merged_unprot, "{最中|さいちゅー}に")

    def test_pure_kana_particles_ha_he_and_min_error_split_typo_fix(self):
        # Pure-kana sentence previously failed to fix は->wa and へ->e
        toks = process_haruhi_line("ここはだめだよ、そっちへいって", lang="jaen")
        by_orig = [(t.get("orig"), t.get("pron")) for t in toks if t.get("pron")]
        self.assertIn(("は", "wa"), by_orig)
        self.assertIn(("へ", "e"), by_orig)

        # Interjection 「は？」 and breath 「んっ…は…」「は、はい」 after punctuation must stay 'ha'
        toks_q = process_haruhi_line("は？何それ", lang="jaen")
        first_pron = next((t.get("pron") for t in toks_q if t.get("pron")), None)
        self.assertEqual(first_pron, "ha")

        toks_sigh = process_haruhi_line("んっ…は…、ぁ～…♡", lang="jaen")
        sigh_prons = [(t.get("orig"), t.get("pron")) for t in toks_sigh if t.get("pron")]
        self.assertIn(("は", "ha"), sigh_prons)

        toks_stutter = process_haruhi_line("は、はい…", lang="jaen")
        stutter_prons = [(t.get("orig"), t.get("pron")) for t in toks_stutter if t.get("pron")]
        self.assertEqual(stutter_prons[0], ("は", "ha"))

        # Laughter えへへ / あはは must stay he / ha (not broken by Janome into e / wa)
        toks_laugh = process_haruhi_line("あはは、えへへ", lang="jaen")
        laugh_prons = "".join(t.get("pron", "") for t in toks_laugh)
        self.assertEqual(laugh_prons, "ahahaehehe")

        # min_error_split must handle he -> e with soft cost
        split = min_error_split(["he", "ko"], "eko")
        self.assertEqual(split, ["e", "ko"])

    def test_thousands_and_counter_sandhi(self):
        self.assertEqual(number_to_japanese("1000"), "sen")
        self.assertEqual(number_to_japanese("2026"), "nisennijuuroku")
        self.assertEqual(number_to_japanese("3000"), "sanzen")
        self.assertEqual(number_to_japanese("8000"), "hassen")
        self.assertEqual(number_to_japanese("10000"), "ichiman")
        # Leading zero code stays digit-by-digit
        self.assertEqual(number_to_japanese("0120"), "zeroichinizero")

        # Counter sokuon sandhi in jaen pipeline
        toks_1kai = process_haruhi_line("1{回|かい}", lang="jaen")
        prons_1kai = "".join(t.get("pron", "") for t in toks_1kai)
        self.assertEqual(prons_1kai, "ikkai")

        toks_1patsu = process_haruhi_line("1{発|はつ}", lang="jaen")
        prons_1patsu = "".join(t.get("pron", "") for t in toks_1patsu)
        self.assertEqual(prons_1patsu, "ippatsu")

        toks_10kai = process_haruhi_line("10{回|かい}", lang="jaen")
        prons_10kai = "".join(t.get("pron", "") for t in toks_10kai)
        self.assertEqual(prons_10kai, "jukkai")

        toks_1000yen = process_haruhi_line("1000円", lang="jaen")
        prons_1000yen = "".join(t.get("pron", "") for t in toks_1000yen)
        self.assertEqual(prons_1000yen, "senen")

        # Symmetric counter sandhi: 2/4/5/7/9 restore h/f, 3 voices to b, 1 stays p
        self.assertEqual(
            "".join(t.get("pron", "") for t in process_haruhi_line("2本", lang="jaen")),
            "nihon",
        )
        self.assertEqual(
            "".join(t.get("pron", "") for t in process_haruhi_line("3本", lang="jaen")),
            "sanbon",
        )
        self.assertEqual(
            "".join(t.get("pron", "") for t in process_haruhi_line("1本", lang="jaen")),
            "ippon",
        )
        self.assertEqual(
            "".join(t.get("pron", "") for t in process_haruhi_line("3杯", lang="jaen")),
            "sanbai",
        )
        self.assertEqual(
            "".join(t.get("pron", "") for t in process_haruhi_line("2発", lang="jaen")),
            "nihatsu",
        )

    def test_asmr_broken_stem_and_koe_hoka_fixes(self):
        # 1. Prolongation inside kanji+kana stem: 固～くして / 固ーくして
        self.assertEqual(
            self.ra.annotate("固～くして", use_yomikata=False),
            "{固|かた}~くして",
        )
        self.assertEqual(
            self.ra.annotate("固ーくして", use_yomikata=False),
            "{固|かた}ーくして",
        )

        # 2. Sokuon-cut stems: 固っ / 深っ / 聞かっ / 聞っ
        self.assertEqual(self.ra.annotate("固っ", use_yomikata=False), "{固|かた}っ")
        self.assertEqual(self.ra.annotate("深っ", use_yomikata=False), "{深|ふか}っ")
        self.assertEqual(self.ra.annotate("聞かっ", use_yomikata=False), "{聞|き}かっ")
        self.assertEqual(self.ra.annotate("聞っ", use_yomikata=False), "{聞|き}っ")

        # Body nouns with っ must NOT be corrupted; 声 stays こえ, 音声 stays おんせー
        self.assertEqual(self.ra.annotate("声っ", use_yomikata=False), "{声|こえ}っ")
        self.assertEqual(self.ra.annotate("手っ", use_yomikata=False), "{手|て}っ")
        self.assertIn("{声|こえ}", self.ra.annotate("一生懸命声を出す", use_yomikata=False))
        self.assertIn("おんせー", self.ra.annotate("音声作品", use_yomikata=False))

        # 3. 他の / 他は / 他も -> ほか
        self.assertIn("{他|ほか}の", self.ra.annotate("他の男", use_yomikata=False))
        self.assertIn("{他|ほか}は", self.ra.annotate("他は知らない", use_yomikata=False))
        self.assertIn("{他|ほか}も", self.ra.annotate("他も見せて", use_yomikata=False))

    def test_english_word_not_spelled_out_and_isolated_prolong_mark(self):
        # Lowercase / mixed-case English words like win-win must NOT be spelled out letter by letter
        toks_win = process_haruhi_line("win-winだよ", lang="jaen")
        prons_win = "".join(t.get("pron", "") for t in toks_win)
        self.assertNotIn("daburyuu", prons_win)

        # Short all-caps initialisms (JK, DV, H) still spell out as Japanese letter names
        toks_jk = process_haruhi_line("JKだよ", lang="jaen")
        prons_jk = "".join(t.get("pron", "") for t in toks_jk)
        self.assertIn("jeekee", prons_jk)

        # Isolated prolong mark and prolong+sokuon must produce no '-' in pron
        for sample in ("…ー…", "くる゛ーーッ♡", "もう無理ーって", "ーーーッ"):
            toks_p = process_haruhi_line(sample, lang="jaen")
            self.assertTrue(
                all("-" not in t.get("pron", "") for t in toks_p),
                f"Illegal '-' leaked for {sample}: {toks_p}",
            )

    def test_nas_audit_pure_dialogue_fixes(self):
        # 1. お兄さん / お兄ちゃん / お姉様 / 姉さん
        self.assertEqual(self.ra.annotate("お兄さん", use_yomikata=False), "お{兄|にー}さん")
        self.assertEqual(self.ra.annotate("お兄ちゃん", use_yomikata=False), "お{兄|にー}ちゃん")
        self.assertEqual(self.ra.annotate("お兄様", use_yomikata=False), "お{兄|にー}{様|さま}")
        self.assertEqual(self.ra.annotate("姉さん", use_yomikata=False), "{姉|ねー}さん")

        # 2. 種付け (no double け), 騎乗位 (ー long vowel), 貴女 (あなた)
        self.assertEqual(self.ra.annotate("種付けして", use_yomikata=False), "{種付け|たねづけ}して")
        self.assertEqual(self.ra.annotate("騎乗位", use_yomikata=False), "{騎乗位|きじょーい}")
        self.assertEqual(self.ra.annotate("貴女の彼氏", use_yomikata=False), "{貴女|あなた}の{彼氏|かれし}")

        # 3. 何 -> なに in unambiguous contexts, keeping なん for 何で/何度/何回/何人
        self.assertIn("{何|なに}を", self.ra.annotate("何を心配してるの", use_yomikata=False))
        self.assertIn("{何|なに}より", self.ra.annotate("何よりです", use_yomikata=False))
        self.assertIn("{何|なに}して", self.ra.annotate("何してんの", use_yomikata=False))
        self.assertIn("{何|なに}それ", self.ra.annotate("何それ", use_yomikata=False))
        self.assertIn("{何|なに}?", self.ra.annotate("何？", use_yomikata=False))
        self.assertIn("{何|なん}で", self.ra.annotate("何で？", use_yomikata=False))
        self.assertIn("{何|なん}{度|ど}", self.ra.annotate("何度も", use_yomikata=False))
        self.assertIn("{何|なん}{回|かい}", self.ra.annotate("何回も", use_yomikata=False))

        # 4. 苦～い味 must not leak '*' as reading, 気持ち良～く -> よ
        out_aji = self.ra.annotate("苦～い味", use_yomikata=False)
        self.assertNotIn("*", out_aji)
        self.assertIn("{味|あじ}", out_aji)
        out_yoku = self.ra.annotate("気持ち良～く", use_yomikata=False)
        self.assertIn("{良|よ}~く", out_yoku)

        # 5. Breath/laughter あは♡ / あは、 / んはあっ must stay ha (not wa), while お兄さんは -> wa
        for sample in ("あは♡", "あは、さっきより", "んはあっ", "んはあああっ"):
            toks = process_haruhi_line(sample, lang="jaen")
            ha_prons = [t.get("pron") for t in toks if t.get("orig") == "は"]
            self.assertTrue(all(p == "ha" for p in ha_prons), f"Breath は turned into wa in {sample}: {toks}")
        toks_onii = process_haruhi_line(self.ra.annotate("お兄さんは優しい", use_yomikata=False), lang="jaen")
        self.assertIn(("は", "wa"), [(t.get("orig"), t.get("pron")) for t in toks_onii])

        # 6. Plain square brackets [会長] / [キス] must not crash process_haruhi_line
        toks_br = process_haruhi_line("[会長]おはよう", lang="jaen")
        self.assertTrue(any(t.get("pron") for t in toks_br))

        # 7. Spoken months/days and kanji-number counters
        self.assertEqual("".join(t.get("pron", "") for t in process_haruhi_line("6月", lang="jaen")), "rokugatsu")
        self.assertEqual("".join(t.get("pron", "") for t in process_haruhi_line("4月", lang="jaen")), "shigatsu")
        self.assertEqual("".join(t.get("pron", "") for t in process_haruhi_line("12月", lang="jaen")), "juunigatsu")
        self.assertEqual("".join(t.get("pron", "") for t in process_haruhi_line("2日", lang="jaen")), "futsuka")
        self.assertEqual("".join(t.get("pron", "") for t in process_haruhi_line("3日", lang="jaen")), "mikka")
        self.assertEqual("".join(t.get("pron", "") for t in process_haruhi_line("21日", lang="jaen")), "nijuuichinichi")
        self.assertEqual(self.ra.annotate("二本", use_yomikata=False), "{二|に}{本|ほん}")
        self.assertEqual(self.ra.annotate("一分", use_yomikata=False), "{一|いっ}{分|ぷん}")
        self.assertEqual(self.ra.annotate("五分", use_yomikata=False), "{五|ご}{分|ふん}")
        self.assertEqual(self.ra.annotate("三杯", use_yomikata=False), "{三|さん}{杯|ばい}")

    def test_clause_final_drawl_capped_to_two_mora(self):
        # Clause-final type=3 drawls (incl. before trailing ん/punct) cap to 2-mora (no 5-11 vowel overshoot)
        toks_ha = process_haruhi_line("みんなはぁ～", lang="jaen")
        self.assertEqual(toks_ha[-1]["pron"], "haa")

        toks_te = process_haruhi_line("見せてぇ～ん♪", lang="jaen")
        te_prons = [t["pron"] for t in toks_te if t.get("pron")]
        self.assertEqual(te_prons[-2:], ["tee", "n"])

        toks_byu = process_haruhi_line("びゅう～～～～…♪", lang="jaen")
        byu_prons = [t["pron"] for t in toks_byu if t.get("pron")]
        self.assertEqual(byu_prons[-1], "uu")

        # Mid-word type=3 and type=2 kanji long vowels keep legacy expansion for calibrated skip/segment thresholds
        toks_mid = process_haruhi_line("かたーくして", lang="jaen")
        mid_prons = [t["pron"] for t in toks_mid if t.get("pron")]
        self.assertTrue(any(p.endswith("aaaaa") for p in mid_prons), f"Expected mid-word 5-vowel: {mid_prons}")
        toks_kanji = process_haruhi_line("{女性|じょせー}です", lang="jaen")
        k_prons = [t["pron"] for t in toks_kanji if t.get("pron")]
        self.assertTrue(any(p.endswith("eeeee") for p in k_prons), f"Expected type=2 5-vowel: {k_prons}")


if __name__ == "__main__":
    unittest.main()
