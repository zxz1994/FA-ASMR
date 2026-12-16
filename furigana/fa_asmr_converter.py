# -*- coding: utf-8 -*-
"""
fa-asmr 歌词自动注音转换工具 v2
━━━━━━━━━━━━━━━━━━━━━━━━━━━━
主引擎: fugashi + UniDic (词级上下文感知分词注音)
异读层: yomikata (dBert, 模型驱动异读词消歧, 覆盖 UniDic 的异读读音)
回退:   pykakasi (逐字字典)
输出格式: {汉字|假名}  (haruraw2norm.py 兼容)

注: 不维护任何手写异读词典/正则。异读词读音由 yomikata 模型决定,
    其余由 UniDic 引擎决定, 取不到时回退 pykakasi。
    仅保留一个极小的「已验证修正」表, 收人工确认过的 UniDic 字典硬性数据错
    (如 耳穴/耳舐め), 不手写异读词、不做正则。如需纠音, 应修引擎/数据。
"""

import sys
import os
import glob
import json
import logging
import re
import contextlib
import unicodedata
from collections import defaultdict, deque

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────
# yomikata 源码编码缺陷的运行时兜底补丁
#
# 上游 yomikata 0.0.4 有若干 open() 没指定 encoding:
#   yomikata/config/config.py  读 heteronyms.json
#   yomikata/utils.py          读写 label_encoder.json 等
# 这些 JSON 都是 UTF-8。在中文 Windows 上 locale 编码为 cp936，
# json.load() 会抛 UnicodeDecodeError，导致 dBert 加载失败、注音终止。
#
# 本地开发机曾手工改过 site-packages 里的这两个文件，但那是环境级修改，
# 既不能随源码分发，也不会体现在打包产物里 —— 换台机器就复现崩溃。
# 因此在应用侧统一打补丁：接管内置 open()，仅对 yomikata 目录下的
# 文本读写补上 encoding="utf-8"。二进制模式不动。
# ─────────────────────────────────────────────────────────────────────────
_YOMIKATA_ENC_PATCHED = False


@contextlib.contextmanager
def _patch_yomikata_encoding():
    """在 with 块内，把 yomikata 目录下的文本读写默认编码改为 UTF-8。

    全局替换 builtins.open 有性能与影响面代价，故仅覆盖 yomikata 导入与
    dBert 构造这一段（JSON 读取发生在构造期的 load() 中），退出即还原。
    嵌套使用时内层复用外层补丁，不做重复替换。
    """
    global _YOMIKATA_ENC_PATCHED
    if _YOMIKATA_ENC_PATCHED:
        yield
        return

    import builtins

    _real_open = builtins.open

    def _utf8_open(file, mode="r", buffering=-1, encoding=None,
                   errors=None, newline=None, closefd=True, opener=None):
        # 未显式指定编码、且为文本模式时，才介入
        if encoding is None and "b" not in mode:
            try:
                path = os.fspath(file)
                if isinstance(path, (str, bytes)):
                    p = path if isinstance(path, str) else path.decode(
                        "utf-8", "replace")
                    norm = p.replace("\\", "/")
                    if ("/yomikata/" in norm
                            or norm.rstrip("/").endswith("/yomikata")):
                        encoding = "utf-8"
            except TypeError:
                pass
        return _real_open(file, mode, buffering, encoding,
                          errors, newline, closefd, opener)

    builtins.open = _utf8_open
    _YOMIKATA_ENC_PATCHED = True
    try:
        yield
    finally:
        builtins.open = _real_open
        _YOMIKATA_ENC_PATCHED = False


def _build_radical_map() -> "dict[str, str]":
    """
    自动构建「部首字符 → 普通汉字」映射 (不手写词典, 导入时生成一次)。

    背景: 台本里混入了长得像汉字但码位不同的「部首字符」, UniDic/pykakasi
          均无法识别, 会当成未知字整行读错。分两个区处理:

      1. 康熙部首 U+2F00-2FD5 (如 ⼈ U+2F08): Unicode 官方有 NFKC 映射,
         normalize('NFKC') 即可还原 → 人。此处仅用它来建「部首名 → 汉字」索引。
      2. CJK部首补充 U+2E80-2EF3 (如 ⻑ U+2ED1、⻲ U+2EF2): NFKC **不处理**,
         必须自建映射。做法是用 Unicode 字符名与康熙部首对齐:
             'CJK RADICAL LONG ONE'          → 剥修饰词 → 'LONG'   → 長
             'CJK RADICAL J-SIMPLIFIED TURTLE' → 剥修饰词 → 'TURTLE' → 龜
    """
    # 1) 借 NFKC 建立「康熙部首名 → 普通汉字」索引
    kangxi: "dict[str, str]" = {}
    for cp in range(0x2F00, 0x2FD6):
        ch = chr(cp)
        try:
            name = unicodedata.name(ch)
        except ValueError:
            continue
        if not name.startswith('KANGXI RADICAL '):
            continue
        target = unicodedata.normalize('NFKC', ch)
        if len(target) == 1 and target != ch:
            kangxi[name[len('KANGXI RADICAL '):]] = target

    # 2) 部首补充区: 剥掉字形修饰词后按名字匹配康熙部首
    #    (修饰词表示同一部首的异体/简化/变体写法, 语义上是同一个字)
    prefixes = ('J-SIMPLIFIED ', 'C-SIMPLIFIED ', 'SIMPLIFIED ', 'KANGXI ')
    suffixes = (' ONE', ' TWO', ' THREE', ' FOUR', ' FIVE', ' SIX')
    mapping: "dict[str, str]" = {}
    for cp in range(0x2E80, 0x2EF4):
        ch = chr(cp)
        try:
            name = unicodedata.name(ch)
        except ValueError:
            continue
        if not name.startswith('CJK RADICAL '):
            continue
        key = name[len('CJK RADICAL '):]
        for p in prefixes:
            if key.startswith(p):
                key = key[len(p):]
                break
        for s in suffixes:
            if key.endswith(s):
                key = key[:-len(s)]
                break
        target = kangxi.get(key)
        if target:
            mapping[ch] = target

    # 3) 日本简化字形修正: 名字带 J-SIMPLIFIED 的部首本身即日本字形,
    #    但上一步按部首名匹配会落到康熙繁体 (旧字体), UniDic 读不出。
    #    依据 Unicode 名的 J-SIMPLIFIED 客观标记, 改指日本新字体。
    #    (⻲→龜 会让 UniDic 输出 None, 改 亀 后「亀頭」正常读作 きとう)
    shinjitai = {'齊': '斉', '齒': '歯', '龍': '竜', '龜': '亀'}
    for cp in range(0x2E80, 0x2EF4):
        ch = chr(cp)
        try:
            name = unicodedata.name(ch)
        except ValueError:
            continue
        if 'J-SIMPLIFIED' in name and ch in mapping:
            mapping[ch] = shinjitai.get(mapping[ch], mapping[ch])
    return mapping


# 部首补充区映射 (康熙部首区交给 NFKC, 无需入表)
_RADICAL_MAP = _build_radical_map()


# MMS_FA 词表外的日语系字符处理表 (见 RubyAnnotator._strip_unmappable_kana)
#   · 合字假名 ヷヸヹヺ (VA/VI/VE/VO): 转写为等价的 ヴ+小写元音, 保住读音
#   · 迭字符 ゝゞヽヾ: 语义是"重复前一字符", 无独立读音 → 删除 (映射为空串)
#   · 未分配码位 U+3040/U+3097/U+3098: 无读音 → 删除
_UNMAPPABLE_KANA = {
    '\u30F7': '\u30F4\u30A1',   # ヷ → ヴァ (va)
    '\u30F8': '\u30F4\u30A3',   # ヸ → ヴィ (vi)
    '\u30F9': '\u30F4\u30A7',   # ヹ → ヴェ (ve)
    '\u30FA': '\u30F4\u30A9',   # ヺ → ヴォ (vo)
    '\u309D': '',               # ゝ 平假名迭字符
    '\u309E': '',               # ゞ 平假名浊音迭字符
    '\u30FD': '',               # ヽ 片假名迭字符
    '\u30FE': '',               # ヾ 片假名浊音迭字符
    '\u3040': '',               # 未分配
    '\u3097': '',               # 未分配
    '\u3098': '',               # 未分配
}





class RubyAnnotator:
    """
    日文汉字注音器 v2
    ────────────────
    主引擎: fugashi + UniDic (词级分词 + 读音)
    回退:   pykakasi (逐字)
    预清洗: NFKC 规范化 + 浊音假名修正 + 波浪号转换
    已验证修正: 极小白名单, 仅覆盖人工确认过的 UniDic 字典数据错 (非异读/非正则)
    """

    def __init__(self, verbose: bool = False, strip_inline_readings: bool = False):
        self.verbose = verbose
        self.strip_inline_readings = strip_inline_readings
        self._tagger = None
        self.fugashi_error = None
        self._pykakasi = None
        self._yomikata = None          # 懒加载 yomikata dBert
        self._yomikata_loaded = False
        self._heteronyms = None        # 懒加载异读词表 (surface 集合)
        self._init_fugashi()

    # ── 初始化 ──────────────────────────────────

    def _init_fugashi(self) -> None:
        """尝试加载 fugashi, 失败则标记为 None 并显式告警。"""
        try:
            import fugashi
            self._tagger = fugashi.Tagger()
            self.fugashi_error = None
            if self.verbose:
                print("[RubyAnnotator] 主引擎: fugashi + UniDic", file=sys.stderr)
        except Exception as e:
            self._tagger = None
            self.fugashi_error = f"{type(e).__name__}: {e}"
            msg = (
                f"[RubyAnnotator] ⚠ fugashi/UniDic 初始化失败 ({self.fugashi_error})，"
                "已降级为 pykakasi 逐字注音（注音精度将下降）"
            )
            logger.warning(msg)
            try:
                print(msg, file=sys.stderr)
            except Exception:
                pass
        self._ensure_pykakasi()

    def _ensure_pykakasi(self) -> None:
        """确保 pykakasi 可用"""
        if self._pykakasi is not None:
            return
        try:
            import pykakasi
            self._pykakasi = pykakasi.kakasi()
        except ImportError as e:
            raise RuntimeError("pykakasi 未安装，无法执行日文注音。请运行: pip install pykakasi") from e

    @property
    def has_fugashi(self) -> bool:
        return self._tagger is not None

    # ── 文本规范化 ──────────────────────────────

    @staticmethod
    def normalize(text: str) -> str:
        """
        预处理: 解决 G2P 引擎 (pykakasi/fugashi/UniDic) 会报错或错读的输入。
        纯字符串扫描, 不依赖正则。
        """
        # 0. 部首字符 → 普通汉字 (⻑→長、⻲→龜)
        #    CJK部首补充区 U+2E80-2EF3 无 NFKC 映射, 必须先手动替换;
        #    康熙部首区 U+2F00-2FD5 (⼈→人) 由下一步 NFKC 自动处理。
        text = RubyAnnotator._normalize_radicals(text)

        # 1. NFKC 规范化 → 合并 compatibility chars (康熙部首、CJK兼容汉字、全角英数等)
        text = unicodedata.normalize('NFKC', text)

        # 2. 剥离残留的非标准浊点 (U+3099/U+309A combining)
        text = text.translate(str.maketrans('', '', '\u3099\u309A'))

        # 2.5 NFKC 将 U+309B(spacing) 映射为 U+0020+U+3099, 剥离后剩孤儿空格
        #     → 删除『假名 + 空格 + (假名/汉字/{)』之间的孤儿空格
        text = RubyAnnotator._strip_orphan_spaces(text)

        # 3. 波浪号 〜 → 长音符 ー (假名后) 或删除 (孤立)
        text = RubyAnnotator._normalize_wavedash(text)

        # 4. 连续促音截断 (CTC 数字约束: max 3)
        text = RubyAnnotator._truncate_sokuon(text)

        # 5. 剥离 MMS_FA 词表外的日语系字符 (迭代符/合字/未分配码位)
        #    这些字符 NFKC 不处理, 也不是 kana 区间内的可转写假名, 会原样漏进
        #    romaji token 列表 (如 ゞ U+309E), 而令牌表仅含 a-z 与 ' * - ,
        #    下游 tokenizer 直接 KeyError / 产出未知音素污染对齐标签。
        text = RubyAnnotator._strip_unmappable_kana(text)

        return text.strip()

    @staticmethod
    def _strip_unmappable_kana(text: str) -> str:
        """剥离无法转写为罗马音、且不在 MMS_FA 词表内的日语系字符。

        这些字符 NFKC 不处理, 也不属于可转写的假名区间, 会原样漏进 romaji
        token 列表; 而 MMS_FA 字符表仅含 a-z 与 ' * - , 下游会产出未知音素
        污染对齐标签。

        故意不使用 NFD 分解: NFD 会把规范浊音假名 (が→か+U+3099) 一并拆开,
        后续剥离组合浊点将丢失浊音, 破坏正常读音。此处只做显式映射:
          · 合字假名 ヷヸヹヺ (VA/VI/VE/VO) → 等价的 ヴ+小写元音
          · 迭字符 ゝゞヽヾ 与未分配码位 U+3040/U+3097/U+3098 → 删除
        """
        if not any(ch in _UNMAPPABLE_KANA for ch in text):
            return text
        return ''.join(_UNMAPPABLE_KANA.get(ch, ch) for ch in text)

    @staticmethod
    def _normalize_radicals(text: str) -> str:
        """CJK部首补充区 (U+2E80-2EF3) 部首字符 → 普通汉字"""
        if not _RADICAL_MAP:
            return text
        return ''.join(_RADICAL_MAP.get(ch, ch) for ch in text)

    @staticmethod
    def _strip_orphan_spaces(text: str) -> str:
        """删除『假名 + 空格 + (假名/汉字/{)』之间的孤儿空格"""
        out: "list[str]" = []
        n = len(text)
        for i, ch in enumerate(text):
            if ch == ' ' and i > 0 and i + 1 < n:
                prev, nxt = text[i - 1], text[i + 1]
                if (RubyAnnotator._is_kana(prev)
                        and (RubyAnnotator._is_kana(nxt)
                             or RubyAnnotator._is_kanji(nxt)
                             or nxt == '{')):
                    continue  # 删除孤儿空格
            out.append(ch)
        return ''.join(out)

    @staticmethod
    def _normalize_wavedash(text: str) -> str:
        """保留所有 〜 / ～ / ~ 等波浪号与长音符，不再截断或删除"""
        return text

    @staticmethod
    def _truncate_sokuon(text: str) -> str:
        """连续促音 (っ/ッ) 超过 3 个则截断 (CTC 数字约束)"""
        out: "list[str]" = []
        run = 0
        for ch in text:
            if ch == '\u3063' or ch == '\u30C3':
                if run < 3:
                    out.append(ch)
                    run += 1
                # 超过 3 个的促音丢弃
            else:
                out.append(ch)
                run = 0
        return ''.join(out)

    # ── 已验证修正 (解耦独立配置文件: overrides.json) ──
    # 用户可在 furigana/overrides.json 中维护人名、生造词、专有注音白名单。
    #
    # ⚠ 下方两个内置字典是**兜底**，仅当 overrides.json 缺失该键时才生效：
    #     最终值 = 内置值 → 被 json 的 update() 覆盖
    #   因此改这里对已存在于 json 的词**不会有任何效果**。要改注音请直接改
    #   overrides.json（内置仅保留 json 中没有的键）。
    @staticmethod
    def _load_overrides():
        base_dir = os.path.dirname(os.path.abspath(__file__))
        json_path = os.path.join(base_dir, "overrides.json")
        # 仅保留 json 中不存在的兜底项。
        # 注意：绝不收录单字键（如 "搾": "しぼ" 会把 搾乳(さくにゅー) 劈成 {搾|しぼ}{乳|にゅー}），
        # 仅对 UniDic 实测误读的动词屈折形（搾る→シメル）做多字词级修正。
        words = {
            "搾る": "しぼる",
            "搾っ": "しぼっ",
            "搾ら": "しぼら",
            "搾れ": "しぼれ",
        }
        phrases = {}
        load_warning = None
        if os.path.isfile(json_path):
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if not isinstance(data, dict):
                    raise ValueError(f"overrides.json 根节点必须为 JSON 对象，实际为 {type(data).__name__}")
                if "words" in data:
                    if isinstance(data["words"], dict):
                        words.update(data["words"])
                    else:
                        raise ValueError("overrides.json 的 words 字段必须为对象")
                if "phrases" in data:
                    if isinstance(data["phrases"], dict):
                        phrases.update(data["phrases"])
                    else:
                        raise ValueError("overrides.json 的 phrases 字段必须为对象")
            except Exception as e:
                load_warning = f"[RubyAnnotator] ⚠ 读取 overrides.json ({json_path}) 失败: {type(e).__name__}: {e}"
                logger.warning(load_warning)
                try:
                    print(load_warning, file=sys.stderr)
                except Exception:
                    pass
        return words, phrases, load_warning

    _VERIFIED_OVERRIDES, _VERIFIED_PHRASE_OVERRIDES, _OVERRIDES_WARNING = _load_overrides()

    # ── 代词默认读法覆盖 (词级, 安全不误伤复合词) ──
    _PRONOUN_OVERRIDES = {
        "私": "ワタシ",
    }

    @classmethod
    def _build_verified_override_pattern(cls):
        """合并 phrases 与 words，按最长优先构建单遍匹配正则与替换表。

        单遍最长优先彻底杜绝两类历史 Bug：
          1) 短词抢先替换破坏长词（如 開帳 先把 御開帳 改成 御{開帳|...}）；
          2) words 与 phrases 重叠产生双层嵌套花括号（如 風魔法 -> {{風|かぜ}{魔法|まほー}|かぜまほー}）；
          3) 单字词在分词前劈裂复合词（单字 words 不参与预替换）。
        """
        repl_map = {}
        for surf, read in cls._VERIFIED_OVERRIDES.items():
            if surf and read and len(surf) >= 2:
                repl_map[surf] = "{%s|%s}" % (surf, read)
        # phrases 优先级高于 words（结构更细，如 {風|かぜ}{魔法|まほー}）
        for phrase, ruby in cls._VERIFIED_PHRASE_OVERRIDES.items():
            if phrase and ruby and len(phrase) >= 2:
                repl_map[phrase] = ruby
        if not repl_map:
            return None, repl_map
        keys_sorted = sorted(repl_map.keys(), key=len, reverse=True)
        pat = re.compile("|".join(re.escape(k) for k in keys_sorted))
        return pat, repl_map

    @classmethod
    def _apply_verified_overrides(cls, text: str) -> str:
        """在注音前, 把人工确认过的 UniDic 字典数据错按最长优先单遍预注音, 绝不嵌套已有 {…|…}。"""
        pat, repl_map = cls._build_verified_override_pattern()
        if pat is None:
            return text
        out = []
        for part in cls._split_ruby(text):
            if cls._is_ruby_span(part):
                out.append(part)
                continue
            out.append(pat.sub(lambda m: repl_map[m.group(0)], part))
        return "".join(out)

    # ── 注音核心 ────────────────────────────────

    def annotate(self, text: str, use_yomikata: bool = True) -> str:
        """
        将日文文本转换为 {漢字|かな} 格式
        对已有注音的行直接返回原文
        """
        if not text or not text.strip():
            return text

        # 必须先 normalize 再判断是否需要注音:
        # 部首字符 (⼈ U+2F08 / ⻑ U+2ED1) 不在 _has_kanji 的 CJK 区间内,
        # 若先判断会被当作「纯假名行」跳过注音, 归一后的裸汉字将漏注。
        text = self.normalize(text)

        # Some subtitle/script sources store furigana as unmarked trailing kana
        # (私たし, 身体んたい, 沖縄きなわ).  Feeding both the kanji reading and
        # that suffix to CTC duplicates phonemes.  The cleanup is opt-in until a
        # caller has identified this source format.
        if self.strip_inline_readings and self._tagger:
            text = self._strip_inline_reading_suffixes(text)

        # 纯假名/英文/标点行无需注音 (normalize 已完成清洗: 部首/NFKC/浊点/〜/
        # 全角/超长促音), 否则残留字符会产出 MMS_FA vocab 外非法 token。
        if not self._needs_ruby(text):
            return text

        # 已验证修正: 覆盖人工确认过的 UniDic 字典数据错 (整词/词组级)
        text = self._apply_verified_overrides(text)

        # 记录注音前已显式存在的 {surface|reading}（包括台本原作者手写与 verified_overrides），
        # 防止 yomikata 异读层覆盖掉已有显式注音。
        protected_occ = self._collect_ruby_occurrences(text)
        # 按已有 ruby 标记分段, 只对非 ruby 片段注音
        result = self._annotate_mixed(text)
        # 孤立的 ASR word timestamp 没有可供 dBert 消歧的句子上下文。
        # 调用方可关闭该层；默认值保持现有台本流程的行为。
        return (
            self._apply_yomikata(text, result, protected_occurrences=protected_occ)
            if use_yomikata
            else result
        )

    def _strip_inline_reading_suffixes(self, text: str) -> str:
        """Remove unmarked kana suffixes that repeat a kanji token's reading.

        At least two kana must match the tail of the reading.  This deliberately
        avoids one-kana guesses such as ``物の`` where ``の`` is a real particle.
        Existing ``{漢字|かな}`` spans are handled before this method by the
        mixed annotator and are left untouched here.
        """
        if not text or "{" in text:
            return text
        replacements = []
        pos = 0
        for word in self._tagger(text):
            surface = word.surface
            start = text.find(surface, pos) if surface else pos
            if start < 0:
                start = pos
            end = start + len(surface)
            pos = end
            if not surface or not self._has_kanji(surface) or end >= len(text):
                continue
            if surface in self._VERIFIED_OVERRIDES:
                reading = self._VERIFIED_OVERRIDES[surface]
            elif surface in self._PRONOUN_OVERRIDES:
                reading = self._kata_to_hira(self._PRONOUN_OVERRIDES[surface])
            else:
                reading_raw = self._get_fugashi_reading(word)
                if reading_raw is None:
                    continue
                reading = self._kata_to_hira(reading_raw)

            # A token may have a more appropriate pronunciation for this source
            # in its kana field or pykakasi.  Keep each candidate only for
            # matching; use the candidate that actually matched in the ruby.
            match_readings = [reading]
            if surface not in self._VERIFIED_OVERRIDES and surface not in self._PRONOUN_OVERRIDES:
                kana = getattr(getattr(word, "feature", None), "kana", None)
                if kana:
                    kana = self._kata_to_hira(kana)
                    if kana not in match_readings:
                        match_readings.append(kana)
                self._ensure_pykakasi()
                fallback = "".join(item.get("hira", "") for item in self._pykakasi.convert(surface))
                if fallback and fallback not in match_readings:
                    match_readings.append(fallback)
            j = end
            while j < len(text) and self._is_kana(text[j]):
                j += 1
            run = text[end:j]
            if len(run) < 2:
                continue
            matched = 0
            matched_reading = None
            # 只认「整个假名串 == 读音尾」为未标记读音后缀。原实现拿 run 的
            # 前缀逐个 size 去凑读音尾，会把真实助词/名词误当读音吞掉：
            #   女の子のこと -> run=のこと，size=2 的 のこ 恰是 おんなのこ 的后缀
            #   -> のこと 被吞成 と。放宽前缀匹配是这类假阳性的根源。
            matched_reading = next((item for item in match_readings if item.endswith(run)), None)
            if matched_reading is not None:
                matched = len(run)
            if matched:
                replacements.append(
                    (start, end + matched, self._format_ruby(surface, matched_reading)))
        if not replacements:
            return text
        out = []
        cursor = 0
        for start, end, replacement in replacements:
            if start < cursor:
                continue
            out.append(text[cursor:start])
            out.append(replacement)
            cursor = end
        out.append(text[cursor:])
        return "".join(out)

    def _needs_ruby(self, text: str) -> bool:
        """文本是否含有需要注音的汉字 (已有 {kanji|kana} 的片段由 _annotate_mixed 保留)"""
        return self._has_kanji(text)

    def _annotate_mixed(self, text: str) -> str:
        """
        将文本按已有 {kanji|kana} 分段:
         - 已有注音的片段 => 原样保留
         - 无注音的片段   => 送入引擎 (fugashi/pykakasi)
        """
        parts = self._split_ruby(text)
        engine = self._annotate_fugashi if self._tagger else self._annotate_pykakasi

        result: "list[str]" = []
        for part in parts:
            if self._is_ruby_span(part):
                result.append(part)        # 已有注音 → 保留
            elif part:
                result.append(engine(part))  # 非注音片段 → 注音
        return ''.join(result)

    # ── yomikata 异读词消歧层 (模型驱动, 不手写词典) ──────────

    @classmethod
    def _collect_ruby_occurrences(cls, text: str) -> "set[tuple[str, int]]":
        """收集 text 中所有已有 {surface|reading} 对应的 (surface, 出现序号)。

        按纯文本视角统计同一 surface 的出现次序，用于保护原作者手写或
        verified_overrides 注入的注音不被后续 yomikata 覆盖。
        """
        protected: "set[tuple[str, int]]" = set()
        if "{" not in text:
            return protected
        # 先提取已有 ruby 片段及其在纯文本中的起止位置
        plain_parts = []
        ruby_spans = []  # (plain_start, plain_end, surf)
        cur = 0
        for part in cls._split_ruby(text):
            if cls._is_ruby_span(part):
                surf = part[1:-1].split("|", 1)[0]
                ruby_spans.append((cur, cur + len(surf), surf))
                plain_parts.append(surf)
                cur += len(surf)
            else:
                plain_parts.append(part)
                cur += len(part)
        if not ruby_spans:
            return protected
        plain = "".join(plain_parts)
        for p_st, _p_en, surf in ruby_spans:
            if not surf:
                continue
            # 计算该 surface 在纯文本中第几次出现
            occ = 0
            pos = 0
            while True:
                idx = plain.find(surf, pos)
                if idx == -1 or idx >= p_st:
                    break
                occ += 1
                pos = idx + len(surf)
            protected.add((surf, occ))
        return protected

    _YOMI_LONG_O_RE = re.compile(r"([おこごそぞとどのほぼぽもよろょ])う")
    _YOMI_LONG_U_RE = re.compile(r"([うくぐすずつづぬふぶぷむゆるゅ])う")

    @classmethod
    def _to_pron_long_vowels(cls, surface: str, reading: str) -> str:
        """将纯汉字词的 yomikata 假名形长音（おう/ゅう 等）转为发音形 ー，避免拆出多余 う。"""
        if not reading or any(cls._is_kana(ch) for ch in surface):
            return reading
        r = cls._YOMI_LONG_O_RE.sub(r"\1ー", reading)
        r = cls._YOMI_LONG_U_RE.sub(r"\1ー", r)
        return r

    def _apply_yomikata(self, text: str, ruby: str, protected_occurrences=None) -> str:
        """用 yomikata (dBert) 对异读词做上下文消歧, 仅覆盖对应 {surface|...} 片段的读音。
        其余词与已有显式注音完全保留, 不污染。"""
        hetero = self._get_heteronyms()
        plain = self._strip_ruby(text)
        # 无任意异读词则跳过模型调用
        if not any(w in plain for w in hetero):
            return ruby
        # Loading dBert is expensive.  Do it only after the cheap lexicon test
        # proves that this text actually contains an ambiguous surface.
        yk = self._get_yomikata()
        try:
            yomi = yk.furigana(plain)
        except Exception as e:
            raise RuntimeError(
                "yomikata dBert 推理失败；为避免静默回退到 UniDic，已终止注音"
            ) from e
        pairs = self._extract_yomi_pairs(yomi)
        if not pairs:
            return ruby
        return self._merge_yomi(ruby, pairs, protected_occurrences=protected_occurrences)

    def _get_yomikata(self):
        """懒加载 yomikata dBert；加载失败时明确终止，禁止静默回退。"""
        if self._yomikata_loaded:
            if self._yomikata is None:
                raise RuntimeError("yomikata dBert 此前加载失败")
            return self._yomikata
        self._yomikata_loaded = True
        try:
            # NumPy 2.x removed aliases still imported by the current
            # yomikata/transformers dependency chain.
            # 原为三处重复副本之一，已统一到 np_compat（幂等，可安全叠加调用）。
            # np_compat 位于项目根目录（本文件在 furigana/ 子目录），
            # 正常由 GUI 启动时加入 sys.path；此处补一次回退，
            # 保证本模块被单独导入时也能找到。
            try:
                import fa_asmr.core.np_compat as np_compat
            except ImportError:
                import os as _os
                import sys as _sys
                _sys.path.insert(
                    0, _os.path.dirname(_os.path.dirname(
                        _os.path.abspath(__file__))))
                import fa_asmr.core.np_compat as np_compat
            np_compat.apply()
            # yomikata hardcodes rotating logs under site-packages/logs.
            # Redirect those handlers to the writable application directory
            # so importing dBert never depends on package-directory access.
            import logging.config
            logs_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "logs")
            os.makedirs(logs_dir, exist_ok=True)
            original_dict_config = logging.config.dictConfig

            def _app_log_dict_config(config):
                local_config = dict(config)
                local_config["handlers"] = {
                    name: dict(handler)
                    for name, handler in config.get("handlers", {}).items()
                }
                for name, handler in local_config.get("handlers", {}).items():
                    if "filename" in handler:
                        handler["filename"] = os.path.join(
                            logs_dir, os.path.basename(str(handler["filename"])))
                original_dict_config(local_config)

            logging.config.dictConfig = _app_log_dict_config
            try:
                # 补丁必须覆盖 dBert() 构造：权重 JSON 是在构造期的 load() 里读的
                with _patch_yomikata_encoding():
                    from yomikata.dbert import dBert
                    self._yomikata = dBert()
            finally:
                logging.config.dictConfig = original_dict_config
        except Exception as e:
            self._yomikata = None
            raise RuntimeError(
                "yomikata dBert 加载失败；为避免静默回退到 UniDic，已终止注音"
            ) from e
        return self._yomikata

    def release_gpu(self):
        """释放 yomikata dBert (常驻 CUDA) 与 CUDA 缓存。一条音频注完台本后调用。"""
        self._yomikata = None
        self._yomikata_loaded = False
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            logger.warning("[RubyAnnotator] 释放 CUDA 缓存失败: %s: %s", type(e).__name__, e)

    def _get_heteronyms(self):
        """懒加载 yomikata 自带异读词表 (surface 集合), 仅用于是否调用模型的快速判断。"""
        if self._heteronyms is None:
            try:
                import json
                import yomikata
                p = os.path.join(os.path.dirname(yomikata.__file__), 'config', 'heteronyms.json')
                with open(p, encoding='utf-8') as f:
                    loaded = set(json.load(f).keys())
            except Exception as e:
                # 失败时不污染 self._heteronyms，确保后续调用不会静默跳过 dBert
                raise RuntimeError(
                    "无法加载 yomikata 异读词表；为避免静默跳过 dBert，已终止注音"
                ) from e
            self._heteronyms = loaded
        return self._heteronyms

    @staticmethod
    def _strip_ruby(s: str) -> str:
        """去掉文本中的 {汉字|假名}, 只保留汉字表面形 (供 yomikata 吃纯文本)。手动扫描。"""
        out = []
        i, n = 0, len(s)
        while i < n:
            c = s[i]
            if c == '{':
                j = s.find('}', i)
                if j == -1:
                    out.append(c)
                    i += 1
                    continue
                inner = s[i + 1:j]
                surf = inner.split('|')[0] if '|' in inner else inner
                out.append(surf)
                i = j + 1
            else:
                out.append(c)
                i += 1
        return ''.join(out)

    @staticmethod
    def _extract_yomi_pairs(yomi: str):
        """从 yomikata 输出 (如 {表/おもて} 或 {表:おもて}) 提取有序 (surface, reading)。
        跳过无读音的畸形输出 (如 {一日}, <OTHER> 弃权)。"""
        pairs = []
        i, n = 0, len(yomi)
        while i < n:
            if yomi[i] == '{':
                j = yomi.find('}', i)
                if j == -1:
                    break
                inner = yomi[i + 1:j]
                if '/' in inner:
                    surf, read = inner.split('/', 1)
                elif ':' in inner:
                    surf, read = inner.split(':', 1)
                else:
                    surf, read = inner, ''
                if surf and read:
                    pairs.append((surf, read))
                i = j + 1
            else:
                i += 1
        return pairs

    # 平假名 → 所属段 (用于把 ー 展开为等价的长音假名)
    _VOWEL_ROWS = (
        ('あぁかがさざただなはばぱまゃやらわ', 'あ'),
        ('いぃきぎしじちぢにひびぴみり', 'い'),
        ('うぅくぐすずつづぬふぶぷむゅゆるゔ', 'う'),
        ('えぇけげせぜてでねへべぺめれ', 'え'),
        ('おぉこごそぞとどのほぼぽもょよろを', 'お'),
    )
    _LONG_CHAR = {'あ': 'あ', 'い': 'い', 'う': 'う', 'え': 'い', 'お': 'う'}

    @classmethod
    def _expand_macron(cls, s: str) -> str:
        """把发音形长音 ー 展开为等价的长音假名 (きょー → きょう)。

        仅用于比较两种写法的读音是否等价, 不用于产出注音。
        """
        vowel = {}
        for chars, v in cls._VOWEL_ROWS:
            for c in chars:
                vowel[c] = v
        out = []
        i, n = 0, len(s)
        while i < n:
            c = s[i]
            if i + 1 < n and s[i + 1] in 'ゃゅょぁぃぅぇぉ':
                out.append(s[i:i + 2])
                i += 2
                continue
            if c == 'ー' and out:
                v = vowel.get(out[-1][-1])
                out.append(cls._LONG_CHAR.get(v, 'ー'))
            else:
                out.append(c)
            i += 1
        return ''.join(out)

    @classmethod
    def _merge_yomi(cls, ruby: str, pairs, protected_occurrences=None):
        """按 surface 把 yomikata 的读音覆盖进 UniDic 的 {surface|...} 片段。
        用 per-surface 队列, 同词多次出现依次消费, 未在 ruby 中出现则忽略 (不污染)。
        已受保护（原作者手写或 verified_overrides 预注入）的片段绝不覆盖；
        采纳 yomikata 异读时自动转为发音形长音（おう/ゅう → ー）。
        """
        q = defaultdict(deque)
        for surf, read in pairs:
            q[surf].append(read)
        seen_counts = defaultdict(int)
        prot = protected_occurrences or set()
        out = []
        i, n = 0, len(ruby)
        while i < n:
            if ruby[i] == '{':
                j = ruby.find('}', i)
                if j == -1:
                    out.append(ruby[i:])
                    break
                inner = ruby[i + 1:j]
                if '|' in inner:
                    surf, uni_read = inner.split('|', 1)
                    occ = seen_counts[surf]
                    seen_counts[surf] = occ + 1
                    dq = q.get(surf)
                    if dq:
                        yomi_read = dq.popleft()
                        if (surf, occ) in prot:
                            out.append(ruby[i:j + 1])
                        elif cls._expand_macron(uni_read) == yomi_read:
                            out.append(ruby[i:j + 1])
                        else:
                            norm_yomi = cls._to_pron_long_vowels(surf, yomi_read)
                            out.append('{%s|%s}' % (surf, norm_yomi))
                    else:
                        out.append(ruby[i:j + 1])
                else:
                    out.append(ruby[i:j + 1])
                i = j + 1
            else:
                out.append(ruby[i])
                i += 1
        return ''.join(out)

    @staticmethod
    def _is_ruby_span(part: str) -> bool:
        """判断片段是否为完好的 {kanji|kana} 注音片段"""
        return bool(part) and part[0] == '{' and part[-1] == '}' and '|' in part[1:-1]

    @staticmethod
    def _split_ruby(text: str) -> "list[str]":
        """
        将文本切成 [非注音片段, 注音片段{...|...}, 非注音片段, ...]。
        不用正则: 手动扫描花括号配对。
        """
        parts: "list[str]" = []
        buf: "list[str]" = []
        i, n = 0, len(text)
        while i < n:
            c = text[i]
            if c == '{':
                end = i + 1
                depth = 1
                while end < n and depth > 0:
                    if text[end] == '{':
                        depth += 1
                    elif text[end] == '}':
                        depth -= 1
                    end += 1
                span = text[i:end]
                if depth == 0 and '|' in span[1:-1]:
                    if buf:
                        parts.append(''.join(buf))
                        buf = []
                    parts.append(span)
                    i = end
                    continue
                buf.append(c)
                i += 1
            else:
                buf.append(c)
                i += 1
        if buf:
            parts.append(''.join(buf))
        return parts

    # ── fugashi 注音 ────────────────────────────

    def _annotate_fugashi(self, text: str) -> str:
        """
        使用 fugashi 分词 → 词条读音 → {kanji|kana} 输出
        """
        words = list(self._tagger(text))
        if not words:
            return self._annotate_pykakasi(text)

        output_parts: "list[str]" = []
        pos = 0

        for word in words:
            surface = word.surface
            start = text.find(surface, pos) if surface else pos

            # 输出词间非词条字符 (标点、空格等)
            if start > pos:
                output_parts.append(text[pos:start])

            # 获取读音
            reading = self._get_fugashi_reading(word)
            # 2 字「单汉字 + っ/ッ」异常动词猜词修复：
            # 如 固っ 被 UniDic 整体切成 2 字动词(lemma='固まる', 读音 'カタマッ')，
            # 凭空多出原文不存在的送假名 'ま'；若该汉字+い是完整形容词(固い→かたい)，
            # 则按形容词感叹词干还原为 {固|かた}っ。
            if (
                reading is not None
                and len(surface) == 2
                and self._has_kanji(surface[0])
                and surface[1] in ("っ", "ッ")
            ):
                lemma = getattr(getattr(word, "feature", None), "lemma", None) or ""
                if len(lemma) >= 3 and lemma[0] == surface[0]:
                    adj_stem = self._probe_adj_stem(surface[0])
                    if adj_stem is not None:
                        output_parts.append(self._format_ruby(surface[0], adj_stem) + surface[1])
                        pos = start + len(surface)
                        continue

            # ASMR 延音/促音断词还原：
            #   1) 汉字 + [ー～〜~]+ + 假名（如 固～くして / 固ーくして / 気持ち良～く / 長～い）：
            #      去掉中间延音符送入 UniDic 试探，还原完整形容词/动词/副词词干读音；
            #   2) 孤立单汉字 + っ（如 固っ！ / 深っ！ / 聞かっ / 聞っ）：
            #      先试探形容词词干（汉字+い），再试探动词连用/未然词干，修正 UniDic 误取词典形/古语形。
            if reading is not None and len(surface) == 1 and self._has_kanji(surface):
                repaired = self._repair_asmr_broken_stem(text, start, surface, word, reading)
                if repaired is not None:
                    reading = repaired
                elif surface == "何" and reading == "ナン":
                    fixed_nani = self._fix_nani_reading(text, start + len(surface))
                    if fixed_nani is not None:
                        reading = fixed_nani

            # 代词默认读法覆盖(词级, 不误伤复合词: 私生活/私事 等 surface≠'私' 不命中)
            if reading is not None and surface in self._PRONOUN_OVERRIDES:
                reading = self._PRONOUN_OVERRIDES[surface]
            if reading is None:
                # fugashi 无法读取 → 回退 pykakasi
                output_parts.append(self._annotate_pykakasi(surface))
            else:
                # 转换片假名读音 → 平假名
                reading_hira = self._kata_to_hira(reading)
                # 修正 UniDic 已知的不稳定读音 (仅精确匹配 surface, 不影响复合词)
                reading_hira = self._apply_reading_fix(surface, reading_hira)
                output_parts.append(self._format_ruby(surface, reading_hira))

            pos = start + len(surface)

        # 尾部剩余
        if pos < len(text):
            output_parts.append(text[pos:])

        return ''.join(output_parts)

    # 四つ仮名: pron(発音形) 会把 ヅ/ヂ 表音化为 ズ/ジ, 需借 kana(仮名形) 还原正字法
    _YOTSUGANA_RESTORE = {('ズ', 'ヅ'), ('ジ', 'ヂ')}

    @classmethod
    def _restore_yotsugana(cls, pron: str, kana: str) -> str:
        """
        UniDic 的 pron 是「発音形」(妖魔→ヨーマ, 続け→ツズケ),
        kana 是「仮名形」(妖魔→ヨウマ, 続け→ツヅケ)。

        pron 把长音写作 ー, 下游 sylla_split 会将 ー 并入前一音节
        (よーま→[よー,ま]), 比 kana 的 ようま→[よ,う,ま] 少一个虚假 token,
        对强制对齐更有利 → 长音必须保留 pron 的写法。

        但 pron 同时把 ヅ/ヂ 合并成了 ズ/ジ (四つ仮名), 属正字法丢失
        (続け→ツズケ, 鼻血→ハナジ) → 逐位对照 kana 还原。

        仅在两者等长时逐位比较, 且只还原四つ仮名;
        其余差异 (助词 ハ→ワ 等发音层修正) 一律保持 pron。
        """
        if not kana or len(pron) != len(kana):
            return pron
        chars = list(pron)
        for i, (p, k) in enumerate(zip(pron, kana)):
            if p != k and (p, k) in cls._YOTSUGANA_RESTORE:
                chars[i] = k
        return ''.join(chars)

    def _get_fugashi_reading(self, word) -> "str | None":
        """从 fugashi 词条提取读音 (片假名)
        优先级: pron(表层读法) > lForm(词条读法) > kana"""
        try:
            feat = word.feature
            # pron=表层发音 (开い→ヒライ), lForm=词典形 (开い→ヒラク)
            # UniDic 未知字段会返回字面 '*' 或 'None'，必须排除以防泄露进对齐标签
            def _valid_val(v):
                return bool(v) and v != '*' and v != 'None'

            pron = getattr(feat, 'pron', None)
            kana = getattr(feat, 'kana', None)
            if _valid_val(pron):
                return self._restore_yotsugana(pron, kana if _valid_val(kana) else '')
            lform = getattr(feat, 'lForm', None)
            if _valid_val(lform):
                return lform
            if _valid_val(kana):
                return kana
        except Exception as e:
            logger.warning("[RubyAnnotator] 提取 fugashi feature 属性失败 (%r): %s: %s", getattr(word, 'surface', ''), type(e).__name__, e)

        # 回退: 按索引提取 (兼容旧格式)
        #   str(word.feature) 是 UnidicFeatures29 的 repr, 未取到的字段渲染为
        #   裸 None (如 " pron=None"), 经 split('=')[-1] 会得到字符串 'None'。
        #   若原样返回, 调用方的 `reading is None` 判断失效, 下游按字面拆成
        #   N-o-n-e 四个音素污染对齐标签。必须显式识别并继续尝试其它索引。
        try:
            feats = str(word.feature).split(',')
            for idx in (9, 7, 6):
                if len(feats) <= idx or not feats[idx]:
                    continue
                val = feats[idx].split('=')[-1].strip("'\"")
                if not val or val == '*' or val == 'None':
                    continue
                return val
        except Exception as e:
            logger.warning("[RubyAnnotator] 按索引回退提取 fugashi 读音失败 (%r): %s: %s", getattr(word, 'surface', ''), type(e).__name__, e)

        return None

    # ── UniDic 读音修正表 ────────────────────────
    # 仅保留真正需要硬性纠错的单义词 / ASMR 常见身体与高频专有词，
    # 严禁收录上下文多音字（如 中/出/来/力/日/年/他/分/何/方/君/者/間/空/一/本/発/生/腹 等），
    # 避免无条件覆盖 UniDic + yomikata 基于上下文判出的正确读音。
    _READING_FIX = {
        # ASMR 常见复合/熟字与四つ仮名修正
        "人妻": "ひとづま", "金玉": "きんたま", "中出": "なかだ",
        "間近": "まぢか", "数多": "あまた", "不足": "ふそく", "身近": "みぢか",
        # ASMR 常见身体/单字名词: UniDic 在标点前或孤立位置常误取音读 (如 舌、→ゼツ; 耳→ジ; 鼻→ビ)
        "身体": "からだ", "体": "からだ", "竿": "さお",
        "舌": "した", "耳": "みみ", "鏡": "かがみ", "汁": "しる",
        "鼻": "はな", "眉": "まゆ", "爪": "つめ", "肌": "はだ",
        "髪": "かみ", "首": "くび", "腕": "うで", "足": "あし",
        "手": "て", "目": "め", "顔": "かお", "指": "ゆび",
        "胸": "むね", "腰": "こし", "尻": "しり", "喉": "のど",
        "声": "こえ",
    }

    _PROLONG_CHARS = frozenset("ー～〜~")

    def _repair_asmr_broken_stem(self, text: str, start: int, surface: str, word, reading_kata: str) -> "str | None":
        """修复 ASMR 台本中延音符/促音插在汉字与送假名之间导致的 UniDic 断词错读。"""
        if self._tagger is None or surface in self._READING_FIX or surface in self._PRONOUN_OVERRIDES:
            return None
        end = start + len(surface)
        if end >= len(text):
            return None

        # ── 情况 1：汉字 + [ー～〜~]+ + 平假名（如 固～くして / 固ーくして / 長～い）──
        if text[end] in self._PROLONG_CHARS:
            j = end
            while j < len(text) and text[j] in self._PROLONG_CHARS:
                j += 1
            k = j
            while k < len(text) and 0x3041 <= ord(text[k]) <= 0x3096 and (k - j) < 5:
                k += 1
            if k > j:
                tail_hira = text[j:k]
                try:
                    probe_words = list(self._tagger(surface + tail_hira))
                except Exception:
                    probe_words = []
                if probe_words:
                    pw0 = probe_words[0]
                    psurf = pw0.surface
                    ppos = getattr(getattr(pw0, "feature", None), "pos1", None)
                    pread = self._get_fugashi_reading(pw0)
                    if (
                        pread
                        and psurf.startswith(surface)
                        and len(psurf) > 1
                        and ppos in ("形容詞", "動詞", "副詞")
                    ):
                        okuri_hira = psurf[1:]
                        pread_hira = self._kata_to_hira(pread)
                        if pread_hira.endswith(okuri_hira) and len(pread_hira) > len(okuri_hira):
                            return pread_hira[:-len(okuri_hira)]

        # ── 情况 2：单汉字紧跟 っ/ッ 或 假名+っ（如 固っ！ / 深っ！ / 聞かっ / 聞っ）──
        nxt = text[end]
        feat = getattr(word, "feature", None)
        pos1 = getattr(feat, "pos1", None)
        if nxt in ("っ", "ッ"):
            # 2a) 形容词感叹词干（固っ→かた、深っ→ふか、熱っ→あつ、痛っ→いた、重っ→おも）
            adj_stem = self._probe_adj_stem(surface)
            if adj_stem is not None:
                return adj_stem
            # 2b) 动词词干被 っ 截断导致 UniDic 返回终结形或连用形名词（如 聞っ→きく / unidic_lite 名詞「聞き」きき，均应为 き）
            if pos1 in ("動詞", "名詞"):
                rh = self._kata_to_hira(reading_kata)
                if len(rh) >= 2 and rh[-1] in "うくぐすずつぬぶむるいきぎしじちにちびみり":
                    try:
                        v_words = list(self._tagger(surface + "く"))
                    except Exception:
                        v_words = []
                    if len(v_words) == 1 and getattr(getattr(v_words[0], "feature", None), "pos1", None) == "動詞":
                        vr = self._get_fugashi_reading(v_words[0])
                        if vr:
                            vr_h = self._kata_to_hira(vr)
                            if vr_h.endswith("く") and len(vr_h) >= 2 and rh in (vr_h, vr_h[:-1] + "き"):
                                return vr_h[:-1]
        elif (
            0x3041 <= ord(nxt) <= 0x3096
            and end + 1 < len(text)
            and text[end + 1] in ("っ", "ッ")
            and pos1 == "動詞"
        ):
            # 2c) 动词未然/连用形被 っ 截断（如 聞かっ→{聞|きく}かっ，补 ない 试探 聞かない → き）
            try:
                v_words = list(self._tagger(surface + nxt + "ない"))
            except Exception:
                v_words = []
            if v_words and v_words[0].surface == (surface + nxt):
                vr = self._get_fugashi_reading(v_words[0])
                if vr:
                    vr_h = self._kata_to_hira(vr)
                    if vr_h.endswith(nxt) and len(vr_h) > 1:
                        return vr_h[:-1]

        return None

    def _probe_adj_stem(self, kanji_char: str) -> "str | None":
        """试探「单汉字+い」是否为标准形容词，若是则返回其平假名词干（如 固→かた、深→ふか）。"""
        adj_surface = kanji_char + "い"
        # 优先复用 overrides.json 权威词条（规避 unidic_lite 单独查「深い」误命中连浊词条 ブカイ）
        ov_phrase = self._VERIFIED_PHRASE_OVERRIDES.get(adj_surface)
        if ov_phrase:
            m_ov = re.match(r"^\{([^|]+)\|([^}]+)\}い$", ov_phrase)
            if m_ov and m_ov.group(1) == kanji_char and m_ov.group(2):
                return m_ov.group(2)
        ov_word = self._VERIFIED_OVERRIDES.get(adj_surface)
        if ov_word and ov_word.endswith("い") and len(ov_word) >= 2:
            return ov_word[:-1]
        if self._tagger is None:
            return None
        try:
            adj_words = list(self._tagger(adj_surface))
        except Exception:
            return None
        if len(adj_words) == 1:
            aw = adj_words[0]
            feat = getattr(aw, "feature", None)
            apos = getattr(feat, "pos1", None)
            aread = self._get_fugashi_reading(aw)
            if apos == "形容詞" and aread:
                # 若 unidic_lite 返回连浊读音（如 ブカイ），优先取词条本形读音 lForm（フカイ）
                lform = getattr(feat, "lForm", None)
                if lform and lform != "*" and lform.endswith("イ") and len(lform) == len(aread):
                    aread = lform
                aread_hira = self._kata_to_hira(aread)
                if aread_hira.endswith("い") and len(aread_hira) >= 2:
                    return aread_hira[:-1]
        return None

    _NANI_PUNCT_FOLLOW = frozenset("。、！？?!…♡♥♪～〜~ー・　 「」『』（）()—―.,\n\t")
    _NANI_UNAMBIGUOUS_PREFIXES = (
        "を", "が", "に", "へ",
        "より", "ほど", "やら", "こそ",
        "それ", "これ", "あれ",
        "して", "した", "しよ", "しな", "しま", "しろ", "する", "され", "せる", "せよ",
        "言", "見", "食", "考", "飲", "聞", "思", "知", "持", "買", "起", "遊",
        "隠", "企", "書", "話", "読", "笑", "怖", "気",
    )

    @classmethod
    def _fix_nani_reading(cls, text: str, end: int) -> "str | None":
        """修正 UniDic 把所有「何」一刀切读成 ナン 的错误：仅在日语固定读 なに 的语境下改回 ナニ。"""
        rest = text[end:]
        if not rest or rest[0] in cls._NANI_PUNCT_FOLLOW:
            return "ナニ"
        if rest.startswith(cls._NANI_UNAMBIGUOUS_PREFIXES):
            return "ナニ"
        return None

    def _apply_reading_fix(self, surface: str, reading_hira: str) -> str:
        """按表修正已知的 UniDic 读音错误 (仅精确匹配 surface)"""
        fixed = self._READING_FIX.get(surface)
        return fixed if fixed else reading_hira

    # ── pykakasi 注音 (回退) ─────────────────────

    def _annotate_pykakasi(self, text: str) -> str:
        """逐字查字典注音 (回退方案)"""
        self._ensure_pykakasi()
        result = self._pykakasi.convert(text)
        output: "list[str]" = []

        for item in result:
            orig = item['orig']
            hira = item['hira']

            # 判是否包含汉字
            if not self._has_kanji(orig):
                output.append(orig)
                continue

            # pykakasi 也读不出读音 (如非日文汉字 绪/甞 等字典外字):
            # 不得产出 {X|} 空读音结构。下游 _parse_ja_tokens 会对空读音
            # raise ValueError, 使整行注音中断、该样本被静默丢弃。
            # 此时保持原样输出, 由下游按无读音字符跳过。
            if not hira:
                output.append(orig)
                continue

            # 送假名分离
            pref, body, suff = self._split_okurigana(orig, hira)
            if suff:
                output.append(f"{pref}{{{body}|{suff[0]}}}{suff[1]}" if len(suff) == 2 and body
                              else f"{pref}{{{body}|{hira}}}")
            elif body:
                output.append(f"{pref}{{{body}|{hira}}}")
            else:
                output.append(orig)

        return ''.join(output)

    # ── 工具函数 ────────────────────────────────

    @staticmethod
    def _has_kanji(text: str) -> bool:
        """判断是否包含日文汉字"""
        return RubyAnnotator._is_kanji(text)

    @staticmethod
    def _is_kana(ch: str) -> bool:
        o = ord(ch)
        return 0x3041 <= o <= 0x3096 or 0x30A1 <= o <= 0x30F6

    @staticmethod
    def _is_kanji(text: str) -> bool:
        return any(0x4E00 <= ord(c) <= 0x9FFF or 0x3400 <= ord(c) <= 0x4DBF for c in text)

    @staticmethod
    def _kata_to_hira(text: str) -> str:
        """片假名 → 平假名"""
        result: "list[str]" = []
        for c in text:
            code = ord(c)
            if 0x30A1 <= code <= 0x30F6:
                result.append(chr(code - 0x60))
            else:
                result.append(c)
        return ''.join(result)

    @staticmethod
    def _format_ruby(surface: str, reading: str) -> str:
        """
        格式化 {kanji|kana}，自动处理送假名分离
        例: ("食べる", "たべる") → "{食|た}べる"
        """
        if not surface or not reading:
            return surface
        if not RubyAnnotator._has_kanji(surface):
            return surface

        # 去掉头尾相同假名
        pfx_len = 0
        while (pfx_len < len(surface) and pfx_len < len(reading)
               and surface[pfx_len] == reading[pfx_len]
               and not RubyAnnotator._has_kanji(surface[pfx_len])):
            pfx_len += 1

        prefix = surface[:pfx_len]
        kanji_body = surface[pfx_len:]
        reading_body = reading[pfx_len:]

        sfx_len = 0
        while (sfx_len < len(kanji_body) and sfx_len < len(reading_body)
               and kanji_body[-(sfx_len + 1)] == reading_body[-(sfx_len + 1)]):
            sfx_len += 1

        if sfx_len > 0:
            core_kanji = kanji_body[:-sfx_len]
            core_reading = reading_body[:-sfx_len]
            suffix = kanji_body[-sfx_len:]
            if core_kanji:
                return f"{prefix}{{{core_kanji}|{core_reading}}}{suffix}"
            return surface

        if kanji_body:
            return f"{prefix}{{{kanji_body}|{reading_body}}}"
        return surface

    @staticmethod
    def _split_okurigana(orig: str, hira: str) -> "tuple[str, str, tuple[str, str] | None]":
        """pykakasi 用: 剥离头尾相同假名 → (prefix, kanji_body, (reading_body, suffix))"""
        pfx = 0
        while (pfx < len(orig) and pfx < len(hira)
               and orig[pfx] == hira[pfx]
               and not RubyAnnotator._has_kanji(orig[pfx])):
            pfx += 1
        prefix = orig[:pfx]
        o_body = orig[pfx:]
        h_body = hira[pfx:]

        sfx = 0
        while (sfx < len(o_body) and sfx < len(h_body)
               and o_body[-(sfx + 1)] == h_body[-(sfx + 1)]):
            sfx += 1

        if sfx > 0:
            return prefix, o_body[:-sfx], (h_body[:-sfx], o_body[-sfx:])
        return prefix, o_body, None

    # ── 文件处理 ────────────────────────────────

    def process_file(self, file_path: str) -> bool:
        """处理单个文件, 覆盖写入. 返回是否成功."""
        content = self._read_file(file_path)
        if content is None:
            return False

        lines = content.splitlines(keepends=True)
        out_lines: "list[str]" = []

        for line in lines:
            ending = ''
            if line.endswith('\r\n'):
                core = line[:-2]; ending = '\r\n'
            elif line.endswith('\n'):
                core = line[:-1]; ending = '\n'
            else:
                core = line

            out_lines.append(self.annotate(core) + ending)

        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(''.join(out_lines))

        print(f"  [OK] {os.path.basename(file_path)}")
        return True

    @staticmethod
    def _read_file(file_path: str) -> "str | None":
        """自动检测编码读取文件"""
        for enc in ['utf-8', 'utf-8-sig', 'shift_jis', 'cp932', 'gbk']:
            try:
                with open(file_path, 'r', encoding=enc) as f:
                    return f.read()
            except (UnicodeDecodeError, UnicodeError):
                continue
        print(f"  [错误] 无法识别文件编码: {os.path.basename(file_path)}", file=sys.stderr)
        return None


# ── 批量入口 ──────────────────────────────────────

def main() -> int:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')

    converter = RubyAnnotator(verbose=True)
    current_dir = os.getcwd()
    txt_files = glob.glob(os.path.join(current_dir, "*.txt"))

    if not txt_files:
        print("当前目录下未找到 .txt 文件。", file=sys.stderr)
        return 1

    engine_name = "fugashi + UniDic" if converter.has_fugashi else "pykakasi (请安装 fugashi + unidic-lite)"
    print(f"引擎: {engine_name}")
    print(f"检测到 {len(txt_files)} 个 .txt 文件\n")

    ok_cnt = 0
    fail_cnt = 0
    for fp in txt_files:
        if converter.process_file(fp):
            ok_cnt += 1
        else:
            fail_cnt += 1

    print(f"\n完成! 成功 {ok_cnt} 个，失败 {fail_cnt} 个（共 {len(txt_files)} 个文件）。")
    return 0 if fail_cnt == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
