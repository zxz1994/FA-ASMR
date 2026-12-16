# NumPy 2.x 移除的别名补齐（原为三处重复副本之一，已统一到 np_compat）。
# 必须在导入期执行：本模块下游的 pykakasi / janome 链路会用到。
import fa_asmr.core.np_compat as np_compat
np_compat.apply()

from janome.tokenizer import Tokenizer  # noqa: F401  （仅导入模块；构造器在首次使用时惰性创建）
import pykakasi
import re
import sys
import logging
from fa_asmr.text.clause import (
    F,
    is_open_bracket as _is_open_bracket,
    is_prolong_mark as _is_prolong_mark,
    is_text_token as _is_text_token,
)

logger = logging.getLogger(__name__)

# nltk / pyphen / pypinyin 仅用于中英文音素转换，日文场景不需要
# 条件导入避免 FA-ASMR 打包时引入不必要依赖
try:
    import nltk
    from nltk.corpus import cmudict
except ImportError:
    nltk = None
    cmudict = None
try:
    import pyphen
except ImportError:
    pyphen = None
try:
    import pypinyin
    from pypinyin import pinyin, Style
except ImportError:
    pypinyin = None

# 惰性加载重型依赖：import 本模块时不再立即构造 pykakasi / janome / 下载 nltk 词典，
# 仅在首次实际使用时初始化并缓存，显著加快打包后的启动速度。
_kks = None
_tokenizer = None
_cmu_dict = None
_eng_dic = None


def _get_kks():
    global _kks
    if _kks is None:
        _kks = pykakasi.kakasi()
    return _kks


def _get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = Tokenizer()
    return _tokenizer


def _get_cmu_dict():
    global _cmu_dict
    if _cmu_dict is None and cmudict is not None:
        try:
            _cmu_dict = cmudict.dict()
        except LookupError:
            # CMUdict is optional English-word evidence.  Never download data
            # during an offline alignment run; Japanese text and initialisms
            # have their own pronunciation paths.
            _cmu_dict = {}
    return _cmu_dict


def _get_eng_dic():
    global _eng_dic
    if _eng_dic is None and pyphen is not None:
        _eng_dic = pyphen.Pyphen(lang='en_US')
    return _eng_dic


# 日文路径自动振假名：缓存 RubyAnnotator 单例。
# 修复 bug——裸汉字在 _parse_ja_tokens 被默认判 type=0 丢弃、拿不到读音；
# 这里在解析前用 RubyAnnotator（fugashi/UniDic 词级，比 pykakasi 逐字更准）补出
# {漢字|かな}，走与显式 ruby 相同的 type=2 路径。已带 {漢字|かな} 的行会被
# _annotate_mixed 原样保留，纯假名行直接跳过，故可安全对所有 ja/jaen 行调用。
_ruby_annotator = None
_ruby_annotator_warned = False
def _get_ruby_annotator():
    global _ruby_annotator, _ruby_annotator_warned
    # 优先复用 fa_asmr.pipeline.ruby 已加载的单例，避免重复实例化第二份 UniDic
    try:
        import fa_asmr.pipeline.ruby as _ruby_mod
        shared = getattr(_ruby_mod, "_RUBY_ANNOTATOR", None)
        if shared is not None:
            return shared
    except Exception:
        pass
    if _ruby_annotator is not None:
        return _ruby_annotator or None
    try:
        from furigana.fa_asmr_converter import RubyAnnotator
        _ruby_annotator = RubyAnnotator()
    except Exception as e:
        _ruby_annotator = False  # 标记不可用，避免每次调用都重试
        if not _ruby_annotator_warned:
            _ruby_annotator_warned = True
            msg = f"⚠ [haruraw2norm] RubyAnnotator 初始化失败，裸汉字将无法自动振假名: {type(e).__name__}: {e}"
            logger.warning(msg)
            try:
                print(msg, file=sys.stderr)
            except Exception:
                pass
    return _ruby_annotator or None


tail_pron = '' # 'h'

# pykakasi 对非常规假名组合可能返回空（外来语、语气延长等），手动兜底
KANA_FALLBACK = {
    # 外来语：ふ行 + 小写元音
    'ふぁ': 'fa', 'ふぃ': 'fi', 'ふぇ': 'fe', 'ふぉ': 'fo',
    'ファ': 'fa', 'フィ': 'fi', 'フェ': 'fe', 'フォ': 'fo',
    # う + 小写元音
    # 注：うぃ/うぇ/うぉ 三者的片假名侧（ウィ/ウェ/ウォ）在下方给出 wi/we/wo，
    # 表示外来语的合口读法（ウィスキー = whisky）。平假名侧保持同一约定。
    # 历史上 うぃ 曾在文件末尾被重复写作 'ui'（后者静默覆盖此处的 'wi'），
    # 造成平假名侧与片假名侧不一致 —— 已移除重复项。
    'うぃ': 'wi', 'うぇ': 'we', 'うぉ': 'wo',
    'ウィ': 'wi', 'ウェ': 'we', 'ウォ': 'wo',
    # て/で + 小写元音
    'てぃ': 'ti', 'でぃ': 'di', 'とぅ': 'tu', 'どぅ': 'du',
    'ティ': 'ti', 'ディ': 'di', 'トゥ': 'tu', 'ドゥ': 'du',
    # つ + 小写元音
    'つぁ': 'tsa', 'つぃ': 'tsi', 'つぇ': 'tse', 'つぉ': 'tso',
    'ツァ': 'tsa', 'ツィ': 'tsi', 'ツェ': 'tse', 'ツォ': 'tso',
    # く/ぐ + 小写元音
    'ぐぁ': 'gwa', 'くぁ': 'kwa', 'くぃ': 'kwi', 'くぇ': 'kwe', 'くぉ': 'kwo',
    'グァ': 'gwa', 'クァ': 'kwa', 'クィ': 'kwi', 'クェ': 'kwe', 'クォ': 'kwo',
    # ヴ行（う゛/ヴ + 小写元音）
    'ヴぁ': 'va', 'ヴぃ': 'vi', 'ヴぇ': 've', 'ヴぉ': 'vo',
    'う゛ぁ': 'va', 'う゛ぃ': 'vi', 'う゛ぇ': 've', 'う゛ぉ': 'vo',
    # 小写元音延长/语气（浊音+小写元音为主，pykakasi 常返回空）
    'ふぅ': 'fuu', 'すぃ': 'si', 'ずぃ': 'zi',
    'てぇ': 'tee', 'でぇ': 'dee', 'せぇ': 'see',
    'ほぅ': 'hoo', 'へぇ': 'hee',
    'ざぁ': 'zaa', 'じゃぁ': 'jaa', 'だぁ': 'daa',
    'ばぁ': 'baa', 'ぱぁ': 'paa', 'がぁ': 'gaa',
    'なぁ': 'naa', 'まぁ': 'maa', 'らぁ': 'raa', 'わぁ': 'waa',
    'かぁ': 'kaa', 'さぁ': 'saa', 'たぁ': 'taa', 'はぁ': 'haa',
    'あぁ': 'aa', 'やぁ': 'yaa', 'んぁ': 'na',
    'じぃ': 'jii', 'りぃ': 'rii', 'にぃ': 'nii',
    'くぅ': 'kuu', 'ぐぅ': 'guu', 'すぅ': 'suu', 'つぅ': 'tsuu',
    'ぬぅ': 'nuu', 'むぅ': 'muu', 'ゆぅ': 'yuu', 'るぅ': 'ruu',
    'うぅ': 'uu', 'ぶぅ': 'buu', 'ぷぅ': 'puu', 'ずぅ': 'zuu',
    'づぅ': 'zuu', 'んぅ': 'nu',
    'けぇ': 'kee', 'げぇ': 'gee', 'ぜぇ': 'zee',
    'べぇ': 'bee', 'ぺぇ': 'pee', 'ねぇ': 'nee',
    'めぇ': 'mee', 'れぇ': 'ree', 'えぇ': 'ee',
    'ほぉ': 'hoo', 'こぉ': 'koo', 'ごぉ': 'goo', 'そぉ': 'soo',
    'ぞぉ': 'zoo', 'とぉ': 'too', 'どぉ': 'doo',
    'ぼぉ': 'boo', 'ぽぉ': 'poo', 'のぉ': 'noo',
    'もぉ': 'moo', 'よぉ': 'yoo', 'ろぉ': 'roo',
    'おぉ': 'oo', 'をぉ': 'woo', 'んぉ': 'no',
    'フゥ': 'fuu', 'スィ': 'si', 'ズィ': 'zi',
    'テェ': 'tee', 'デェ': 'dee', 'セェ': 'see',
    'ホゥ': 'hoo', 'ヘェ': 'hee',
    'ザァ': 'zaa', 'ジャァ': 'jaa', 'ダァ': 'daa', 'バァ': 'baa', 'パァ': 'paa',
    'ガァ': 'gaa', 'ナァ': 'naa', 'マァ': 'maa', 'ラァ': 'raa', 'ワァ': 'waa',
    'カァ': 'kaa', 'サァ': 'saa', 'タァ': 'taa', 'ハァ': 'haa',
    'アァ': 'aa', 'ヤァ': 'yaa', 'ンァ': 'na',
    'ジィ': 'jii', 'リィ': 'rii', 'ニィ': 'nii',
    'クゥ': 'kuu', 'グゥ': 'guu', 'スゥ': 'suu', 'ツゥ': 'tsuu',
    'ヌゥ': 'nuu', 'ムゥ': 'muu', 'ュゥ': 'yuu', 'ルゥ': 'ruu',
    'ウゥ': 'uu', 'ブゥ': 'buu', 'プゥ': 'puu', 'ズゥ': 'zuu',
    'ヶェ': 'kee', 'ゲェ': 'gee', 'ゼェ': 'zee',
    'ベェ': 'bee', 'ペェ': 'pee', 'ネェ': 'nee',
    'メェ': 'mee', 'レェ': 'ree', 'エェ': 'ee',
    'ホォ': 'hoo', 'コォ': 'koo', 'ゴォ': 'goo', 'ソォ': 'soo',
    'ゾォ': 'zoo', 'トォ': 'too', 'ドォ': 'doo',
    'ボォ': 'boo', 'ポォ': 'poo', 'ノォ': 'noo',
    'モォ': 'moo', 'ヨォ': 'yoo', 'ロォ': 'roo',
    'オォ': 'oo', 'ヲォ': 'woo', 'ンォ': 'no',
    # 其他
    'いぇ': 'ye', 'イェ': 'ye',
    'じぇ': 'je', 'ジェ': 'je',
    'ちぇ': 'che', 'チェ': 'che',
    'しぇ': 'she', 'シェ': 'she',
    'ぐぃ': 'gwi', 'ぐぇ': 'gwe', 'グィ': 'gwi', 'グェ': 'gwe',
}

def safe_kks_convert(kana_str):
    """pykakasi 转换假名→罗马音，KANA_FALLBACK 兜底"""
    kk = _get_kks().convert(kana_str)
    if kk:
        return kk[0]['hepburn']
    return KANA_FALLBACK.get(kana_str, tail_pron)

phoneme_map = {
    'AA': 'a', 'AE': 'a', 'AH': 'a', 'AO': 'o', 'AW': 'au', 'AY': 'ai',
    'B': 'b', 'CH': 'ch', 'D': 'd', 'DH': 'z', 'EH': 'e', 'ER': 'a',
    'EY': 'ei', 'F': 'f', 'G': 'g', 'HH': 'h', 'IH': 'i', 'IY': 'i',
    'JH': 'j', 'K': 'k', 'L': 'r', 'M': 'm', 'N': 'n', 'NG': 'ng',
    'OW': 'o', 'OY': 'oi', 'P': 'p', 'R': 'r', 'S': 's', 'SH': 'sh',
    'T': 't', 'TH': 's', 'UH': 'u', 'UW': 'u', 'V': 'v', 'W': 'w',
    'Y': 'y', 'Z': 'z', 'ZH': 'j'
}
PINYIN_TO_PHONETIC = {
    # 声母
    'b': 'b', 'p': 'p', 'm': 'm', 'f': 'f',
    'd': 'd', 't': 't', 'n': 'n', 'l': 'r',
    'g': 'g', 'k': 'k', 'h': 'h',
    'j': 'j', 'q': 'ch', 'x': 'sh',
    'zh': 'j', 'ch': 'ch', 'sh': 'sh', 'r': 'r',
    'z': 'z', 'c': 'ts', 's': 's',
    'y': 'y', 'w': 'w',

    # 韵母
    'a': 'a', 'o': 'o', 'e': 'e', 'i': 'i', 'u': 'u', 'ü': 'yu',
    'ai': 'ai', 'ei': 'ei', 'ao': 'ao', 'ou': 'ou',
    'an': 'an', 'en': 'en', 'ang': 'ang', 'eng': 'eng', 'ong': 'ong',
    'ia': 'ya', 'ie': 'ye', 'iao': 'yao', 'iu': 'yu',
    'ian': 'yan', 'in': 'in', 'iang': 'yang', 'ing': 'ing', 'iong': 'yong',
    'ua': 'wa', 'uo': 'wo', 'uai': 'wai', 'ui': 'wei',
    'uan': 'wan', 'un': 'wen', 'uang': 'wang', 'ueng': 'weng',
    'üe': 'yue', 'üan': 'yuan', 'ün': 'yun',

    'er': 'a', 'io': 'yo',
}

# 唇音声母：其后书写的韵母 o 实际带 u 介音（bo=[pwo]、po=[pʰwo]…）。
# 其余情况（wo / lo / 单写 o）的 o 就是 [o]，不能一律加 w。
# 注：这条规则原先被写成 PINYIN_TO_PHONETIC 里一个重复的 'o': 'wo'，
# 因该表是全局的，会把 wo 变成 wwo、lo 变成 rwo —— 属过度适用。
_LABIAL_INITIALS = ('b', 'p', 'm', 'f')
# 注：cmu_dict / eng_dic 已改为惰性加载（见 _get_cmu_dict / _get_eng_dic），
# 不再在模块导入时构造，避免打包后启动拖慢。

newnums = ['①', '②', '③', '④', '⑤', '⑥', '⑦', '⑧', '⑨', '⑩',
           '⑪', '⑫', '⑬', '⑭', '⑮', '⑯', '⑰', '⑱', '⑲', '⑳',
           '㉑', '㉒', '㉓', '㉔', '㉕', '㉖', '㉗', '㉘', '㉙', '㉚']

# 有实际日文读音的符号 → 罗马音（type 5 直接注音）
SYMBOL_TO_PRONS = {
    '％': 'paasento',
    '√': 'ruuto',
    '×': 'kakeru',
    '÷': 'waru',
    '＋': 'purasu',
    '－': 'mainasu',
    '＝': 'ikooru',
    '℃': 'do',
    '°': 'do',
    '∞': 'mugendai',
    '＆': 'ando',
    '＠': 'atto',
    '＃': 'shaapu',
    '＄': 'doru',
}

# 无声分隔符（中圆点/片假名连字点）：落在片假名区但无读音，MMS_FA 词典外。
# 在 process_haruhi_line 的字符分类里直接跳过，避免被 pykakasi 读成 '・' 当 pron
# 喂给对齐器触发 KeyError（与 align.py 喂 MMS_FA 前过滤 vocab 外字符的行为一致）。
SEPARATOR_KANA = ('・', '゠')
PROLONG_SYMBOLS = {'ー', '〜', '～', '~', '-', '－', '—', '―', '–'}

def normalize_numbers(text):
    """将字符串中的各种数字字符转换为半角阿拉伯数字"""
    # 全角数字转半角
    fullwidth_to_half = str.maketrans('０１２３４５６７８９', '0123456789')
    text = text.translate(fullwidth_to_half)
    
    # 特殊数字转换映射表
    number_map = {
        # 分数
        '½': '0.5', '⅓': '0.333', '⅔': '0.666', '¼': '0.25', '¾': '0.75',
        '⅕': '0.2', '⅖': '0.4', '⅗': '0.6', '⅘': '0.8', '⅙': '0.166',
        '⅚': '0.833', '⅛': '0.125', '⅜': '0.375', '⅝': '0.625', '⅞': '0.875',
        # 罗马数字
        'Ⅰ': '1', 'Ⅱ': '2', 'Ⅲ': '3', 'Ⅳ': '4', 'Ⅴ': '5',
        'Ⅵ': '6', 'Ⅶ': '7', 'Ⅷ': '8', 'Ⅸ': '9', 'Ⅹ': '10',
        'Ⅺ': '11', 'Ⅻ': '12', 'Ⅼ': '50', 'Ⅽ': '100', 'Ⅾ': '500', 'Ⅿ': '1000',
        # 汉字数字
        '零': '0', '一': '1', '二': '2', '三': '3', '四': '4', '五': '5',
        '六': '6', '七': '7', '八': '8', '九': '9', '十': '10', '百': '100',
        '千': '1000', '万': '10000', '亿': '100000000',
        # 上标/下标
        '⁰': '0', '¹': '1', '²': '2', '³': '3', '⁴': '4', '⁵': '5', '⁶': '6', '⁷': '7', '⁸': '8', '⁹': '9',
        '₀': '0', '₁': '1', '₂': '2', '₃': '3', '₄': '4', '₅': '5', '₆': '6', '₇': '7', '₈': '8', '₉': '9'
    }
    
    # 构建转换表
    trans_table = str.maketrans(number_map)
    return text.translate(trans_table)

def number_to_english(number_str):
    """将数字字符串转换为英文单词"""
    try:
        if '.' in number_str:
            num = float(number_str)
        else:
            num = int(number_str)
    except ValueError:
        logger.warning('Unable to process number "%s"...', number_str)
        return tail_pron
    
    ones = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
            "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
            "seventeen", "eighteen", "nineteen"]
    tens = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
    
    if isinstance(num, float):
        integer_part = int(num)
        decimal_part = round(num - integer_part, 3)
        integer_words = number_to_english(str(integer_part)) if integer_part > 0 else ""
        
        # 处理小数部分
        decimal_str = f"{decimal_part:.3f}"[2:] # 获取小数点后三位
        decimal_str = decimal_str.rstrip('0') or '0'  # 去除尾部无效零
        decimal_words = " point"
        for digit in decimal_str:
            if digit == '0' and not decimal_words.endswith(' zero'):
                decimal_words += " zero"
            elif digit != '0':
                decimal_words += " " + ones[int(digit)]
        return (integer_words + decimal_words).strip()
    
    if num < 0:
        return "minus " + number_to_english(str(abs(num)))
    
    if num < 20:
        return ones[num]
    
    if num < 100:
        return tens[num // 10] + ((" " + ones[num % 10]) if num % 10 != 0 else "")
    
    if num < 1000:
        return ones[num // 100] + " hundred" + (" and " + number_to_english(str(num % 100)) if num % 100 != 0 else "")
    
    # 处理1000及以上
    scales = [
        (10**12, "trillion"),
        (10**9, "billion"),
        (10**6, "million"),
        (10**3, "thousand")
    ]
    
    for scale_value, scale_name in scales:
        if num >= scale_value:
            return number_to_english(str(num // scale_value)) + " " + scale_name + (" " + number_to_english(str(num % scale_value)) if num % scale_value != 0 else "")
    
    logger.warning('Unable to process number "%s"...', number_str)
    return tail_pron

def number_to_japanese(number_str):
    """将数字字符串转换为日语罗马音（1~9999 语义数值读，含前导零或 ≥5 位逐位读，10000 的整数倍读 man）。"""
    digit_map = {'0': 'zero', '1': 'ichi', '2': 'ni', '3': 'san',
                 '4': 'yon', '5': 'go', '6': 'roku', '7': 'nana',
                 '8': 'hachi', '9': 'kyuu'}
    raw_s = str(number_str).strip()
    try:
        if '.' in raw_s:
            int_part, dec_part = raw_s.split('.', 1)
            int_str = number_to_japanese(int_part.lstrip('0') or '0')
            dec_str = 'ten' + ''.join(digit_map.get(d, '') for d in dec_part)
            return int_str + dec_str
        # 带前导零的多位编号（如 0120）按逐位读
        if len(raw_s) >= 2 and raw_s.startswith('0') and raw_s.isdigit():
            return ''.join(digit_map[d] for d in raw_s)
        num = int(raw_s)
    except ValueError:
        logger.warning('Unable to process number "%s"...', number_str)
        return tail_pron

    if num < 0:
        return 'mainasu' + number_to_japanese(str(abs(num)))

    if num == 0:
        return 'zero'

    # 整万读法（如 10000→ichiman, 50000→goman）
    if num >= 10000 and num <= 99990000 and num % 10000 == 0:
        man_unit = num // 10000
        if man_unit <= 9999:
            return number_to_japanese(str(man_unit)) + 'man'

    digits_str = str(num)
    if len(digits_str) >= 5:
        # 5 位及以上非整万编号逐位读
        return ''.join(digit_map[d] for d in digits_str)

    # 1~9999：日语语义数值读
    n = num
    thousands_ja = ['', 'sen', 'nisen', 'sanzen', 'yonsen', 'gosen',
                    'rokusen', 'nanasen', 'hassen', 'kyuusen']
    hundreds_ja = ['', 'hyaku', 'nihyaku', 'sanbyaku', 'yonhyaku', 'gohyaku',
                   'roppyaku', 'nanahyaku', 'happyaku', 'kyuuhyaku']
    tens_ja = ['', '', 'ni', 'san', 'yon', 'go', 'roku', 'nana', 'hachi', 'kyuu']
    ones_ja = ['', 'ichi', 'ni', 'san', 'yon', 'go', 'roku', 'nana', 'hachi', 'kyuu']

    result = ''
    if n >= 1000:
        result += thousands_ja[n // 1000]
        n %= 1000
    if n >= 100:
        result += hundreds_ja[n // 100]
        n %= 100
    if n >= 20:
        result += tens_ja[n // 10] + 'juu'
        n %= 10
    elif n >= 10:
        result += 'juu'
        n %= 10
    if n > 0:
        result += ones_ja[n]

    return result

def is_english(text):
    return bool(re.match(r'^[a-zA-Z]+$', text))

def is_english_punctuation(char):
    return char == "'" # in string.punctuation

def is_kanji(char):
    return ('\u4E00' <= char <= '\u9FFF' or '\u3400' <= char <= '\u4DBF' or
            '\uF900' <= char <= '\uFAFF' or char == '\u3005')

def is_hiragana(char):
    return '\u3040' <= char <= '\u309F'

def is_katakana(char):
    return '\u30A0' <= char <= '\u30FF'

def is_kana(text):
    """判断字符串是否包含假名（支持多字符如 'きゃ'、'あ〜〜'、'ねぇ-'）"""
    has_real_kana = False
    for i in text:
        if is_hiragana(i) or is_katakana(i):
            has_real_kana = True
        elif i in PROLONG_SYMBOLS or i in ['・', '゠']:
            pass
        else:
            return False
    return has_real_kana

def is_number(char):
    # 目前支持判断单个字符
    if char in newnums:
        return False
    return char.isdigit() # isnumeric

def get_norm_ruby(item):
    # 1:英文, 2:注音结构, 3:东亚文字（假名、中文汉字）, 4:数字, 5:隐式辅助注音
    if item['type'] == 2:
        return item['ruby']
    if item['type'] in (3, 5):
        return item['orig'].lower() if is_english(item['orig']) else item['orig']
    if item['type'] == 1:
        return ''.join([char for char in item['orig'].strip() if not is_english_punctuation(char)]).lower()
    return tail_pron

def get_norm_surface(item):
    if item['type'] in (1,2,3,4,5):
        return item['orig']
    return ''

def min_error_split(target_list, s):
    n = len(s)
    m = len(target_list)
    
    # 初始化 DP 表
    # dp[i][k] 表示处理到字符串位置 i 时，已匹配 k 个目标项的最小错误数
    dp = [[float('inf')] * (m + 1) for _ in range(n + 1)]
    # 记录回溯路径
    backtrack = [[None] * (m + 1) for _ in range(n + 1)]
    
    # 初始状态：空字符串匹配 0 个目标项
    dp[0][0] = 0
    
    # 动态规划填表
    for i in range(n + 1):
        for k in range(m + 1):
            if dp[i][k] == float('inf'):
                continue
                
            # 尝试匹配下一个目标项
            if k < m:
                target = target_list[k]
                # 处理空字符串目标项
                if target == "":
                    # 不消耗任何字符
                    if dp[i][k] < dp[i][k + 1]:
                        dp[i][k + 1] = dp[i][k]
                        backtrack[i][k + 1] = (i, k, "")
                else:
                    # 尝试所有可能的子串
                    for j in range(i + 1, n + 1):
                        segment = s[i:j]
                        # 计算错误成本（0~1 匹配~不匹配）
                        if segment == target:
                            cost = 0
                        elif target == tail_pron:
                            cost = min(len(segment)*0.1, 1)
                        elif segment == 'wa' and target == 'ha' or segment == 'e' and target == 'he':
                            # 此处可添加当て字
                            cost = 0.1
                        else:
                            cost = 1
                        new_cost = dp[i][k] + cost
                        if new_cost < dp[j][k + 1]:
                            dp[j][k + 1] = new_cost
                            backtrack[j][k + 1] = (i, k, segment)
    
    # 回溯找到最佳分割
    if dp[n][m] == float('inf'):
        return None  # 无有效分割
    
    # 从终点回溯
    result = []
    i, k = n, m
    while k > 0:
        prev_i, prev_k, segment = backtrack[i][k]
        result.append(segment)
        i, k = prev_i, prev_k
    
    # 反转结果（因为是从后往前回溯）
    return result[::-1]

def sylla_split(kana_str, sokuon_split=False, hatsuon_split=True):
    kana_list = []
    i = 0
    n = len(kana_str)
    small_kana = ['ゃ', 'ゅ', 'ょ', 'ぁ', 'ぃ', 'ぅ', 'ぇ', 'ぉ',
                  'ャ', 'ュ', 'ョ', 'ァ', 'ィ', 'ゥ', 'ェ', 'ォ']
    if not sokuon_split: small_kana += ['っ', 'ッ']
    if not hatsuon_split: small_kana += ['ん', 'ン']
    while i < n:
        current_char = kana_str[i]
        if current_char in small_kana:
            if i > 0 and (is_hiragana(kana_str[i - 1]) or is_katakana(kana_str[i - 1])):
                kana_list[-1] += current_char
            else:
                kana_list.append(current_char)
            i += 1
        elif current_char in PROLONG_SYMBOLS:
            if i > 0 and (is_hiragana(kana_str[i - 1]) or is_katakana(kana_str[i - 1]) or kana_str[i - 1] in PROLONG_SYMBOLS or kana_str[i - 1] in small_kana):
                kana_list[-1] += current_char
            else:
                kana_list.append(current_char)
            i += 1
        else:
            kana_list.append(current_char)
            i += 1
    return kana_list

def convert_phoneme(ph):
    """去除音素中的重音标记并映射为罗马音"""
    base_ph = ph.rstrip('012') # 移除数字重音标记
    return phoneme_map.get(base_ph, '')

def split_into_syllables_en(phonemes):
    """将英语音素序列拆分为音节"""
    vowels = ['AA', 'AE', 'AH', 'AO', 'AW', 'AY', 'EH', 'ER', 'EY', 
              'IH', 'IY', 'OW', 'OY', 'UH', 'UW']
    vowel_positions = []
    # 识别元音位置
    for i, ph in enumerate(phonemes):
        base_ph = ph.rstrip('012')
        if base_ph in vowels:
            vowel_positions.append(i)
    if not vowel_positions: return [phonemes]
    
    syllables = []
    prev_vowel_idx = -1

    # 按元音位置拆分音节
    for i, vowel_idx in enumerate(vowel_positions):
        if i == 0:
            # 首个音节
            onset = phonemes[:vowel_idx]
            vowel = [phonemes[vowel_idx]]
            syllables.append(onset + vowel)
            prev_vowel_idx = vowel_idx
        else:
            # 获取两个元音之间的辅音序列
            consonants = phonemes[prev_vowel_idx + 1 : vowel_idx]
            if consonants:
                onset_start = 0
                # 最大节首辅音原则
                if len(consonants) > 1:
                    # 将第一个辅音分配给前一个音节
                    syllables[-1].append(consonants[0])
                    onset_start = 1
                # 剩余辅音分配给后一个音节
                onset = consonants[onset_start:]
                vowel = [phonemes[vowel_idx]]
                syllables.append(onset + vowel)
            else:
                # 没有辅音，直接开始新音节
                syllables.append([phonemes[vowel_idx]])
            prev_vowel_idx = vowel_idx
    
    # 添加尾部剩余辅音到最后一个音节
    if prev_vowel_idx < len(phonemes) - 1:
        trailing = phonemes[prev_vowel_idx + 1:]
        syllables[-1].extend(trailing)
    
    return syllables

def align_syllables_en(a, b):
    """简单对齐表面音节和发音音节"""
    if len(a) > len(b):
        long_list, short_list = a, b
        long_to_short = True
    elif len(b) > len(a):
        long_list, short_list = b, a
        long_to_short = False
    else:
        return list(zip(a, b))
    
    logger.info("Syllable mismatch for '%s': auto-aligned %d→%d segments", ''.join(a), len(long_list), len(short_list))
    n_segments = len(short_list)
    total_elements = len(long_list)
    
    # 计算每段应包含的元素数
    base_size = total_elements // n_segments
    extra = total_elements % n_segments
    
    merged_list = []
    start = 0
    for i in range(n_segments):
        seg_size = base_size + (1 if i >= n_segments-extra else 0) # 后 extra 段多一个元素
        segment = long_list[start:start+seg_size]
        merged = ''.join(segment)
        merged_list.append(merged)
        start += seg_size

    if long_to_short:
        return list(zip(merged_list, short_list))
    else:
        return list(zip(short_list, merged_list))

def process_english_word(word, surf=True):
    if _get_cmu_dict() is None or _get_eng_dic() is None:
        return [(word, word)]
    if word=='a':
        return [('a', 'ei')]
    elif word=='A':
        return [('A', 'ei')]

    hyphenated = _get_eng_dic().inserted(word)
    surface_syllables = hyphenated.split('-')

    word_lower = word.lower()
    # if word_lower=='you':
    #     return [(word, 'iyu')]
    if word_lower not in _get_cmu_dict():
        logger.warning("Word '%s' not in the dictionary...", word)
        direct_syllables = [i.replace("'", '').lower() for i in surface_syllables]
        return list(zip(surface_syllables, direct_syllables))
    
    phonemes = _get_cmu_dict()[word_lower][0]
    syllables_phonemes = split_into_syllables_en(phonemes)
    syllables_romaji = []
    for syl in syllables_phonemes:
        romaji = ''.join(convert_phoneme(p) for p in syl) # p.rstrip('012').lower()
        syllables_romaji.append(romaji)
    
    if not surf:
        return ''.join(syllables_romaji)

    # 对齐表面音节和发音音节
    return align_syllables_en(surface_syllables, syllables_romaji)

def convert_pinyin_to_phonetic(pinyin_str):
    """将拼音转换为表音拼写，赞美AI"""
    # 移除音调数字
    pinyin_str = re.sub(r'[1-5]', '', pinyin_str)
    
    # 特殊整体音节处理
    special_cases = {
        'zhi': 'jru', 'chi': 'chu', 'shi': 'shu', 'ri': 'ru',
        'zi': 'zu', 'ci': 'tsu', 'si': 'su',
        'yi': 'i', 'wu': 'u', 'yu': 'yu',
        'ye': 'ye', 'yue': 'yue', 'yuan': 'yuen',
        'yin': 'in', 'yun': 'yun', 'ying': 'ing'
    }
    
    if pinyin_str in special_cases:
        return special_cases[pinyin_str]
    
    # 分离声母和韵母
    initials = ['b', 'p', 'm', 'f', 'd', 't', 'n', 'l', 'g', 'k', 'h', 
                'j', 'q', 'x', 'zh', 'ch', 'sh', 'r', 'z', 'c', 's', 'y', 'w']
    
    # 找出最长的匹配声母
    found_initial = ""
    for initial in sorted(initials, key=len, reverse=True):
        if pinyin_str.startswith(initial):
            found_initial = initial
            break
    
    # 获取韵母部分
    final = pinyin_str[len(found_initial):] if found_initial else pinyin_str
    
    # 转换声母和韵母
    phonetic_initial = PINYIN_TO_PHONETIC.get(found_initial, found_initial)
    phonetic_final = PINYIN_TO_PHONETIC.get(final, final)
    
    # 特殊规则处理
    # 1. i/u/ü 开头的韵母前没有声母时，添加y/w
    if not found_initial:
        if final.startswith('i'):
            phonetic_final = 'y' + phonetic_final
        elif final.startswith('u'):
            phonetic_final = 'w' + phonetic_final
        elif final.startswith('ü'):
            phonetic_final = 'yu' + phonetic_final[2:] if len(phonetic_final) > 2 else 'yu'
    
    # 2. j/q/x 后的 ü 去掉两点
    if found_initial in ['j', 'q', 'x'] and final.startswith('ü'):
        phonetic_final = 'u' + phonetic_final[2:] if len(phonetic_final) > 2 else 'u'

    # 3. 唇音声母 (b/p/m/f) 后的 o 实际带 u 介音：bo=[pwo] / po=[pʰwo] / mo=[mwo] / fo=[fwo]。
    #    仅限这一组声母；wo / lo / 单写 o 的 o 保持 [o]。
    if found_initial in _LABIAL_INITIALS and final == 'o':
        phonetic_final = 'wo'

    # 组合声母和韵母
    return phonetic_initial + phonetic_final

def hanzi_to_phonetic(text, heteronym=False):
    """将汉字文本转换为表音拼写，可以结合语义处理句子但目前只用来处理单字"""
    if pypinyin is None:
        return [text]  # 中日文混用场景无 pypinyin 时直出原文
    # 获取拼音
    pinyin_list = pinyin(text, style=Style.TONE3, heteronym=heteronym)
    
    result = []
    for item in pinyin_list:
        if not item: # 非汉字字符
            result.append("")
            continue
            
        # 处理多音字
        pronunciations = []
        for py in item:
            phonetic_form = convert_pinyin_to_phonetic(py)
            pronunciations.append(phonetic_form)
        
        # 去重并选择第一个发音
        unique_prons = list(dict.fromkeys(pronunciations))
        result.append(unique_prons[0])
    return result

# 日语语境下的字母表音（アルファベットのカタカナ読み）
_ALPHA_JA_PRON = {
    'a': 'ee',   'b': 'bii',  'c': 'shii',     'd': 'dii',     'e': 'ii',
    'f': 'efu',  'g': 'jii',  'h': 'eichi',    'i': 'ai',      'j': 'jee',
    'k': 'kee',  'l': 'eru',  'm': 'emu',      'n': 'enu',     'o': 'oo',
    'p': 'pii',  'q': 'kyuu', 'r': 'aaru',     's': 'esu',     't': 'tii',
    'u': 'yuu',  'v': 'bui',  'w': 'daburyuu', 'x': 'ekkusu',
    'y': 'wai',  'z': 'zetto',
}


def _is_ja_initialism(word):
    """判断日文行内的拉丁串是否按日语字母音逐字读（VIP→ブイアイピー，JK→ジェーケー，H→エイチ）。

    仅对「单字母」或「2~4 位全大写缩写」按字母音逐字展开；
    普通英文单词（如 win / Win / love / kiss）交由 process_english_word 处理，
    避免把 win-win 错误拼成 daburyuu-ai-enu。
    """
    if not (word and word.isascii() and word.isalpha()):
        return False
    return len(word) == 1 or (word.isupper() and len(word) <= 4)


# 全角拉丁 → 半角，统一判定（含 ｗ 网络梗与 ＪＫ 等全角缩写）
_FW2HW = str.maketrans(
    'ａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ'
    'ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺ',
    'abcdefghijklmnopqrstuvwxyz'
    'ABCDEFGHIJKLMNOPQRSTUVWXYZ')


def _is_warai(token):
    """网络梗 w（草/笑）：token 纯由 w/ｗ 组成（可连写 www）时跳过不发音。

    真实含 w 的英文词（Win/Web/Wow…）还含其它字母，不会被误杀。
    """
    norm = token.translate(_FW2HW).lower()
    return len(norm) > 0 and set(norm) == {'w'}


def _initialism_to_ja(word):
    """ＪＫ → [('J', 'jee'), ('K', 'kee')]，每字母独立成 token 便于对齐。"""
    return [(ch, _ALPHA_JA_PRON[ch.lower()]) for ch in word]


def haruhi_eng_pron(result_list, ja_context=False):
    """英语分音节注音、数字注音：把 type=1(英文)/type=4(数字) 元素补上 pron。

    ja_context=True（日文行）时，大写字母缩写按日语字母音展开而非英语发音。
    """
    new_list = []
    for item in result_list:
        if item.get('type') == 1:
            new_elements = get_norm_surface(item)
            if ja_context:
                hw = new_elements.translate(_FW2HW)
                if _is_warai(hw):
                    continue  # 网络梗 w（草/笑）不发音，跳过该 token
                if _is_ja_initialism(hw):
                    pairs = _initialism_to_ja(hw)
                else:
                    pairs = process_english_word(hw)
            else:
                pairs = process_english_word(new_elements)
            new_list.extend([{'orig': char, 'type': 1, 'pron': pron}
                             for char, pron in pairs])
        elif item.get('type') == 4:
            norm_surface = normalize_numbers(get_norm_surface(item))
            pron = number_to_japanese(norm_surface)
            new_list.append({'orig': get_norm_surface(item), 'type': 4, 'pron': pron})
        else:
            new_list.append(item)
    return new_list


def _parse_ja_tokens(line, lang, sokuon_split, hatsuon_split):
    """解析日文/日英混排行：{振假名}、[隐式注音]、普通字符。"""
    tokens = re.split(r'(\{.*?\}|\[.*?\])', line)
    result = []
    for token in tokens:
        if not token:
            continue
        # 处理振假名结构 {漢字|假名}
        if token.startswith('{') and token.endswith('}'):
            content = token[1:-1]
            parts = content.split('|')
            if len(parts) != 2:
                raise ValueError(f"注音格式错误：{token}")
            kanji, ruby_text = parts
            ruby_text = sylla_split(ruby_text, sokuon_split, hatsuon_split)
            if len(ruby_text) < 1:
                # 空振假名 {漢字|} 无法产生任何音素。
                # 早期实现直接 raise, 会让整行解析失败、该条样本被静默丢弃;
                # 而这类结构通常只是单个字典外字 (如非日文汉字) 读不出,
                # 不应牵连整句。此处降级为跳过该注音块, 保留其余内容。
                continue
            result.append({'orig': kanji, 'type': 2, 'ruby': ruby_text[0]})
            if len(ruby_text) >= 2:
                for i in range(1, len(ruby_text)):
                    result.append({
                        # 后续音节只用于 CTC 对齐，不是可见的表层文本。
                        # 若把假名写进 orig，字幕/LRC 导出会把注音泄露回正文。
                        'orig': '',
                        F.RUBY_PLACEHOLDER: True,
                        'type': 2,
                        'ruby': ruby_text[i]
                    })
        # 隐式注音 [字符|romaji]（仅当严格满足 [非空|纯英文romaji] 时按辅助注音解析，
        # 普通方括号文本如 [会長]/[キス] 降级走普通字符路径，避免抛 ValueError 整行崩溃）
        elif (
            token.startswith('[')
            and token.endswith(']')
            and '|' in token[1:-1]
            and len(token[1:-1].split('|')) == 2
            and token[1:-1].split('|')[0]
            and is_english(token[1:-1].split('|')[1])
        ):
            kanji, ruby_text = token[1:-1].split('|')
            result.append({'orig': kanji, 'type': 5, 'pron': ruby_text})
        # 处理普通字符
        else:
            # 预先剔除中点分隔符，避免与小假名发生错误粘连
            clean_token = ''.join(c for c in token if c not in SEPARATOR_KANA)
            if clean_token and all(c in PROLONG_SYMBOLS for c in clean_token):
                if result and result[-1].get('type') in (2, 3):
                    if result[-1].get('type') == 2:
                        result[-1]['ruby'] = result[-1].get('ruby', '') + clean_token
                    result[-1]['orig'] = result[-1].get('orig', '') + clean_token
                    continue
            units = sylla_split(clean_token, sokuon_split, hatsuon_split)
            if lang == 'ja':
                for unit in units:
                    if not unit:
                        continue
                    if is_kana(unit) or is_english(unit):
                        result.append({'orig': unit, 'type': 3})
                    else:
                        result.append({'orig': unit, 'type': 0})
            elif lang == 'jaen':
                for unit in units:
                    if not unit:
                        continue
                    if is_kana(unit):
                        result.append({'orig': unit, 'type': 3})
                    elif is_english(unit) or is_english_punctuation(unit):
                        if result and result[-1].get('type') == 1:
                            result[-1]['orig'] += unit
                        elif is_english(unit):
                            result.append({'orig': unit, 'type': 1})
                        else:
                            result.append({'orig': unit, 'type': 0})
                    elif is_number(unit):
                        if result and result[-1].get('type') == 4:
                            result[-1]['orig'] += unit
                        else:
                            result.append({'orig': unit, 'type': 4})
                    elif unit in SYMBOL_TO_PRONS:
                        result.append({'orig': unit, 'type': 5, 'pron': SYMBOL_TO_PRONS[unit]})
                    else:
                        result.append({'orig': unit, 'type': 0})
    return result


def _parse_zhen_tokens(line):
    """解析中文行：[隐式注音]、汉字、英文、数字等。"""
    tokens = re.split(r'(\[.*?\])', line)
    result = []
    for token in tokens:
        if not token:
            continue
        if token.startswith('[') and token.endswith(']'):
            content = token[1:-1]
            parts = content.split('|')
            if len(parts) != 2:
                raise ValueError(f"注音格式错误：{token}")
            kanji, ruby_text = parts
            if not is_english(ruby_text):
                raise ValueError(f"辅助注音格式错误：{token}")
            result.append({'orig': kanji, 'type': 5, 'pron': ruby_text})
        else:
            for char in token:
                if char in SEPARATOR_KANA:
                    continue
                if is_kanji(char):
                    result.append({'orig': char, 'type': 3, 'pron': hanzi_to_phonetic(char)[0]})
                elif is_english(char) or is_english_punctuation(char):
                    if result and result[-1].get('type') == 1:
                        result[-1]['orig'] += char
                    elif is_english(char):
                        result.append({'orig': char, 'type': 1})
                    else:
                        result.append({'orig': char, 'type': 0})
                elif is_number(char):
                    if result and result[-1].get('type') == 4:
                        result[-1]['orig'] += char
                    else:
                        result.append({'orig': char, 'type': 4})
                elif char in SYMBOL_TO_PRONS:
                    result.append({'orig': char, 'type': 5, 'pron': SYMBOL_TO_PRONS[char]})
                else:
                    result.append({'orig': char, 'type': 0})
    return result


def _annotate_pron(result):
    """为 type=0/2/3 元素标注单字罗马音（含促音借音处理）。原地修改并返回。"""
    postpron = None
    for i in range(len(result) - 1, -1, -1):
        if result[i].get('type') in (0, 2, 3):
            ruby_now = get_norm_ruby(result[i])
            if result[i].get('type') != 0 and ruby_now and ruby_now[-1] in ('っ', 'ッ'):
                # 统计末尾连续促音（含触发字符本身），句末/无借音时一并丢弃，
                # 中段有借音时按个数双写后字辅音（stutter 链 グッッ 等也能正确处理）
                run = len(ruby_now) - len(ruby_now.rstrip('っッ'))
                base = ruby_now[:-run] if run < len(ruby_now) else ''
                # 剥除促音前残留的孤立延音符（如 ーっ / ーーッ），防止 pykakasi 产出非法 '-'
                base_clean = ''.join(c for c in base if c not in PROLONG_SYMBOLS)
                if postpron and postpron[0].isalpha():
                    # 有后字可借辅音：geminate 双写（中段促音）
                    cons = postpron[0]
                    if cons == 'c':
                        cons = 't'
                    if base_clean:
                        prefix = safe_kks_convert(base_clean).replace('-', '')
                        pron = prefix + cons * run
                    else:
                        # 句首/短句首结合促音（如 って、っき）：前面没有前置元音可闭塞，
                        # 促音收缩至后续假名，自身不产生多余辅音 token，
                        # 彻底防止前向抛射吸附与 identical-token CTC blank 撕扯
                        is_clause_onset = True
                        for k in range(i - 1, -1, -1):
                            o_k = result[k].get('orig', '')
                            if o_k in (' ', '\t'):
                                continue
                            if o_k not in _PUNCT_OR_SIL and _is_text_token(result[k]):
                                is_clause_onset = False
                            break
                        if is_clause_onset:
                            pron = ''
                        else:
                            pron = cons * run
                else:
                    # 段末 / 后字无可借辅音：
                    if base_clean:
                        pron = safe_kks_convert(base_clean).replace('-', '')
                    else:
                        # 独立促音（声门闭塞音 [ʔ] + 气流包络保持）：映射为 'q'
                        # 注：原为 "'*"，但 '*' 是 MMS_FA tokenizer 运行时追加的
                        # 通配符（id=28），并非模型输出类（aux 仅 28 类，合法 id
                        # 0~27），作 CTC target 会越界。'q'（id=26）是词表内真实
                        # 喉塞音音素，语义等价且不越界。
                        pron = "q"
            else:
                num_prolong = 0
                idx = len(ruby_now) - 1
                while idx >= 0 and ruby_now[idx] in PROLONG_SYMBOLS:
                    num_prolong += 1
                    idx -= 1
                if num_prolong > 0:
                    base_chars = ruby_now[:idx + 1].lstrip(''.join(PROLONG_SYMBOLS))
                    base_pron = safe_kks_convert(base_chars).replace('-', '') if base_chars else ''
                    if base_pron:
                        v = base_pron[-1]
                        # 判定是否为「子句末尾拖音」（type=3 且后方紧接标点/换行/行尾，或仅隔单音节 ん/ン 后接边界）：
                        # 句尾拖音若展开为 5+2*(N-1) 个重复元音，因右侧无辅音锚点阻挡，CTC 会跨越静音
                        # 强行吞入下一句 1~3.6 秒以凑齐 5~11 个元音峰；收拢为标准 2 拍后，真实长尾音
                        # 由 Step 1 声学拖尾延续精准接管，既不截断拖音又彻底消除句尾过冲。
                        is_clause_final_drawl = False
                        if result[i].get('type') == 3:
                            k_nxt = i + 1
                            if k_nxt < len(result) and result[k_nxt].get('orig', '') in ('ん', 'ン'):
                                k_nxt += 1
                            if k_nxt >= len(result) or result[k_nxt].get('type') == 0:
                                is_clause_final_drawl = True
                        # 汉字注音中的标准单长音符 ー（如 UniDic 产出的 じょーず / さいこー / こーふん）
                        # 属正常 2 拍日语长音，按 2 拍展开（joo / koo），不再强行展开为 5 连元音（jooooo）
                        # 导致 CTC 目标要求 5 个 blank 隔开的元音峰而打崩实词锚点。
                        is_kanji_std_long = (result[i].get('type') == 2 and num_prolong == 1)
                        if is_clause_final_drawl or is_kanji_std_long:
                            add_count = 0 if (len(base_pron) >= 2 and base_pron[-2] == v) else 1
                        else:
                            # 假名词中显式拖音（如 おぉ～い / ろぉ～く）保留既有 5+2*(N-1) 展开
                            add_count = 4 + 2 * (num_prolong - 1)
                        pron = base_pron + v * add_count
                    else:
                        # 孤立长音符（如标点后的独立 ー/～）无前置元音可延续，按无声符号置空，
                        # 避免 pykakasi 返回 '-' 混入对齐音素序列。
                        pron = ''
                else:
                    ruby_clean = ruby_now.lstrip(''.join(PROLONG_SYMBOLS))
                    pron = safe_kks_convert(ruby_clean).replace('-', '') if ruby_clean else ''
            result[i]['pron'] = pron
        postpron = result[i].get('pron', tail_pron)
    return result


def _fix_number_counter_sandhi(result):
    """修正常见「阿拉伯数字 + 量词」连读促音（如 1回→ikkai、1発→ippatsu、10回→jukkai、6回→rokkai、8回→hakkai）。"""
    _SOKUON_K_COUNTERS = {'回', '個', '軒', '件', '箇所', 'ヶ所', 'か月', 'ヶ月', '巻', '曲', '階'}
    _SOKUON_P_COUNTERS = {'発', '杯', '本', '匹', '分', '歩', '泊', '篇', '編'}
    _SOKUON_S_COUNTERS = {'歳', '才', '冊', '足', '席', '節'}
    _SOKUON_T_COUNTERS = {'通', '点', '頭', '滴', '丁'}
    n = len(result)
    for i in range(n - 1):
        if result[i].get('type') != 4:
            continue
        num_str = normalize_numbers(get_norm_surface(result[i])).strip()
        if not num_str.isdigit():
            continue
        nxt = result[i + 1]
        nxt_surf = get_norm_surface(nxt).strip()
        if not nxt_surf:
            continue
        first_c = nxt_surf[0]
        nxt_pron = nxt.get('pron', '')
        val = int(num_str)
        last_digit = val % 10
        if nxt_surf in _SOKUON_K_COUNTERS or first_c in ('回', '個'):
            if last_digit == 1 and result[i].get('pron', '').endswith('ichi'):
                result[i]['pron'] = result[i]['pron'][:-4] + 'ik'
            elif last_digit == 6 and result[i].get('pron', '').endswith('roku'):
                result[i]['pron'] = result[i]['pron'][:-4] + 'rok'
            elif last_digit == 8 and result[i].get('pron', '').endswith('hachi'):
                result[i]['pron'] = result[i]['pron'][:-5] + 'hak'
            elif val > 0 and last_digit == 0 and result[i].get('pron', '').endswith('juu'):
                result[i]['pron'] = result[i]['pron'][:-3] + 'juk'
        elif nxt_surf in _SOKUON_P_COUNTERS or first_c in ('発', '杯', '本', '匹', '分'):
            if last_digit in (1, 6, 8) or (val > 0 and last_digit == 0):
                # 1/6/8/10 + h/f 量词发生半浊音化 + 促音（1発→ip+patsu, 1分→ip+pun）
                if nxt_pron.startswith('fu'):
                    nxt['pron'] = 'pu' + nxt_pron[2:]
                elif nxt_pron.startswith('h'):
                    nxt['pron'] = 'p' + nxt_pron[1:]
                if nxt.get('pron', '').startswith('p'):
                    if last_digit == 1 and result[i].get('pron', '').endswith('ichi'):
                        result[i]['pron'] = result[i]['pron'][:-4] + 'ip'
                    elif last_digit == 6 and result[i].get('pron', '').endswith('roku'):
                        result[i]['pron'] = result[i]['pron'][:-4] + 'rop'
                    elif last_digit == 8 and result[i].get('pron', '').endswith('hachi'):
                        result[i]['pron'] = result[i]['pron'][:-5] + 'hap'
                    elif val > 0 and last_digit == 0 and result[i].get('pron', '').endswith('juu'):
                        result[i]['pron'] = result[i]['pron'][:-3] + 'jup'
            elif last_digit == 3 and (nxt_surf in ('本', '杯', '匹') or first_c in ('本', '杯', '匹')):
                # 3本→sanbon, 3杯→sanbai, 3匹→sanbiki
                if nxt_pron.startswith(('h', 'p')):
                    nxt['pron'] = 'b' + nxt_pron[1:]
            elif last_digit in (2, 4, 5, 7, 9):
                # 2/4/5/7/9 + 本/杯/匹/発/分 保持清音 h/f（修复 UniDic 把 2本 误读成 nipon）
                if nxt_pron.startswith(('p', 'b')):
                    if nxt_surf == '分' or first_c == '分':
                        nxt['pron'] = 'fu' + nxt_pron[2:] if nxt_pron.startswith(('pu', 'bu')) else 'f' + nxt_pron[1:]
                    else:
                        nxt['pron'] = 'h' + nxt_pron[1:]
        elif nxt_surf in _SOKUON_S_COUNTERS or first_c in ('歳', '才', '冊'):
            if last_digit == 1 and result[i].get('pron', '').endswith('ichi'):
                result[i]['pron'] = result[i]['pron'][:-4] + 'is'
            elif last_digit == 8 and result[i].get('pron', '').endswith('hachi'):
                result[i]['pron'] = result[i]['pron'][:-5] + 'has'
            elif val > 0 and last_digit == 0 and result[i].get('pron', '').endswith('juu'):
                result[i]['pron'] = result[i]['pron'][:-3] + 'jus'
        elif nxt_surf in _SOKUON_T_COUNTERS:
            if last_digit == 1 and result[i].get('pron', '').endswith('ichi'):
                result[i]['pron'] = result[i]['pron'][:-4] + 'it'
            elif last_digit == 8 and result[i].get('pron', '').endswith('hachi'):
                result[i]['pron'] = result[i]['pron'][:-5] + 'hat'
            elif val > 0 and last_digit == 0 and result[i].get('pron', '').endswith('juu'):
                result[i]['pron'] = result[i]['pron'][:-3] + 'jut'
        elif nxt_surf == '月' and 1 <= val <= 12:
            # 1月~12月: 月读 gatsu（4月→shigatsu, 7月→shichigatsu, 9月→kugatsu），修正 UniDic 误读 tsuki
            _MONTH_NUM = {4: 'shi', 7: 'shichi', 9: 'ku'}
            if val in _MONTH_NUM:
                result[i]['pron'] = _MONTH_NUM[val]
            # 清理可能附带的占位符并设 月 的读音为 gatsu
            nxt['pron'] = 'gatsu'
            k = i + 2
            while k < n and result[k].get(F.RUBY_PLACEHOLDER):
                result[k]['pron'] = ''
                k += 1
        elif nxt_surf == '日' and val >= 2:
            # 2日~10日 / 14日 / 20日 / 24日 特读，其余 >=11日 为 N+nichi（修正 2日→nika、3日→sanka、21日→nijuuichika）
            _SPECIAL_DAY = {
                2: ('futsu', 'ka'), 3: ('mik', 'ka'), 4: ('yok', 'ka'),
                5: ('itsu', 'ka'), 6: ('mui', 'ka'), 7: ('nano', 'ka'),
                8: ('you', 'ka'), 9: ('kokono', 'ka'), 10: ('too', 'ka'),
                14: ('juuyok', 'ka'), 20: ('hatsu', 'ka'), 24: ('nijuuyok', 'ka'),
            }
            if val in _SPECIAL_DAY:
                result[i]['pron'], nxt['pron'] = _SPECIAL_DAY[val]
                k = i + 2
                while k < n and result[k].get(F.RUBY_PLACEHOLDER):
                    result[k]['pron'] = ''
                    k += 1
            elif val >= 11 and nxt_pron == 'ka':
                nxt['pron'] = 'nichi'
    return result


def _fix_ha_he(result):
    """通用读音修正：优先使用 fugashi(UniDic) 词性精确修正助词 は→wa、へ→e（同时覆盖含汉字句与纯假名句）。

    仅在 fugashi 不可用时回退至 Janome + min_error_split。原地修改并返回。
    """
    has_ha_or_he = any(
        item.get('type') in (2, 3) and item.get('orig') in ('は', 'へ')
        for item in result
    )
    if not has_ha_or_he:
        return result

    # 构造带字符偏移的表层串（保留标点以维持完整语境，供 fugashi 精确识别助词）
    surf_parts = []
    item_offsets = {}  # char_offset -> result_idx（仅记录单字 は/へ 项）
    cursor = 0
    for idx, item in enumerate(result):
        if item.get(F.RUBY_PLACEHOLDER):
            continue
        o = item.get('orig', '')
        if not o or o == '\n':
            continue
        if item.get('type') in (2, 3) and o in ('は', 'へ'):
            item_offsets[cursor] = idx
        surf_parts.append(o)
        cursor += len(o)
    if not item_offsets:
        return result
    full_surface = ''.join(surf_parts)

    # ── 主路径：fugashi + UniDic（纯假名句与含汉字句均可精确判定助词）──
    _BREATH_KANA_BEFORE_HA = frozenset('あぁんっッはふひへほうぅえぇおぉ')
    ra = _get_ruby_annotator()
    tagger = getattr(ra, '_tagger', None) if ra is not None else None
    if tagger is not None:
        try:
            pos = 0
            prev_word = None
            for word in tagger(full_surface):
                ws = word.surface
                if not ws:
                    continue
                st = full_surface.find(ws, pos)
                if st < 0:
                    st = pos
                pos = st + len(ws)
                if ws not in ('は', 'へ') or st not in item_offsets:
                    prev_word = word
                    continue
                feat = word.feature
                pos1 = getattr(feat, 'pos1', None)
                pron_f = getattr(feat, 'pron', None)
                r_idx = item_offsets[st]
                # 助词 は / へ 必须紧接在前置实词之后：
                # 位于句首、或紧邻标点/停顿/空白之后的独立「は」「へ」（如 んっ…は…、は、はい、…へ…）
                # 均属喘息/感叹/结巴重复，绝不可误改作助词 wa / e。
                prev_is_boundary = (r_idx == 0)
                if not prev_is_boundary:
                    prev_it = result[r_idx - 1]
                    prev_o = prev_it.get('orig', '')
                    if (
                        prev_it.get('type') == 0
                        and not prev_it.get('pron')
                    ) or prev_o in _PUNCT_OR_SIL or prev_o in ('\n', '「', '『', '（', '(', '【'):
                        prev_is_boundary = True
                if prev_is_boundary:
                    prev_word = word
                    continue

                if ws == 'は':
                    # 保护笑声/喘息（如 あは♡、あは、んはあっ、んはあああっ）：
                    # 若前词是感叹词或单假名喘息词（区别于 お兄さん 末尾的 さん），或后接小假名/延音/促音，均保持 ha。
                    prev_w_surf = prev_word.surface if prev_word is not None else ''
                    prev_w_pos1 = getattr(getattr(prev_word, 'feature', None), 'pos1', None) if prev_word is not None else None
                    is_breath_prev = (
                        prev_w_pos1 == '感動詞'
                        or prev_w_surf in _BREATH_KANA_BEFORE_HA
                    )
                    nxt_o = result[r_idx + 1].get('orig', '') if r_idx + 1 < len(result) else ''
                    is_breath_next = bool(nxt_o) and nxt_o[0] in ('ぁ', 'ー', '～', '〜', '~', 'っ', 'ッ')
                    if not is_breath_prev and not is_breath_next and pos1 == '助詞' and pron_f == 'ワ':
                        result[r_idx]['pron'] = 'wa'
                elif ws == 'へ':
                    if pos1 == '助詞' and pron_f == 'エ':
                        result[r_idx]['pron'] = 'e'
                prev_word = word
            return result
        except Exception as _e:
            logger.warning('fugashi 助词 は/へ 修正异常，回退 Janome (%s: %s)', type(_e).__name__, _e)

    # ── 回退路径：Janome + pykakasi + min_error_split ──
    line_pron_list = [item['pron'] for item in result]
    line_surface = ''.join([get_norm_surface(i) for i in result])
    if any(is_kanji(c) for c in line_surface):
        try:
            token_phonetic = ''.join([token.phonetic for token in _get_tokenizer().tokenize(line_surface)])
        except Exception as _e:
            logger.warning('Janome 分词失败，助词 は/へ 读音修正降级为表层串 (%s: %s)', type(_e).__name__, _e)
            token_phonetic = line_surface
        line_kks = _get_kks().convert(token_phonetic)
        line_roma = ''.join([i['hepburn'] for i in line_kks]) if line_kks else ''
        line_roma_proc = min_error_split(line_pron_list, line_roma)
        if line_roma_proc is not None:
            for i in range(len(result)):
                if result[i]['type'] in (2, 3):
                    try:
                        if result[i]['orig'] == 'は' and line_roma_proc[i] == 'wa':
                            if (i == 0 and result[i]['type'] == 3 and len(result) > 1
                                    and result[1]['orig'] in ('?', '？')):
                                continue
                            result[i]['pron'] = 'wa'
                        elif result[i]['orig'] == 'へ' and line_roma_proc[i] == 'e':
                            result[i]['pron'] = 'e'
                    except Exception as _e:
                        logger.warning('修正助词 は/へ 读音时出错 (%s: %s)', type(_e).__name__, _e)
    return result


def _rescue_isolated_sokuon(result):
    """兜底：整行无任何可发音 token 却含促音时，给首个促音一个 'q' 占位音。

    ASMR 台本常见 「っ…♡」「…っ！」 这类只有促音+标点的喘息行：促音在
    _annotate_pron 里因无后字可借辅音被丢成空串，导致整行 romaji 为空、
    被下游当作不可对齐样本整条丢弃。映射为 'q'（声门塞音+气音），作为对齐锚点。
    """
    if any(item.get('pron') for item in result):
        return result
    for item in result:
        if item.get('orig') in ('っ', 'ッ'):
            item['pron'] = "q"
            item['type'] = 3
            break
    return result


_PUNCT_OR_SIL = {'…', '...', '.', '、', '。', '！', '!', '？', '?', '♪', '♡', '♥', '☆', '★', ' ', '\t', '~', '〜', '-', 'ー', '・'}


def _merge_consecutive_punctuation(result):
    """将连续无发音的标点符号/空白项（type 0, 无 pron）原子化合并为单一项。
    严格保留换行符 \n 作为独立边界，且前导开引号/开括号（「『（等）与词内延音符不与普通标点混并。
    """
    if not result:
        return result
    merged = []
    for item in result:
        if item.get('orig') == '\n':
            merged.append(item)
            continue
        is_punct = (item.get('type') == 0 and not item.get('pron') and not item.get(F.RUBY_PLACEHOLDER, False))
        if is_punct:
            if (
                merged
                and merged[-1].get('type') == 0
                and not merged[-1].get('pron')
                and merged[-1].get('orig') != '\n'
                and not merged[-1].get(F.RUBY_PLACEHOLDER, False)
                and (_is_open_bracket(item) == _is_open_bracket(merged[-1]))
                and (_is_prolong_mark(item) == _is_prolong_mark(merged[-1]))
            ):
                merged[-1]['orig'] = merged[-1].get('orig', '') + item.get('orig', '')
            else:
                merged.append(item)
        else:
            merged.append(item)
    return merged


def _rescue_sentence_head_sokuon(result):
    """句首独立促音（如 '......っ! それは'）在 ASMR 中表示惊叹/倒吸气，赋予音素 'q' 作为声学锚点。"""
    for i, item in enumerate(result):
        if item.get('orig') in ('っ', 'ッ'):
            is_bol = (i == 0) or all(
                result[k].get('orig') in _PUNCT_OR_SIL or (result[k].get('type') == 0 and not result[k].get('pron'))
                for k in range(i)
            )
            next_is_punct_or_none = (i == len(result) - 1) or all(
                result[k].get('orig') in _PUNCT_OR_SIL or (result[k].get('type') == 0 and not result[k].get('pron'))
                for k in range(i + 1, min(i + 3, len(result)))
            )
            if is_bol and (not item.get('pron') or item.get('pron') == 'e') and next_is_punct_or_none:
                item['pron'] = "q"
                item['type'] = 3
                break
    return result


def process_haruhi_line(line, lang='jaen', sokuon_split=False, hatsuon_split=True):
    """解析一行注音文本为元素列表。

    lang: 'ja' / 'jaen' / 'zhen' / 'auto'
    """
    if lang == 'auto':
        # 只要不是纯纯的中文无假名行，默认均按 jaen（日英混排）解析
        has_kana = any(is_hiragana(c) or is_katakana(c) for c in line)
        has_kanji_only = any(is_kanji(c) for c in line) and not has_kana and '{' not in line
        if has_kanji_only:
            lang = 'zhen'
        else:
            lang = 'jaen'

    if lang in ['ja', 'jaen']:
        # 仅当存在未被 {…|…} 包裹的裸汉字时才补调自动振假名，避免对已注音行重复扫表
        has_bare_kanji = any(
            is_kanji(ch)
            for seg in re.split(r'\{[^{}]*\}', line)
            for ch in seg
        )
        if has_bare_kanji:
            ra = _get_ruby_annotator()
            if ra is not None:
                try:
                    line = ra.annotate(line, use_yomikata=False)
                except Exception as _e:
                    msg = f"⚠ [haruraw2norm] RubyAnnotator 注音失败，按原文解析: {line[:40]!r} ({type(_e).__name__}: {_e})"
                    logger.warning(msg)
                    try:
                        print(msg, file=sys.stderr)
                    except Exception:
                        pass
        result = _parse_ja_tokens(line, lang, sokuon_split, hatsuon_split)
        result = haruhi_eng_pron(result, ja_context=True)
        result = _annotate_pron(result)
        result = _fix_number_counter_sandhi(result)
        result = _fix_ha_he(result)
        result = _rescue_isolated_sokuon(result)
        result = _rescue_sentence_head_sokuon(result)
        result = _merge_consecutive_punctuation(result)
    elif lang == 'zhen':
        result = _parse_zhen_tokens(line)
        # 数字先给英语吧
        result = haruhi_eng_pron(result)
        result = _merge_consecutive_punctuation(result)
    else:
        raise ValueError(f"不支持的 lang：{lang}")
    return result


if __name__=='__main__':
    logging.basicConfig(level=logging.INFO,
                        format='%(levelname)s:%(name)s:%(message)s')
    input_string = "{阻|はば}むも[の|n]は{無|な}い {身|み}{勝|かっ}{手|て}に More love, more jump!"
    parsed = process_haruhi_line(input_string)
    print(parsed)
