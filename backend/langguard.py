"""Is this recognizer output believable at all? Members speak Korean,
Japanese and English; SenseVoice likes to hear short Korean words as
Chinese or Cantonese, and Whisper sometimes as German or Spanish.

Pure text rules, no models. A doubtful draft is heard again before it is
shown (server.py, accurate.py); what stays garbled is shown as UNCLEAR
instead of being translated into fluent nonsense.
"""
import re
from collections import Counter
from difflib import SequenceMatcher

from glossary import PRE_REPLACE
from textguard import to_traditional

SPOKEN_LANGS = ("ko", "ja", "en")
UNCLEAR = "［聽不清］"
# Never worth translating. The other reasons only call for a second
# opinion: "han" (may be real Chinese) and "chant" (may be a real cheer).
GARBLED = frozenset(("cantonese", "other_script", "mixed", "foreign", "salad"))

_CANTONESE_RE = re.compile("[咩嚟啲唔嘅喺哋冇嘢咗啱嗰噉咁嗮佢]")
# 啊, 嗯, 哦: right in any language, no reason to doubt them. 唔 is
# Cantonese in a sentence, but alone it is how "음..." gets written.
_INTERJECTION_RE = re.compile(
    r"[啊嗯喔哦噢哇欸唉哎誒诶呀耶哈嘿呵嘻哼咦嗨唔嗚呜\s,，、.。!！?？~～…]+")
_HANGUL = "가-힣\u1100-\u11ff\u3131-\u318e"
_KANA = "\u3041-\u309f\u30a1-\u30fa\u30fc-\u30ff\uff66-\uff9f"
_HAN = "\u3005\u3400-\u9fff"
_LATIN = "A-Za-z\u00aa-\u024f\uff21-\uff5a"
_KNOWN_RE = re.compile(f"[{_HANGUL}{_KANA}{_HAN}{_LATIN}]")
# "去christma今有": a lower-case word stuck to a Chinese character. Names
# ("去Starbucks") and words set apart by a space ("So cute 最高") are fine.
_MIXED_RE = re.compile(
    f"(?<![A-Za-z])[a-z]{{3,}}(?=[{_HAN}])|(?<=[{_HAN}])[a-z]{{3,}}")
# Everyday words people do mix in, written without a space ("明日live").
_LOANWORD_RE = re.compile(
    "(?<![A-Za-z])(?:live|vlog|cute|happy|party|fans?|fighting|comeback"
    "|encore|debut|kpop|spoiler|pose|selfie)(?![A-Za-z])")
# Function words English does not have. Not la/las/los/le/de: LE SSERAFIM,
# Las Vegas, "la la la".
_FOREIGN_WORDS = frozenset(
    "der das und ist nicht ich ein eine auf wir el que una pero muy por"
    " une vous nous avec uma che".split())
_FOREIGN_LETTER_RE = re.compile("[ß-èêëì-îð-ɏ]")  # é and ï: café, naïve
# English words and brands with other accents.
_ACCENTED_WORDS = frozenset(
    "à déjà voilà crème brûlée jalapeño jalapeños piñata señorita façade"
    " hermès häagen über".split())
_SOURCE_TERMS = {src for src, _dst in PRE_REPLACE}
# Words after which a separate 야 is ordinary speech ("그 뭐 야", "아니 야").
# Names count too ("은채 야 이거 봐"), see _is_word_salad().
_BEFORE_YA = frozenset(
    ("아니", "진짜", "그거", "이거", "저거", "근데", "그래", "맞아", "잠깐",
     "정말", "이제", "우리", "언니", "오빠", "누구", "어디", "그게", "이게",
     "여기", "저기", "거기", "내꺼", "내거", "니꺼", "최고", "바보", "친구",
     "엄마", "아빠", "빨리", "지금", "오늘", "일단", "그냥", "가짜", "애기",
     "아기", "얘들", "다들", "하나", "공주"))
# Characters used to spell foreign names by sound: 歐馬羅.
_TRANSLIT = ("歐馬羅巴拉卡達瑪娜莎奧亞利里尼諾托塔多洛魯努米莫納菲法芙夫瓦維沃瓊波佩皮薩"
             "蘇斯西夏姆阿艾伊烏埃克科柯基奇吉加迦蓋戈格古庫赫霍胡雷萊勒路帕普布比貝伯德"
             "迪杜特提蒂爾")
# Real words that happen to consist of those characters only.
_TRANSLIT_WORDS = frozenset(
    ("提拉米蘇", "卡布奇諾", "莫吉托", "奧利奧", "比基尼", "法拉利", "特斯拉",
     "普拉達", "馬里奧", "西西里"))


def _repeated_word(text, chars, shortest):
    """(word, count) of the most frequent word made of these characters,
    written apart ("오마로 오마로") or together ("歐馬羅歐馬羅")."""
    words = Counter()
    for run in re.findall(f"[{chars}]{{{shortest},}}", text):
        unit = re.fullmatch(rf"(.{{{shortest},8}}?)\1+", run)
        word = unit[1] if unit else run
        words[word] += len(run) // len(word)
    return words.most_common(1)[0] if words else ("", 0)


def repeats_itself(text):
    """Some word is said three times or more ("그거 그거 그거 그거")."""
    return _repeated_word(text, r"\w", 1)[1] >= 3


def _is_chant(text):
    """Little else than one katakana word three or more times. Often
    Korean heard as Japanese ("オマロ? オマロ? オマロ?")."""
    word, count = _repeated_word(text, "\u30a1-\u30fa\u30fc", 3)
    return (count >= 3 and word not in _SOURCE_TERMS
            and 2 * count * len(word) >= sum(ch.isalnum() for ch in text))


def _is_word_salad(text):
    """Korean syllables that form no sentence ("자료 아려 야 맞아"): only
    scraps of one or two syllables, with a loose 야 in the middle. Kept
    this narrow because "나 이거 왜 안 돼" is a perfectly good sentence, and
    in a longer one 야 is most likely "hey"."""
    words = text.split()
    bare = [word.strip(",，、.。!！?？~～…") for word in words]
    if not 4 <= len(words) <= 5 or not all(
            re.fullmatch("[가-힣]{1,2}", word) for word in bare):
        return False
    return any(bare[i] == "야" and words[i - 1] == bare[i - 1]
               and len(bare[i - 1]) == 2 and bare[i - 1] not in _BEFORE_YA
               and bare[i - 1] not in _SOURCE_TERMS
               for i in range(1, len(bare) - 1))


def suspect_reason(text, lang):
    """Why this text is probably misheard, "" when it looks fine. lang is
    the label after script_lang(); only the script itself is trusted."""
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return ""
    if _INTERJECTION_RE.fullmatch(text):
        return ""
    native = len(re.findall(f"[{_HANGUL}{_KANA}]", text))
    # In a mostly Korean or Japanese sentence such a character is a slip.
    if _CANTONESE_RE.search(text) and 2 * native < len(letters):
        return "cantonese"
    if len(letters) - len(_KNOWN_RE.findall("".join(letters))) \
            >= 0.3 * len(letters):
        return "other_script"
    if native:
        if lang == "ko" and _is_word_salad(text):
            return "salad"
        return "chant" if _is_chant(text) else ""
    if _MIXED_RE.search(_LOANWORD_RE.sub(" ", text)):
        return "mixed"
    if 2 * len(re.findall(f"[{_HAN}]", text)) >= len(letters):
        return "han"
    words = re.findall("[a-z\u00df-\u024f]+", text.lower())
    foreign = sum(word in _FOREIGN_WORDS
                  or bool(_FOREIGN_LETTER_RE.search(word)
                          and word not in _ACCENTED_WORDS) for word in words)
    return "foreign" if foreign and 4 * foreign >= len(words) else ""


def same_words(first, second):
    """Two recognizers wrote (nearly) the same Chinese sentence."""
    first, second = ("".join(ch for ch in to_traditional(text) if ch.isalnum())
                     for text in (first, second))
    return SequenceMatcher(None, first, second).ratio() >= 0.5


def is_translit_repeat(source, translated):
    """A word nobody understood, spelled out by sound three times or more
    ("오마로 오마로 오마로" -> "歐馬羅歐馬羅歐馬羅"). A repeated word that was really
    translated ("就是那個那個那個", "安可！安可！安可！") does not match."""
    word, count = _repeated_word(translated, _TRANSLIT, 3)
    return (count >= 3 and word not in _TRANSLIT_WORDS
            and _repeated_word(source, r"\w", 2)[1] >= 3)
