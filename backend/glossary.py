"""LE SSERAFIM glossary applied around local translation.

glossary.json (next to this file) is the single source of terms.
extension/glossary.js carries a copy of the same data for the Chrome
Translator draft path; tests/test_glossary.* fail if the two differ.
"""
import functools
import hashlib
import json
import re
from pathlib import Path

_DATA = json.loads(
    (Path(__file__).resolve().parent / "glossary.json").read_text(
        encoding="utf-8"))
# "pre_extension_only" is deliberately not used here: HY-MT already
# translates those words correctly, only Chrome Translator needs them.
PRE_REPLACE = [tuple(pair) for pair in _DATA["pre"]]
POST_REPLACE = [tuple(pair) for pair in _DATA["post"]]
# Part of the phrase-cache key, so editing the glossary drops old entries.
GLOSSARY_HASH = hashlib.sha256(
    json.dumps(_DATA, ensure_ascii=False, sort_keys=True).encode("utf-8")
).hexdigest()[:12]

# Hotwords for Qwen3-ASR decoding.
HOTWORDS = (
    "르세라핌 피어나 김채원 채원 사쿠라 허윤진 윤진 카즈하 홍은채 은채 "
    "LE SSERAFIM FEARNOT Chaewon Sakura Yunjin Kazuha Eunchae"
)


PRE_REPLACE.sort(key=lambda p: len(p[0]), reverse=True)
POST_REPLACE.sort(key=lambda p: len(p[0]), reverse=True)


@functools.lru_cache(maxsize=None)
def _term_pattern(src):
    """Whole-word pattern for a Korean term.

    Particles and endings (은/는/이/가/언니/하다...) may follow; any other
    Hangul means the term is just part of a longer word (연주하는, 스포츠).
    None for terms in other scripts, unless "not_before" lists what turns
    them into an everyday word (쌈무 먹고 싶어, さくらんぼ)."""
    unless = _DATA["not_before"].get(src)
    korean = re.search("[가-힣]", src)
    if not korean and not unless:
        return None
    pattern = re.escape(src) + (f"(?!{unless})" if unless else "")
    if korean:
        pattern = ("(?<![가-힣])" + pattern
                   + "(?=(?:" + _DATA["ko_suffix"] + "){0,3}(?![가-힣]))")
    return re.compile(pattern)


def apply_replacements(text, pairs):
    # pairs must be pre-sorted longest-first (done above at import)
    out = text
    for src, dst in pairs:
        if src in out:
            pattern = _term_pattern(src)
            out = (pattern.sub(lambda _m, dst=dst: dst, out) if pattern
                   else out.replace(src, dst))
    return out


# Proper names among the PRE_REPLACE results ("Chaewon", "Perfect Night"),
# as opposed to plain phrases ("light stick").
NAMES = sorted({dst for _src, dst in PRE_REPLACE
                if dst.istitle() or dst.isupper()}, key=len, reverse=True)
_NAME_ZH = dict(POST_REPLACE)


def glossary_terms(text):
    """(name, subtitle form) for the names that occur in a sentence after
    PRE_REPLACE. Names without a Chinese form stay as they are."""
    return [(name, _NAME_ZH.get(name, name)) for name in NAMES if name in text]


def strip_names(text):
    """text without glossary names, which are fine to leave untranslated."""
    for name in NAMES:
        text = text.replace(name, " ")
    return text


def script_lang(text, lang):
    """Trust the text's script over a model's language label."""
    hangul = sum("\uac00" <= ch <= "\ud7a3" or "\u3131" <= ch <= "\u318e"
                 for ch in text)
    kana = sum("\u3040" <= ch <= "\u30ff" and ch != "・" for ch in text)
    if hangul or kana:  # a stray character of the other one does not count
        return "ko" if hangul >= kana else "ja"
    letters = [ch for ch in text if ch.isalpha()]
    if letters and sum(ch <= "\u024f" for ch in letters) >= 0.8 * len(letters):
        return "en"
    # Mostly Chinese characters: Japanese can look like that ("乾杯"),
    # Korean and English cannot.
    han = sum("\u3400" <= ch <= "\u9fff" for ch in letters)
    if han and 2 * han >= len(letters) and lang not in ("ja", "zh", "yue"):
        return "zh"
    return lang


# One or two characters of another script inside a sentence are a slip of
# the recognizer ("말都 되잖아"); longer runs may be real code-switching
# ("ありがとう라고 했어요"), and so may a two-character word standing on its
# own ("오늘 最高!", "はい 그래요"). Latin words are never touched
# (BOOMPALA), nor is a counter after a digit ("3個").
_CJK_KANA = "\u3041-\u3096\u30a1-\u30fa\u30fc\u3400-\u9fff"
_STRAY_RE = {
    "ko": re.compile(f"(?<![\\d{_CJK_KANA}])[{_CJK_KANA}]{{1,2}}(?![{_CJK_KANA}])"),
    "ja": re.compile("(?<![\\d가-힣])[가-힣]{1,2}(?![가-힣])"),
}
_SOURCE_TERMS = {src for src, _dst in PRE_REPLACE}


def _is_own_word(match):
    before = match.string[:match.start()][-1:]
    after = match.string[match.end():][:1]
    return (match.group() in _SOURCE_TERMS
            or len(match.group()) == 2 and not before.isalnum()
            and not after.isdigit())  # "俺が512" is a slip


def strip_stray_script(text, lang):
    """text without stray characters that do not belong to its language."""
    pattern = _STRAY_RE.get(lang)
    if pattern is None:
        return text
    out = pattern.sub(lambda m: m.group() if _is_own_word(m) else "", text)
    # Unchanged, or so much of it is foreign that nothing is a "slip".
    if len(text) - len(out) >= sum(ch.isalpha() for ch in out):
        return text
    return text if out == text else " ".join(out.split())
