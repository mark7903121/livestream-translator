"""Accuracy stage: Whisper correction + HY-MT local translation.

Both are optional. If model files are missing or a stage fails, the caller
falls back to the fast SenseVoice + Chrome Translator path.
"""
import functools
import io
import json
import os
import re
import secrets
import socket
import wave
import subprocess
import sys
import threading
import time
import urllib.request
from collections import Counter, deque
from pathlib import Path

import numpy as np

import drops
import learning
from glossary import (GLOSSARY_HASH, HOTWORDS, POST_REPLACE, PRE_REPLACE,
                      apply_replacements, glossary_terms, script_lang,
                      strip_names, strip_stray_script)
from langguard import (GARBLED, SPOKEN_LANGS, UNCLEAR, is_translit_repeat,
                       repeats_itself, same_words, suspect_reason)
from textguard import collapse_repeats, is_laughter, to_traditional

BASE = Path(__file__).resolve().parent
QWEN_DIR = BASE / "models" / "qwen3-asr"
HY_DIR = BASE / "models" / "hy-mt"
HY_MODELS = {
    "1.8b": HY_DIR / "HY-MT1.5-1.8B-Q6_K.gguf",
    "7b": HY_DIR / "HY-MT1.5-7B-Q4_K_M.gguf",
}
LLAMA_DIR = BASE / "tools" / "llama"
LLAMA_PORT = 8766
# Without a key any web page could use llama-server. New on every start.
LLAMA_API_KEY = secrets.token_hex(16)
WHISPER_DIR = BASE / "tools" / "whisper"
WHISPER_MODEL = Path(os.environ.get(
    "WLT_WHISPER_MODEL",
    BASE / "models" / "whisper" / "ggml-large-v3-turbo-q8_0.bin"))
WHISPER_PORT = 8767
# whisper-server knows no key. It answers any web page, and its /load opens
# whatever file it is told to. Only this process knows the path.
WHISPER_SECRET_PATH = "/" + secrets.token_hex(16)
WHISPER_LOG = BASE / "logs" / "whisper.log"
WHISPER_WARMUP_MAX_MS = 1500   # second synthetic clip slower than this: off
WHISPER_SLOW_MS = 2500         # a live correction slower than this is "slow"
WHISPER_SLOW_LIMIT = 3         # this many slow ones in a row: off
# A stuck server must not hold up every following sentence.
WHISPER_TIMEOUT_S = 10
# Hearing a sentence before it is known to be over is only worth it when it
# is fast, and the sentence itself has to wait for a stuck attempt.
EARLY_TIMEOUT_S = 1.5
# Room for about 100 tokens on 7B, more than 12 s of speech should need. Later
# than this the correction would mostly be dropped as stale anyway.
HY_TIMEOUT_S = 5
# Generating slower than this (tokens/s) means the GPU is not really doing
# the work, most likely because its memory is full.
HY_MIN_SPEED = {"7b": 15, "1.8b": 40}
HY_SPEED_MIN_TOKENS = 4        # shorter answers say nothing about the speed
HY_SLOW_MS = 1500              # one sentence, including a retry
HY_SLOW_LIMIT = 3              # this many slow ones in a row: 7B -> 1.8B
CONTEXT_MAX_CHARS = 200        # source text; llama-server runs with -c 1024
MIN_TOKENS, MAX_TOKENS = 64, 256
MAX_TOKENS_RETRY = 384         # once, when an answer was cut off
PROMPT_VERSION = "p6"     # new prompt or guards: retires cached phrases
# Whisper keeps only the last ~224 prompt tokens, so the member names go
# last: whatever gets cut off is never the names.
PROMPT_MAX_TOKENS = 200
WHISPER_PROMPTS = {
    "ko": "춘식이, 멤버들, 핌봉, 안티프래자일, 언포기븐, 피어리스, 퍼펙트 나잇, 스파게티, 퓨어플로우, 임퓨리티스, 붐팔라, 위버스, 응원봉, 포토카드, 컴백, 타이틀곡, 쌈무, 꾸라, 제니퍼, 즈하, 만채, 르세라핌, 피어나, 김채원, 사쿠라, 허윤진, 카즈하, 홍은채",
    "ja": "アンチフラジャイル、BOOMPALA、ウィバース、ペンライト、トレカ、カムバック、ルセラフィム、ピオナ、チェウォン、サクラ、ユンジン、カズハ、ウンチェ",
    "en": "ANTIFRAGILE, UNFORGIVEN, FEARLESS, Perfect Night, EASY, CRAZY, HOT, SPAGHETTI, BOOMPALA, PUREFLOW, Impurities, Blue Flame, livestream platform, light stick, photo card, comeback, LE SSERAFIM, FEARNOT, Chaewon, Sakura, Yunjin, Kazuha, Eunchae",
}
SHORT_PHRASES = {
    "안녕": "你好", "안녕하세요": "你好", "감사합니다": "謝謝",
    "고마워요": "謝謝", "ありがとう": "謝謝",
    "ありがとうございます": "謝謝", "ありがとうございました": "謝謝",
}

LANG_NAMES = {"ko": "Korean", "ja": "Japanese", "en": "English",
              "zh": "Chinese", "yue": "Cantonese"}

# The language Whisper is told to hear, most likely one first. It changes only
# on strong evidence: Whisper itself, asked without a language, writes another
# one in this many long sentences in a row. Estimates, not measured.
LANG_PRIORITY = ("ko", "ja", "en")
SWITCH_SENTENCES = 2
SWITCH_MIN_SPEECH_MS = 1500
EVIDENCE_MIN_LENGTH = 6   # characters, a Latin word counts as two
# Asking costs a second Whisper run. Once the language was confirmed this
# often in a row, only every third long sentence is checked.
CHECK_SETTLED = 2
CHECK_EVERY = 3
CHECK_MAX_SAMPLES = 6 * 16000
CHECK_TIMEOUT_S = 3

# Only with WLT_LANG=auto, where the draft has a say in the language:
# SenseVoice likes to hear Korean as Japanese. These limits decide whether
# a Japanese draft is believed; estimates, not measured on real broadcasts.
SESSION_SENTENCES = 20   # what the broadcast usually speaks: the last 20...
SESSION_MIN = 5          # ...and nothing is "usual" before this many
KOREAN_SHARE = 0.7
JA_MIN_SPEECH_MS = 1500  # enough speech to believe both recognizers
JA_LATELY = (2, 5)       # or 2 of the last 5 sentences were Japanese
KATAKANA_SHARE = 0.7     # of the letters: Korean spelled out by sound


def lang_setting():
    """WLT_LANG: ko, ja or en stay as chosen, "auto" detects the language of
    every sentence. "" (not set): Korean until there is strong evidence."""
    value = os.environ.get("WLT_LANG", "").strip().lower()
    if value in ("", "auto", *LANG_PRIORITY):
        return value
    print("WLT_LANG must be ko, ja, en or auto; ignoring it.", flush=True)
    return ""


class SessionLanguages:
    """The language of one connection. locked is what Whisper is told to
    hear, "" with "auto". The SenseVoice draft never has a say in it.

    With "auto" the languages of the last sentences count instead. Only what
    Whisper confirmed gets in, so a misheard draft cannot make the next one
    look right."""

    def __init__(self, setting="auto"):
        self._recent = deque(maxlen=SESSION_SENTENCES)
        self.locked = "" if setting == "auto" else setting or LANG_PRIORITY[0]
        self.switches = 0
        self._may_switch = setting == ""
        self._agreed = 0     # checks in a row that confirmed the language
        self._unchecked = 0  # long sentences since the last check
        self._other = ""     # what the last checks heard instead...
        self._count = 0      # ...and how many of them in a row

    def wants_check(self, spoken_ms):
        """Should Whisper hear this sentence again without a language? Call
        once per sentence. Short ones prove nothing."""
        if not self._may_switch or spoken_ms < SWITCH_MIN_SPEECH_MS:
            return False
        self._unchecked += 1
        return self._agreed < CHECK_SETTLED or self._unchecked >= CHECK_EVERY

    def checked(self, lang):
        """The language such a check found, "" if it says nothing. True when
        this changed the locked one."""
        self._unchecked = 0
        if not lang:
            return False
        if lang == self.locked:
            self._agreed += 1
            self._other, self._count = "", 0
            return False
        self._agreed = 0
        self._count = self._count + 1 if lang == self._other else 1
        self._other = lang
        if self._count < SWITCH_SENTENCES:
            return False
        self.locked = lang
        self.switches += 1
        self._other, self._count = "", 0
        return True

    def doubt(self):
        """Whisper wrote another language than it was told: check the next
        long sentences. That alone changes nothing."""
        self._agreed = 0

    def add(self, lang):
        if lang in SPOKEN_LANGS:
            self._recent.append(lang)

    def main(self):
        """The most frequent language, Korean as long as nothing is known."""
        top = Counter(self._recent).most_common(1)
        return top[0][0] if top else "ko"

    def mostly_korean(self):
        count = len(self._recent)
        return (count >= SESSION_MIN
                and self._recent.count("ko") >= KOREAN_SHARE * count)

    def japanese_lately(self):
        enough, last = JA_LATELY
        return list(self._recent)[-last:].count("ja") >= enough


def mostly_katakana(text):
    letters = [ch for ch in text if ch.isalpha()]
    katakana = sum("\u30a1" <= ch <= "\u30fa" or ch == "\u30fc"
                   for ch in letters)
    return bool(letters) and katakana >= KATAKANA_SHARE * len(letters)


def heard_language(text):
    """ko, ja or en: the script of what Whisper wrote when it was not told a
    language. "" when that proves nothing: too little text, something it made
    up, or Korean spelled out in katakana."""
    text = collapse_repeats(text)
    if correction_problem(text) or _length(text) < EVIDENCE_MIN_LENGTH:
        return ""
    lang = script_lang(text, "")
    if suspect_reason(text, lang) or (lang == "ja" and mostly_katakana(text)):
        return ""
    return lang if lang in SPOKEN_LANGS else ""


def _estimate_tokens(text):
    """Rough Whisper token count, good enough to stay under the limit."""
    return int(sum(0.4 if ch.isascii() else 1.5 for ch in text)) + 1


def whisper_prompt(lang_hint):
    """Built-in prompt; empty when the language is not known to be
    ko/ja/en, since a prompt would bias the recognizer toward it.

    With WLT_LEARN_TERMS=on, learned terms go in front as far as the
    token budget allows."""
    base = WHISPER_PROMPTS.get(lang_hint, "")
    if not base or not learning.TERMS_IN_PROMPT:
        return base
    prompt = base
    # Best term first, so the weakest ones end up at the very front,
    # where Whisper would cut first.
    for term in learning.learned_terms(lang_hint, exclude_text=base):
        longer = f"{term}, {prompt}"
        if _estimate_tokens(longer) <= PROMPT_MAX_TOKENS:
            prompt = longer
    return prompt


# Sign-offs and credits Whisper invents on silence or music, matched on
# lower-case text without spaces and punctuation. A real "좋아요" alone is
# everyday speech and must pass.
_HALLUCINATION_RE = re.compile(
    "구독.{0,6}좋아요|좋아요.{0,6}구독|구독.{0,4}(?:부탁|눌러)|시청해?주셔서감사|"
    "한글자막|자막제공|^mbc뉴스|"
    "ご視聴ありがとう|チャンネル登録|高評価.{0,6}(?:お願い|よろしく)|"
    "thank(?:s|you)(?:somuch)?forwatching|likeandsubscribe|pleasesubscribe|"
    "subscribeto(?:my|the|our)channel|點讚.{0,4}訂閱|点赞.{0,4}订阅")


def _squash(text):
    return "".join(ch for ch in text.lower() if ch.isalnum())


@functools.lru_cache(maxsize=16)
def _prompt_term_pattern(prompt):
    terms = {_squash(term) for term in re.split("[,、]", prompt)} - {""}
    return "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True))


def _echoes_prompt(text, prompt):
    """True when 3+ different prompt terms follow each other directly."""
    term = _prompt_term_pattern(prompt)
    if not term:
        return False
    return any(len(set(re.findall(term, run.group()))) >= 3
               for run in re.finditer(f"(?:{term}){{3,}}", _squash(text)))


def correction_problem(corrected, prompt=""):
    """Why a correction looks hallucinated, "" when it looks fine."""
    bare = _squash(corrected)
    if not bare:
        return "empty"
    if "www." in corrected or "http" in corrected:
        return "url"
    if _HALLUCINATION_RE.search(bare):
        return "credits"
    if _echoes_prompt(corrected, prompt):
        return "prompt_echo"
    return ""


def count_problems(heard, prompt=""):
    """(text to show, problem). Hallucinations and repeats are counted, not
    held back; repeats are folded. Only without any words there is nothing
    to show. A text with a problem is no example to learn from."""
    text = collapse_repeats(heard)
    if heard.strip() and not text:
        text, problem = collapse_repeats(heard, keep=True), "repeat"
    else:
        problem = correction_problem(text, prompt)
    if problem:
        drops.note(f"whisper_{problem}")
    return ("" if problem == "empty" else text), problem


# Numerals a translation may legitimately turn into digits. Broad on
# purpose: a stray number left in is better than a real one removed.
_NUMERAL_RE = re.compile(
    r"\d|하나|둘|셋|넷|다섯|여섯|일곱|여덟|아홉|스물|스무|서른|마흔|쉰|예순|일흔|여든|아흔"
    r"|(?:한|두|세|네|열)\s?(?:살|시|개|명|번|달|잔|장|곡|마리|가지)|열\s?(?:한|두|세|네)"
    r"|[일이삼사오육칠팔구십백천만억]{2,}"
    r"|(?!이번|이분)[일이삼사오육칠팔구십백천만억]\s?"
    r"(?:년|월|일|시|분|초|살|세|번|개월|명|위|점|원|회|화|호|층|주|등|퍼센트|프로)"
    r"|[二三四五六七八九十百千万〇]|一(?![緒番応生旦般部])"
    # "정답은 칠이에요", "두 사람", "원 투 쓰리"
    r"|(?<![가-힣])[영공일이삼사오육칠팔구십백천만](?:이에요|예요|입니다|이요|요)?"
    r"\s*(?:[.,!?~]|$)"
    r"|(?<![가-힣])(?:한|두|세|네|몇)\s?(?:사람|분|팀|곳)"
    r"|원[\s,]*투|쓰리|파이브|식스|세븐|제로"
    r"|ひとつ|ふたつ|みっつ|よっつ|いつつ|はたち|ひとり|ふたり|じゅう|ひゃく"
    r"|ゼロ|ワン|ツー|スリー|零"
    r"|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve"
    r"|\w+teen|(?:twen|thir|for|fif|six|seven|eigh|nine)ty|hundreds?"
    r"|thousands?|millions?|zero|once|twice|dozens?|first|second|third|half)\b",
    re.I)


def strip_stray_number(source, translated):
    """Drop a trailing number the model appended out of nowhere. Not the
    end of a name, date or longer number: 2NE1, 3:30, 12/26."""
    if _NUMERAL_RE.search(source):
        return translated
    return re.sub(r"[\s,，、]*(?<![A-Za-z\d.:/~-])\d{1,4}\s*$", "", translated)


# "3만" -> "3萬" or "30,000": the digits may change, so leave them alone.
_MAGNITUDE_RE = re.compile(
    r"\d\s?(?:[천백만억千百万億]|thousand|million|billion|k\b)", re.I)
_THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3})")
_HAN_DIGITS = "零一二三四五六七八九"
# The same in the translation: 10000 -> "1萬", "一萬五千".
_ZH_MAGNITUDE_RE = re.compile(
    rf"\d\s?[千百萬億]|[{_HAN_DIGITS}兩十百千][萬億]")
_COUNTER = "個人|個|人|名|位|次|元|塊|分鐘|分|點|號|歲|年|天|張|件|集|樓"
_QUANTITY = "數量|數目|數字|人數|總數|次數|金額|價格|號碼|編號|分數"
_QUANTITY_SOURCE_RE = re.compile(
    r"수량|개수|갯수|숫자|인원|번호|금액|가격|점수|횟수|총"
    r"|数|番号|金額|価格|値段|number|amount|price|score|count|total", re.I)
_CURRENCY = "韓元|韓圓|韓幣|日圓|日元|日幣|美元|美金|台幣|塊錢|元(?![素旦件])"
_CURRENCY_SOURCE_RE = re.compile(
    r"[\d십백천만억]\s*(?:원(?!래)|엔|불)|달러|달라|유로|위안|가격|얼마|돈|값"
    r"|円|ドル|ウォン|ユーロ|\d\s*元|いくら|値段|[$€£₩¥￦￥]"
    r"|\b(?:won|yen|dollars?|bucks?|euros?|price|costs?|money)\b", re.I)
# A source number without a counter: punctuation, a particle or another
# word follows. Anything unclear counts as having one.
_BARE_NUMBER_RE = re.compile(
    r"(?<![\d.:])(\d+)(?!\d|[.:]\d)"
    r"(?:이에요|예요|입니다|이요|요|[은는이가을를도]|です|だよ|だ)?"
    r"(?=\s*(?:[.。!！?？~…,，、]|$)"
    r"|\s+(?!\s|개|갯|명|분|인|살|세|시|초|년|월|일|주|달|번|회|화|호|차|위|등|점"
    r"|층|장|잔|곡|권|병|대|벌|판|박|건|쪽|도|원|엔|천|만|억|백|마리|가지|조각"
    r"|사람|팀|곳|군데|종|그릇|컵|캔|통|줄|박스|세트|학년|반|단"
    r"|키로|킬로|센|미터|퍼|프로|[個人名歳才時分秒年月日回円本枚番位点号階]))")


def _numbers(text):
    return [int(n) for n in re.findall(r"\d+", _THOUSANDS_RE.sub("", text))]


def _same_number(said, shown):
    """3 PM as 15, 15時 as 下午3點, born in '06 as 2006."""
    return shown - said in (0, 12, -12, 1900, 2000)


def _said_in_words(n, text):
    """兩三個 for 2~3, 3點半 for 3:30, 百分之百 for 100%."""
    if n < 10:
        return bool(re.search("[二兩]" if n == 2 else _HAN_DIGITS[n], text))
    return n in (30, 50) and "半" in text or n == 100 and "百分之百" in text


def _chinese_number_pattern(n):
    """Regex for n (0-9999) written in Chinese numerals, None if larger."""
    if n > 9999:
        return None
    out, gap = "", False
    for unit, name in ((1000, "千"), (100, "百"), (10, "十"), (1, "")):
        digit = n // unit % 10
        if digit:
            out += ("零" if gap else "") + _HAN_DIGITS[digit] + name
            gap = False
        elif out:
            gap = True
    out = (out[1:] if out.startswith("一十") else out) or "零"
    out = re.sub("二(?=[千百]|$)", "[二兩]", out)
    return f"(?<![{_HAN_DIGITS}兩十百千萬]){out}(?![{_HAN_DIGITS}兩十百千萬])"


def _drop_invented_units(source, translated, lang):
    """The source says only "435": no "數量是 435", no "435 個"."""
    out = translated
    if _numbers(source) and not _QUANTITY_SOURCE_RE.search(source):
        out = re.sub(rf"的?(?:{_QUANTITY})(?:大約|大概)?(?:是|為|有)?\s*(?=\d)",
                     " ", out).strip()
    plain = _THOUSANDS_RE.sub("", source)
    numbers = re.findall(r"\d+", plain)
    # "at 5." does mean 5 點
    bare = [] if lang == "en" else _BARE_NUMBER_RE.findall(plain)
    for n in set(numbers):
        units = []
        if not _CURRENCY_SOURCE_RE.search(plain):
            units.append(_CURRENCY)
        if bare.count(n) == numbers.count(n):
            # Only at the end of a phrase: "3 케이크" does need 3個蛋糕.
            units.append(rf"(?:{_COUNTER})(?=\s*(?:[.。!！?？,，~…]|$))")
        if units:
            out = re.sub(rf"(?<!\d)(?<!\d[.,])({',?'.join(n)})"
                         rf"\s*(?:{'|'.join(units)})", r"\1", out)
    if out != translated:
        drops.note("number_unit_removed")
    return out


def guard_numbers(source, translated, lang=""):
    """(translation, a source number is missing). Repairs what is certain:
    trailing extras, Chinese numerals, one swapped number, made-up units."""
    out = strip_stray_number(source, translated)
    if _MAGNITUDE_RE.search(source) or _ZH_MAGNITUDE_RE.search(out):
        return out, False
    want, have = _numbers(source), _numbers(out)
    missing = []
    for n in want:
        if (any(_same_number(n, shown) for shown in have)
                or _said_in_words(n, out)):
            continue
        pattern = _chinese_number_pattern(n)
        if pattern is None or not re.search(pattern, out):
            missing.append(n)
        elif n > 10:  # 四百三十五 -> 435; "三個人" may stay
            out = re.sub(pattern, str(n), out, count=1)
    # Numbers spoken as words ("스물다섯") may turn into digits.
    spoken = _NUMERAL_RE.search(re.sub(r"\d+", "", source))
    extra = [] if spoken else [
        shown for shown in have
        if not any(_same_number(n, shown) for n in want)]
    # 435 -> 453 is a slip; 1 (시간) -> 60 (分鐘) is not.
    if (len(missing) == 1 and len(extra) == 1
            and len(str(missing[0])) == len(str(extra[0]))):
        out = re.sub(rf"(?<!\d){extra[0]}(?!\d)", str(missing.pop()),
                     _THOUSANDS_RE.sub("", out), count=1)
        drops.drop("number_changed", "source number put back")
    elif extra:
        drops.drop("number_added")
    return _drop_invented_units(source, out, lang), bool(missing)


# --- prompt text in the output ---
# Labels of this and earlier prompt formats, and ones the model makes up.
_LABEL_RE = re.compile(
    r"(?:(?P<other>(?:上一句|前一句|上句|前文|上文)的?(?:原文|譯文|翻譯|內容)"
    r"|術語對照|原文)"
    r"|(?P<result>(?:以下是)?(?:翻譯結果|譯文))"
    r"|(?P<current>(?:需要|要|待)翻譯的(?:內容|文本|文字|句子)"
    r"|Segment to translate))\s*[：:]\s*|\n")
# A label at the very end, possibly cut off: "...呢。需要翻譯的內"
_CUT_LABEL_RE = re.compile(
    r"(?:^|(?<=[。！？!?…~～\s]))(?:(?:需要|要|待)翻譯的(?:內容?|文[本字]?|句子?)"
    r"|(?:上一句|前一句|前文|上文)的?(?:原文?|譯文?))$")
_LEAK_SENTENCE_RE = re.compile(
    r"[^。！？!?\n]*(?:台灣繁體中文|直播字幕風格|只輸出(?:這一句的)?譯文"
    r"|只需要輸出翻譯|不要(?:輸出標籤|額外解釋|附加任何說明)|省略的主詞"
    r"|專有名詞的固定譯法|片段就翻片段|數字照原文保留"
    r"|參考[上下]面的(?:信息|翻譯)|不需要翻譯上文| 翻譯成 )[^。！？!?\n]*[。！？!?]?")
_LEAK_BLOCK_RE = re.compile(r"<(context|terms)>.*?(?:</\1>|$)", re.S)
_LEAK_SOURCE_RE = re.compile(r"<source>.*?</source>", re.S)
_LEAK_TAG_RE = re.compile(r"</?(?:source|target|context|terms)>|</?[a-z]*$")


def strip_prompt_leak(text):
    """The translation without prompt labels, tags and instructions, and
    without the previous sentences they introduce; "" if nothing is left."""
    out = _LEAK_BLOCK_RE.sub("\n", text)
    without_source = _LEAK_SOURCE_RE.sub("\n", out)
    out = _LEAK_TAG_RE.sub("", without_source if without_source.strip() else out)
    parts, kind, start = [], None, 0  # (label before it, text)
    for match in _LABEL_RE.finditer(out):
        parts.append((kind, out[start:match.start()]))
        kind, start = match.lastgroup, match.end()  # None after a line break
    parts.append((kind, out[start:]))
    results = [i for i, (kind, part) in enumerate(parts)
               if kind == "result" and part.strip()]
    kept = [re.sub(r"^[-•]\s+", "", part.strip())
            for kind, part in parts[results[-1] if results else 0:]
            if kind != "other" and part.strip()]
    out = _LEAK_SENTENCE_RE.sub("", "\n".join(kept)).strip()
    return _CUT_LABEL_RE.sub("", out).strip()


# --- far more text than the sentence has ---
def _length(text):
    """Characters; a Latin word or a number counts as two."""
    cjk = re.findall("[가-힣\u3131-\u3163\u3041-\u3096\u30a1-\u30fa"
                     "\u3400-\u9fff]", text)
    return len(cjk) + 2 * len(re.findall(r"[a-z\u00c0-\u024f]+|\d+", text, re.I))


def is_too_long(source, translated):
    """Chinese is normally shorter than its source. 1.5 times as long (and
    not just a few characters more) means something was added, usually the
    previous sentence."""
    length = _length(source)
    return _length(translated) > max(1.5 * length, length + 6)


# --- untranslated output ---
# Hangul or kana, whichever the source was: neither belongs in a Chinese
# subtitle. ㅋㅋ and ㅠㅠ may stay, so no single jamo.
_ASIAN_NATIVE = "[가-힣\u3041-\u3096\u30a1-\u30fa\u30fc]"
_NATIVE_RE = {"ko": _ASIAN_NATIVE, "ja": _ASIAN_NATIVE, "en": "[a-z]"}
_NATIVE_SHARE = {"ko": 0.3, "ja": 0.3, "en": 0.8}


def is_echo(source, translated, lang):
    """True when (much of) the "translation" is still source language.
    Same rule as isEcho() in extension/glossary.js."""
    native = _NATIVE_RE.get(lang)
    letters = "".join(ch for ch in strip_names(translated) if ch.isalpha())
    if native is None or not letters:
        return False
    if letters.isascii() and (letters.isupper() or len(letters) <= 2):
        return False  # OK, MBTI
    if _squash(source) == _squash(translated):
        # An all-kanji sentence ("乾杯") can be right as it is.
        return bool(re.search(native, source, re.I))
    if not re.search("[\u3400-\u9fff]", letters):
        return True
    return (len(re.findall(native, letters, re.I))
            >= _NATIVE_SHARE[lang] * len(letters))


def check_translation(source, translated, lang):
    """(text, problem). text is "" when this output must not be shown at
    all; that is worth one retry. A problem with a text is only counted."""
    if not translated.strip():
        return "", "mt_empty"
    clean = strip_prompt_leak(translated)
    if not _squash(clean):
        # Only punctuation came back, or only prompt text did.
        return "", "mt_prompt_leak" if _squash(translated) else "mt_empty"
    if _squash(clean) != _squash(translated):
        drops.note("mt_prompt_leak_stripped")
    out = collapse_repeats(clean, keep=repeats_itself(source))
    if not out:
        return "", "mt_repeat"
    if out != clean:
        drops.note("mt_repeat_folded")
    if is_echo(source, out, lang):
        return "", "mt_echo"
    if is_translit_repeat(source, clean):  # before folding: it counts
        return "", "mt_translit_repeat"
    out, missing = guard_numbers(source, out, lang)
    if is_too_long(source, out):
        return out, "mt_too_long"
    return out, "number_missing" if missing else ""


def hy_model_choice():
    """"7b", "7b-force" (never switch to 1.8B) or anything else: 1.8B."""
    return os.environ.get("WLT_HY_MODEL", "").strip().lower()


def hy_model_candidates():
    """Downloaded HY-MT models, preferred first: 1.8B unless
    WLT_HY_MODEL=7b or 7b-force; the other one is only a fallback."""
    want_7b = hy_model_choice() in ("7b", "7b-force")
    order = ("7b", "1.8b") if want_7b else ("1.8b", "7b")
    return [HY_MODELS[name] for name in order if HY_MODELS[name].exists()]


def hy_min_speed(model_name):
    return next((HY_MIN_SPEED[size] for size, path in HY_MODELS.items()
                 if path.name == model_name), 0)


def llama_load_info(lines):
    """Layers on the GPU, model size and buffers per device from
    llama-server's startup log; the raw lines if they look different."""
    text = "\n".join(lines)
    layers = re.search(r"offloaded \d+/\d+ layers to GPU", text)
    if not layers:
        raw = [line.strip() for line in lines if re.search(
            r"offload|buffer size|file size|memory|error|warn", line, re.I)]
        return ("layer count not found, raw log: "
                + (" | ".join(raw[:8]) or "nothing about it"))
    size = re.search(r"file size\s*=\s*([\d.]+ [MG]iB)", text)
    buffers = {(device, kind): float(mib) for device, kind, mib in re.findall(
        r"(\S+)\s+(model|KV|compute|output) buffer size\s*=\s*([\d.]+) MiB",
        text)}
    devices = {}
    for (device, _kind), mib in buffers.items():
        devices[device] = devices.get(device, 0) + mib
    return (f"{layers.group()}, model {size.group(1) if size else '?'}, buffers "
            + (", ".join(f"{d} {mib:.0f} MiB" for d, mib in devices.items())
               or "?"))


def gpu_memory():
    """Dedicated memory in use by all programs. Unlike the layer count
    this shows an overfull card: Windows then quietly moves "GPU" memory to
    the far slower shared memory."""
    try:
        return " | ".join(subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        ).stdout.split("\n")).strip(" |") or "unknown"
    except Exception:
        return "unknown (no nvidia-smi)"


def keep_startup_log(stream, lines, loading):
    """Reads the server's output as long as it runs, since a full pipe
    would block it. Lines are kept only while the model is loading; later
    ones are thrown away, they might contain what was said."""
    with stream:
        for raw in stream:
            if loading.is_set():
                lines.append(raw.decode("utf-8", errors="replace").rstrip())


def whisper_device_info(log_text):
    """The GPU/CPU lines from whisper-server's startup log."""
    lines = [line.strip() for line in log_text.splitlines()
             if re.search(r"\bdevice \d+:|using \S+ backend|no GPU found",
                          line, re.I)]
    return " | ".join(dict.fromkeys(lines)) or "unknown (not in the log)"


def pick_port(preferred):
    """preferred, or any free port when it is taken. A server left over from
    an earlier run would otherwise answer in place of the new one."""
    for port in (preferred, 0):
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                continue
            chosen = probe.getsockname()[1]
        if chosen != preferred:
            print(f"Port {preferred} is busy, using {chosen}. If a "
                  "llama-server or whisper-server from an earlier run is "
                  "still open, end it in Task Manager: it holds GPU memory.",
                  flush=True)
        return chosen
    return preferred


def whisper_secret_path(exe):
    """WHISPER_SECRET_PATH, or "" when this build cannot use it: with an
    option it does not know, whisper-server would refuse to start."""
    try:
        shown = subprocess.run([str(exe), "--help"], capture_output=True,
                               timeout=30)
        if b"--request-path" in shown.stdout + shown.stderr:
            return WHISPER_SECRET_PATH
    except Exception:
        pass
    print("Starting whisper-server without protection from web pages: its "
          "--help does not show --request-path.", flush=True)
    return ""


def has_died(server):
    """True when the child process behind a recognizer or translator ended
    without being asked to."""
    proc = getattr(server, "_proc", None)
    return proc is not None and proc.poll() is not None


class QwenRecognizer:
    def __init__(self, num_threads=4):
        import sherpa_onnx

        required = ["conv_frontend.onnx", "encoder.int8.onnx",
                    "decoder.int8.onnx", "tokenizer"]
        missing = [n for n in required if not (QWEN_DIR / n).exists()]
        if missing:
            raise FileNotFoundError(f"Qwen3-ASR files missing: {missing}")
        self._rec = sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
            conv_frontend=str(QWEN_DIR / "conv_frontend.onnx"),
            encoder=str(QWEN_DIR / "encoder.int8.onnx"),
            decoder=str(QWEN_DIR / "decoder.int8.onnx"),
            tokenizer=str(QWEN_DIR / "tokenizer"),
            num_threads=num_threads,
            max_total_len=768,
            max_new_tokens=256,
            hotwords=HOTWORDS,
        )

    def transcribe(self, samples, lang_hint=""):
        stream = self._rec.create_stream()
        name = LANG_NAMES.get(lang_hint)
        if name:
            try:
                stream.set_option("language", name)
            except Exception:
                pass
        stream.accept_waveform(16000, samples)
        self._rec.decode_stream(stream)
        text = stream.result.text.strip()
        # Some exports prefix "language Korean<asr_text>".
        if "<asr_text>" in text:
            text = text.split("<asr_text>", 1)[1].strip()
        return text


class WhisperRecognizer:
    """whisper.cpp server (CUDA build on Windows) as a child process."""

    _port = WHISPER_PORT
    _path = ""

    def __init__(self):
        if not WHISPER_MODEL.exists():
            raise FileNotFoundError(f"Whisper model missing: {WHISPER_MODEL}")
        exe_name = "whisper-server.exe" if os.name == "nt" else "whisper-server"
        candidates = list(WHISPER_DIR.rglob(exe_name))
        if not candidates:
            raise FileNotFoundError(f"{exe_name} not found under {WHISPER_DIR}")
        self._path = whisper_secret_path(candidates[0])
        self._port = pick_port(WHISPER_PORT)
        WHISPER_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(WHISPER_LOG, "wb") as log:  # overwritten on every start
            self._proc = subprocess.Popen(
                [
                    str(candidates[0]),
                    "-m", str(WHISPER_MODEL),
                    "--host", "127.0.0.1",
                    "--port", str(self._port),
                    "-l", "auto",
                    "-t", "4",
                    "-nt",
                    *(["--request-path", self._path] if self._path else []),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        try:
            self._wait_until_ready()
        except BaseException:  # nobody else could end the server
            self.close()
            raise

    def _wait_until_ready(self):
        deadline = time.time() + 180
        while time.time() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError("whisper-server exited during startup, "
                                   f"see {WHISPER_LOG}")
            try:
                with socket.create_connection(("127.0.0.1", self._port),
                                              timeout=2):
                    break
            except OSError:
                time.sleep(1)
        else:
            raise RuntimeError("whisper-server did not become ready in 180 s")
        info = whisper_device_info(
            WHISPER_LOG.read_text(encoding="utf-8", errors="replace"))
        print(f"Whisper device: {info} (log: {WHISPER_LOG})", flush=True)

    def transcribe(self, samples, lang_hint="", timeout=WHISPER_TIMEOUT_S,
                   retries=True, use_prompt=True):
        """retries=False turns off Whisper's re-decoding at higher
        temperatures, so a warm-up measures one plain decode.
        use_prompt=False: lang_hint is only a guess, do not bias it more."""
        buf = io.BytesIO()
        pcm = (samples.clip(-1, 1) * 32767).astype("<i2")
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(pcm.tobytes())
        boundary = "----wlt-whisper-boundary"
        fields = {
            # zh/yue are often mislabelled Korean or Japanese: let Whisper
            # detect the language itself, without a prompt.
            "language": lang_hint if lang_hint in WHISPER_PROMPTS else "auto",
            "temperature": "0.0",
            "response_format": "json",
            "prompt": whisper_prompt(lang_hint) if use_prompt else "",
        }
        if not retries:
            fields["temperature_inc"] = "0.0"
        body = b""
        for name, value in fields.items():
            body += (f"--{boundary}\r\nContent-Disposition: form-data; "
                     f'name="{name}"\r\n\r\n{value}\r\n').encode()
        body += (f"--{boundary}\r\nContent-Disposition: form-data; "
                 'name="file"; filename="segment.wav"\r\n'
                 "Content-Type: audio/wav\r\n\r\n").encode()
        body += buf.getvalue() + f"\r\n--{boundary}--\r\n".encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{self._port}{self._path}/inference",
            data=body,
            headers={"Content-Type":
                     f"multipart/form-data; boundary={boundary}"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return (data.get("text") or "").strip()

    def close(self):
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()
        self._proc = None


# The wording follows the formats HY-MT was trained on, with the sentence
# last. No tags: <source> belongs to its format-preserving mode, which
# answers with <target>...</target>, and that ended up in nearly every
# translation. New wording here also belongs in _LEAK_SENTENCE_RE.
TERMS_HEADER = "參考下面的翻譯："
INSTRUCTION = "把下面的文本翻譯成台灣繁體中文，注意只需要輸出翻譯後的結果，不要額外解釋："
CONTEXT_INSTRUCTION = ("參考上面的信息，把下面的文本翻譯成台灣繁體中文，"
                       "注意不需要翻譯上文，也不要額外解釋：")


def build_prompt(text, context=(), terms=()):
    """HY-MT prompt: the glossary names in this text, up to three previous
    sentences, the instruction, the text.

    Of the (source, translation) pairs in context only the source goes in.
    Copied into the answer it is recognized as untranslated; a copied
    translation would pass as a subtitle."""
    lines = []
    if terms:
        lines += [TERMS_HEADER, *(f"{a} 翻譯成 {b}" for a, b in terms), ""]
    lines += [source for source, _translation in context]
    lines.append(CONTEXT_INSTRUCTION if context else INSTRUCTION)
    return "\n".join(lines + [text])


def build_plain_prompt(text, lang=""):
    """Second attempt: a short instruction with the source language named
    and no context or terms the model could copy instead of translating."""
    name = {"ko": "韓文", "ja": "日文", "en": "英文"}.get(lang, "")
    return (f"將以下{name}文本翻譯成繁體中文，注意只需要輸出翻譯後的結果，"
            f"不要額外解釋：\n\n{text}")


def max_output_tokens(text):
    """Output budget: room for a full sentence, yet a runaway answer ends."""
    return max(MIN_TOKENS, min(MAX_TOKENS, int(len(text) * 2.5) + 32))


def trim_context(context, lang):
    """Newest (lang, source, translation) entries of the same language that
    fit the character budget, as (source, translation), oldest first. Only
    the source counts: build_prompt() leaves the translation out."""
    kept, used = [], 0
    for entry_lang, source, translated in reversed(context):
        used += len(source)
        if entry_lang != lang or used > CONTEXT_MAX_CHARS:
            break
        kept.append((source, translated))
    return kept[::-1]


class HyTranslator:
    """Runs llama-server (Vulkan build, GPU) as a child process."""

    model_name = ""
    tokens_per_second = None  # of the last answer, None if too short to tell
    _proc = None
    _port = LLAMA_PORT
    _stopped = False

    def __init__(self):
        models = hy_model_candidates()
        if not models:
            raise FileNotFoundError(f"HY-MT model missing in {HY_DIR}")
        exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
        candidates = list(LLAMA_DIR.rglob(exe_name))
        if not candidates:
            raise FileNotFoundError(f"{exe_name} not found under {LLAMA_DIR}")
        device_args = []
        try:
            listing = subprocess.run(
                [str(candidates[0]), "--list-devices"],
                capture_output=True, text=True, timeout=30,
            ).stdout
            for line in listing.splitlines():
                if "NVIDIA" in line or "RTX" in line or "GeForce" in line:
                    device_id = line.strip().split(":")[0].strip()
                    if device_id:
                        device_args = ["--device", device_id]
                        print(f"HY-MT using GPU device {device_id}: "
                              f"{line.strip()}", flush=True)
                    break
        except Exception:
            pass
        self._command = (candidates[0], device_args)
        self._load_first(models)

    def _load_first(self, models):
        """Start the first model that loads and return it."""
        for model in models:
            try:
                self._start(*self._command, model)
                self._model, self.model_name = model, model.name
                print(f"HY-MT model: {model.name}", flush=True)
                return model
            except Exception as exc:
                self._stop_server()
                print(f"HY-MT model {model.name} failed to load ({exc}).",
                      flush=True)
            except BaseException:  # Ctrl+C
                self._stop_server()
                raise
        raise RuntimeError("no HY-MT model could be loaded")

    def switch_model(self, model):
        """Run another model; False when it did not load and the old one is
        back. They share the port and the GPU memory, so the old server has
        to stop first."""
        old = self._model
        self._stop_server()
        return self._load_first([model, old]) is model

    def restart(self):
        """Load the same model again after llama-server crashed."""
        self._load_first([self._model])

    def _start(self, exe, device_args, model):
        self._port = pick_port(LLAMA_PORT)
        self._proc = subprocess.Popen(
            [
                str(exe),
                *device_args,
                "-m", str(model),
                "--host", "127.0.0.1",
                "--port", str(self._port),
                "-ngl", "99",
                "-c", "1024",
                "-fa", "on",
                "-b", "512", "-ub", "512",
                "--parallel", "1",
                "-lv", "4",  # "more info": layer and buffer lines, no debug
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            # Not as an argument, which other programs could read.
            env={**os.environ, "LLAMA_API_KEY": LLAMA_API_KEY},
        )
        lines, loading = [], threading.Event()
        loading.set()
        threading.Thread(target=keep_startup_log, daemon=True,
                         args=(self._proc.stdout, lines, loading)).start()
        deadline = time.time() + 120
        while time.time() < deadline:
            if self._stopped:
                raise RuntimeError("the backend is closing")
            if self._proc.poll() is not None:
                raise RuntimeError("llama-server exited during startup: "
                                   + " | ".join(lines[-3:]))
            ready = False
            try:
                with urllib.request.urlopen(
                    self._request("/health"), timeout=2
                ) as resp:
                    ready = resp.status == 200
            except Exception:
                time.sleep(1)
            if ready:
                loading.clear()
                memory = gpu_memory()
                print(f"HY-MT load: {llama_load_info(lines)}; GPU memory in "
                      f"use by all programs: {memory}", flush=True)
                return
        raise RuntimeError("llama-server did not become ready in 120 s")

    def _request(self, path, data=None):
        return urllib.request.Request(
            f"http://127.0.0.1:{self._port}{path}", data=data,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {LLAMA_API_KEY}"})

    def translate(self, text, lang="", context=(), plain=False):
        prepared = apply_replacements(text, PRE_REPLACE)
        prompt = (build_plain_prompt(prepared, lang) if plain else
                  build_prompt(prepared, context, glossary_terms(prepared)))
        limit = max_output_tokens(prepared)
        for max_tokens in (limit, min(MAX_TOKENS_RETRY, limit * 2)):
            out, truncated = self._complete(prompt, max_tokens)
            if not truncated:
                break
            # Already far too long: more tokens would only add more of it.
            runaway = is_too_long(prepared, out)
            drops.drop("mt_truncated", f"hit max_tokens {max_tokens}"
                       + (", runaway output" if runaway else ""))
            if runaway:
                break
        return apply_replacements(to_traditional(out), POST_REPLACE)

    def _complete(self, prompt, max_tokens):
        """(raw answer, it was cut off by max_tokens)"""
        self.tokens_per_second = None
        payload = json.dumps({
            "messages": [{
                "role": "user",
                "content": prompt,
            }],
            "max_tokens": max_tokens,
            "temperature": 0,
            "top_k": 20,
            "top_p": 0.6,
            "repeat_penalty": 1.05,
            "cache_prompt": True,
        }).encode("utf-8")
        req = self._request("/v1/chat/completions", payload)
        with urllib.request.urlopen(req, timeout=HY_TIMEOUT_S) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        # Many tokens = runaway output; low tok/s = GPU or VRAM contention.
        # prompt_n = prompt tokens not served from the prompt cache; the
        # cached ones come on top and cost no prompt_ms.
        timings = data.get("timings") or {}
        speed = float(timings.get("predicted_per_second") or 0)
        print(f"[hy-mt] predicted_n {timings.get('predicted_n')} "
              f"(max {max_tokens}), predicted_per_second {speed:.1f}, "
              f"prompt_n {timings.get('prompt_n')} "
              f"(plus cached {timings.get('cache_n')}), prompt_ms "
              f"{float(timings.get('prompt_ms') or 0):.0f}",
              flush=True)
        if speed and (timings.get("predicted_n") or 0) >= HY_SPEED_MIN_TOKENS:
            self.tokens_per_second = speed
            minimum = hy_min_speed(self.model_name)
            if speed < minimum:
                drops.note("hy_mt_slow")
                print(f"[slow] {speed:.1f} tokens/s, {self.model_name} should "
                      f"reach {minimum}: GPU memory is probably full",
                      flush=True)
        choice = data["choices"][0]
        finish = choice.get("finish_reason")
        truncated = (finish == "length" if finish else
                     (timings.get("predicted_n") or 0) >= max_tokens)
        return (choice["message"]["content"] or "").strip(), truncated

    def _stop_server(self):
        proc, self._proc = self._proc, None
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()

    def close(self):
        self._stopped = True  # also ends a model switch that is under way
        self._stop_server()


class AccurateStage:
    """Whisper (or Qwen) correction + HY-MT translation; either part may
    be absent."""

    _slow_translations = 0
    _switch_decided = False
    _switching = False  # llama-server is restarting, Chrome translates
    _whisper_restarted = False     # a crashed server gets one more chance
    _translator_restarted = False
    _closed = False
    _doubtful = False  # the last translation is too long or lacks a number

    def __init__(self, qwen_threads=4, use_qwen=False):
        self.qwen = None
        self.whisper = None
        self.translator = None
        self._slow_corrections = 0
        try:
            self._load(qwen_threads, use_qwen)
        except BaseException:  # the caller gets no object it could close
            self.close()
            raise

    def _load(self, qwen_threads, use_qwen):
        try:
            print("Starting Whisper GPU correction (whisper.cpp)...",
                  flush=True)
            self.whisper = WhisperRecognizer()
            self._warm_up_whisper()
        except Exception as exc:
            print(f"Whisper correction unavailable ({exc}).", flush=True)
        if not use_qwen:
            print("Qwen correction off (enable with --qwen); "
                  "HY-MT translation only.", flush=True)
        try:
            if not use_qwen:
                raise RuntimeError("disabled by default")
            print("Loading Qwen3-ASR correction model...", flush=True)
            self.qwen = QwenRecognizer(num_threads=qwen_threads)
            print("Qwen3-ASR ready.", flush=True)
        except Exception as exc:
            if use_qwen:
                print(f"Qwen3-ASR unavailable ({exc}); correction off.",
                      flush=True)
        try:
            print("Starting HY-MT local translation (llama.cpp GPU)...",
                  flush=True)
            self.translator = HyTranslator()
            print("HY-MT ready.", flush=True)
        except Exception as exc:
            print(f"HY-MT unavailable ({exc}); using Chrome translation.",
                  flush=True)
        if learning.ENABLED:
            entries, cache_ready, learned = learning.stats(self.cache_version)
            use = "in use" if learning.TERMS_IN_PROMPT else \
                "not used in the prompt, WLT_LEARN_TERMS=on enables"
            print(f"[learning] {entries} past sentences, "
                  f"{cache_ready} cached phrases, "
                  f"{learned} learned ASR terms ({use})", flush=True)

    def _warm_up_whisper(self):
        """Time two synthetic clips. The first pays one-off GPU setup; if
        the second is still slow, Whisper is most likely on the CPU."""
        noise = np.random.default_rng(0).normal(0, 0.01, 48000)
        try:
            for _ in range(2):
                started = time.perf_counter()
                self.whisper.transcribe(noise, "ko", timeout=30,
                                        retries=False)
                ms = int((time.perf_counter() - started) * 1000)
        except Exception as exc:
            self._disable_whisper(f"warm-up failed: {exc}")
            return
        if ms > WHISPER_WARMUP_MAX_MS:
            self._disable_whisper(
                f"warm-up took {ms} ms, limit {WHISPER_WARMUP_MAX_MS} ms; "
                "probably running on the CPU")
            return
        print(f"Whisper correction ready (warm-up {ms} ms).", flush=True)

    def _disable_whisper(self, reason):
        """Stop whisper-server and free its memory; the rest keeps going."""
        whisper, self.whisper = self.whisper, None
        print(f"Whisper correction disabled ({reason}). Drafts and "
              f"translation keep working. Details: {WHISPER_LOG}", flush=True)
        whisper.close()

    def _whisper_crashed(self):
        """Requests to a dead server fail only after a while and never
        count as slow, so every sentence would wait for nothing. Take it
        out and start it again once, in the background."""
        self._disable_whisper("whisper-server stopped by itself")
        if self._whisper_restarted:
            return
        self._whisper_restarted = True
        print("Starting Whisper again in the background (only once).",
              flush=True)
        threading.Thread(target=self._restart_whisper,
                         name="whisper-restart").start()

    def _restart_whisper(self):
        try:
            whisper = WhisperRecognizer()
        except Exception as exc:
            print(f"Whisper correction stays off ({exc}).", flush=True)
            return
        # No warm-up, live sentences may already be waiting: _watch_speed()
        # still turns it off when it is too slow.
        self._slow_corrections = 0
        self.whisper = whisper
        if self._closed:  # the backend was stopped in the meantime
            whisper.close()
        else:
            print("Whisper correction is back.", flush=True)

    @property
    def cache_version(self):
        """Phrase-cache version: translation model, glossary and prompt."""
        model = self.translator.model_name if self.translator else "none"
        return f"{model}:{GLOSSARY_HASH}:{PROMPT_VERSION}"

    @property
    def enabled(self):
        return (self.whisper is not None or self.qwen is not None
                or self.translator is not None)

    def _translate(self, text, lang, context):
        """Checked translation; "" when it failed, so that the caller falls
        back to Chrome instead of showing the source as a translation.
        UNCLEAR when no translator could make sense of it.

        Only an answer that must not be shown is worth a second run. One
        that is too long or lacks a number is counted and used as it is: a
        retry makes this sentence and all waiting ones later."""
        problem = ""
        self._doubtful = False
        for plain in (False, True):
            drops.note("mt_calls")
            try:
                out = self.translator.translate(
                    text, lang, () if plain else context, plain)
            except Exception as exc:
                timed_out = isinstance(exc, TimeoutError) or isinstance(
                    getattr(exc, "reason", None), TimeoutError)
                drops.drop("mt_timeout" if timed_out else "mt_error",
                           type(exc).__name__)
                break  # do not wait for a stuck server twice
            out, problem = check_translation(text, out, lang)
            if not problem:
                return out
            if out:
                drops.note(problem)
                self._doubtful = True
                return out
            drops.drop(problem, "gave up" if plain else "retrying")
        if problem == "mt_translit_repeat":
            drops.drop("asr_garbled", "word unknown to the translator")
            return UNCLEAR  # Chrome would only spell it out as well
        drops.drop("translation_failed", "Chrome translates instead")
        return ""

    def _watch_speed(self, corrector, asr_ms):
        """Turn off a recognizer that is too slow for live subtitles."""
        if corrector is self.whisper:
            slow = asr_ms > WHISPER_SLOW_MS
            self._slow_corrections = self._slow_corrections + 1 \
                if slow else 0
            if self._slow_corrections >= WHISPER_SLOW_LIMIT:
                self._disable_whisper(
                    f"{WHISPER_SLOW_LIMIT} corrections in a row took "
                    f"over {WHISPER_SLOW_MS} ms, last one {asr_ms} ms")
        if asr_ms > 10000 and corrector is self.qwen:
            # CPU correction this slow only causes lag and stale
            # subtitles; keep HY-MT translation, drop Qwen.
            print(f"Qwen correction took {asr_ms} ms; disabling it "
                  "to keep the PC responsive (HY-MT stays on).",
                  flush=True)
            self.qwen = None

    def _watch_translator(self, mt_ms):
        """Change from 7B to 1.8B, once, when 7B cannot keep up. Also start
        a crashed llama-server again."""
        if has_died(self.translator):
            self._translator_crashed()
            return
        name = self.translator.model_name
        speed = self.translator.tokens_per_second
        if mt_ms > HY_SLOW_MS or (speed and speed < hy_min_speed(name)):
            self._slow_translations += 1
        elif speed:  # a very short answer proves nothing either way
            self._slow_translations = 0
        if (self._slow_translations < HY_SLOW_LIMIT or self._switch_decided
                or name != HY_MODELS["7b"].name):
            return
        self._switch_decided = True
        why = (f"[slow] HY-MT 7B was too slow {HY_SLOW_LIMIT} times in a row "
               f"(last one {mt_ms} ms, {speed or 0:.1f} tokens/s; limits "
               f"{HY_SLOW_MS} ms, {hy_min_speed(name)} tokens/s)")
        small = HY_MODELS["1.8b"]
        if hy_model_choice() == "7b-force":
            print(f"{why}. Keeping it because of WLT_HY_MODEL=7b-force.",
                  flush=True)
        elif not small.exists():
            print(f"{why}. Keeping it: the 1.8B model is not downloaded, "
                  "start-backend.bat does that.", flush=True)
        else:
            print(f"{why}. Switching to 1.8B until the backend is restarted; "
                  "Chrome translates meanwhile. To keep 7B, set "
                  "WLT_HY_MODEL=7b-force before starting.", flush=True)
            self._switching = True
            threading.Thread(target=self._switch_translator, args=(small,),
                             name="hy-mt-switch").start()

    def _translator_crashed(self):
        if self._translator_restarted:
            print("llama-server stopped by itself again. Chrome translates "
                  "from now on.", flush=True)
            self.translator = None
            return
        self._translator_restarted = True
        print("llama-server stopped by itself. Starting it again in the "
              "background (only once); Chrome translates meanwhile.",
              flush=True)
        self._switching = True
        threading.Thread(target=self._restart_translator,
                         name="hy-mt-restart").start()

    def _restart_translator(self):
        try:
            self.translator.restart()
            print("HY-MT is back.", flush=True)
        except Exception as exc:
            print(f"HY-MT did not come back ({exc}). Chrome translates from "
                  "now on.", flush=True)
            self.translator = None
        finally:
            self._switching = False

    def _switch_translator(self, model):
        try:
            print(f"[slow] GPU memory in use by all programs: {gpu_memory()}",
                  flush=True)
            if self.translator.switch_model(model):
                print("HY-MT switched to 1.8B.", flush=True)
            else:
                print("[slow] Switching failed, 7B is running again. "
                      "Subtitles will stay late.", flush=True)
        except Exception as exc:
            print(f"[slow] Switching failed and 7B did not come back ({exc}). "
                  "Chrome translates from now on.", flush=True)
            self.translator = None
        finally:
            self._switching = False

    def transcribe_early(self, samples, lang):
        """What Whisper hears in a sentence that is probably over, for
        process(early=...). None when it failed: the sentence is then heard
        as usual, and that also deals with a crashed server."""
        whisper = self.whisper
        if whisper is None:
            return None
        started = time.perf_counter()
        try:
            heard = whisper.transcribe(samples, lang, timeout=EARLY_TIMEOUT_S)
        except Exception:
            drops.note("speculative_error")
            return None
        self._watch_speed(whisper, int((time.perf_counter() - started) * 1000))
        return heard

    def _hear_locked(self, samples, lang, session, late_draft, early=None):
        """Whisper alone, told to hear lang: (text, lang, learn). "" when it
        heard no words. The draft only stands in when Whisper broke down, and
        only in the same language. early: Whisper's answer if it has already
        heard this sentence, in the same language."""
        whisper = self.whisper
        heard = early
        if heard is None:
            started = time.perf_counter()
            try:
                heard = whisper.transcribe(samples, lang)
            except Exception as exc:
                print(f"Correction failed ({type(exc).__name__}: {exc}).",
                      flush=True)
            self._watch_speed(
                whisper, int((time.perf_counter() - started) * 1000))
        if heard is None:
            drops.drop("whisper_error", "using the draft")
            if whisper is self.whisper and has_died(whisper):
                self._whisper_crashed()
            draft = late_draft() if late_draft else ""
            return draft if script_lang(draft, "") == lang else "", lang, False
        text, problem = count_problems(heard, whisper_prompt(lang))
        heard_lang = script_lang(text, lang)
        if heard_lang != lang:
            session.doubt()
        return text, heard_lang, not problem

    def check_language(self, samples, session):
        """Have Whisper detect the language of a sentence that was already
        shown; may change session.locked for the next ones. Costs time, so
        only call it when no sentence is waiting."""
        whisper, before = self.whisper, session.locked
        if whisper is None:
            return
        drops.note("lang_checks")
        try:
            heard = whisper.transcribe(samples[:CHECK_MAX_SAMPLES], "auto",
                                       timeout=CHECK_TIMEOUT_S, retries=False)
        except Exception:
            drops.note("lang_check_error")
            return
        if session.checked(heard_language(heard)):
            print(f"[lang] {before} -> {session.locked}: Whisper heard it in "
                  f"{SWITCH_SENTENCES} long sentences in a row", flush=True)

    def _correct(self, samples, lang, draft, session, spoken_ms=0):
        """WLT_LANG=auto, or no Whisper: hear the sentence again in the
        language of its draft. (text, lang, learn, contradicted). text
        is the draft when no correction was usable; contradicted then says
        that the recognizer did answer, but heard something else. text is
        "" when neither may be shown."""
        corrector = self.whisper or self.qwen
        if corrector is None:
            return draft, lang, False, False
        # A doubtful draft has a doubtful language too: let Whisper detect
        # it, without a prompt. If that is no better, assume the usual
        # language of this broadcast. Hangul nonsense is at least Korean.
        # Japanese is never taken for granted: told to hear it, Whisper
        # writes Korean in katakana.
        doubt = suspect_reason(draft, lang)
        if doubt:
            hints = (["ko", "auto"] if doubt == "salad"
                     else ["auto", session.main()])
        else:
            hints = ["auto" if lang == "ja" else lang]
        korean = lang == "ja" and session.mostly_korean()
        ja_believed = ((spoken_ms or len(samples) / 16) >= JA_MIN_SPEECH_MS
                       or session.japanese_lately())
        chant = None
        contradicted = False
        katakana = False  # Korean spelled out by sound, not to be shown
        for attempt, hint in enumerate(hints):
            if attempt and corrector is not self.whisper:
                break  # just disabled, or Qwen: too slow to ask twice
            started = time.perf_counter()
            problem = "error"
            try:
                heard = (corrector.transcribe(samples, hint, use_prompt=False)
                         if attempt else corrector.transcribe(samples, hint))
                corrected, problem = count_problems(
                    heard, "" if attempt else whisper_prompt(hint))
            except Exception as exc:
                print(f"Correction failed ({type(exc).__name__}: {exc}).",
                      flush=True)
            self._watch_speed(
                corrector, int((time.perf_counter() - started) * 1000))
            if problem == "error":
                drops.drop("whisper_error", "keeping the draft")
                if corrector is self.whisper and has_died(corrector):
                    self._whisper_crashed()
                break  # do not wait for a stuck server twice
            detail = ""
            if corrected:
                heard_lang = script_lang(corrected,
                                         lang if hint == "auto" else hint)
                detail = suspect_reason(corrected, heard_lang)
                if detail == "han" and (
                        hint == "ja" or (lang == "ja" and not doubt)
                        or (doubt == "han" and same_words(draft, corrected))):
                    detail = ""  # Japanese, or both really heard Chinese
                if lang == heard_lang == "ja":
                    if korean and mostly_katakana(corrected):
                        detail = "katakana"
                    elif not detail and hint == "auto" and not ja_believed:
                        detail = "unconfirmed"
                if not detail:
                    if lang == "ja" and heard_lang == "ko":
                        drops.note("ja_to_ko")
                    # The second try is told the usual language, which must
                    # not confirm itself; Japanese takes both recognizers.
                    learn = not attempt and not problem
                    if learn and (heard_lang != "ja" or lang == "ja"):
                        session.add(heard_lang)
                    return corrected, heard_lang, learn, False
                if detail == "chant":  # may be a real cheer: second choice
                    chant = chant or (corrected, heard_lang)
                    continue
            if korean and (detail == "katakana" or mostly_katakana(draft)):
                # Otherwise the katakana would be shown now.
                katakana = True
                if "ko" not in hints:
                    hints.append("ko")  # this loop gets there next
                if not attempt:
                    drops.note("ja_ko_rerun")
            if detail == "unconfirmed":
                # Too short to be sure, but Whisper did not disagree: the
                # draft stays, unless it was doubtful for its own reasons.
                drops.note("ja_unconfirmed")
                if katakana or doubt not in ("", "han"):
                    continue
                break
            contradicted = True
            if detail:
                drops.drop("whisper_suspect", f"{detail}, " + (
                    "trying again" if attempt + 1 < len(hints)
                    else "not used"))
        if katakana:
            drops.note("ja_hidden")
            return "", lang, False, True
        if chant:
            return (*chant, False, False)
        return draft, lang, False, contradicted

    def process(self, samples, lang, draft_text, context=(), session=None,
                spoken_ms=0, late_draft=None, early=None):
        """Returns (text, translated, asr_ms, mt_ms, lang, learn).

        context holds the previous (lang, source, translation) entries.
        session is the SessionLanguages of the connection, updated in here.
        With a locked language Whisper alone decides and lang is what it is
        told to hear; without a session it depends on the draft.
        spoken_ms is how much of samples is speech, 0 if not known.
        late_draft: returns the draft, for a sentence that did not wait for
        it (draft_text is "" then). Only asked when Whisper is no help.
        early: what transcribe_early() heard in this sentence, told the same
        lang. Whisper is then not asked again. Only with a locked language.
        text and translated are both "" when no words were heard.
        translated is "" when there is no usable translation and UNCLEAR
        when the speech itself was not understood. lang is the language of
        the final text. learn is False when the result says nothing new:
        no accepted correction, or a cache hit."""
        started = time.perf_counter()
        session = session or SessionLanguages()
        contradicted = False
        if session.locked and self.whisper is not None:
            text, lang, learn = self._hear_locked(
                samples, lang, session, late_draft or (lambda: draft_text),
                early)
        else:
            if late_draft and not draft_text:  # Whisper was just turned off
                draft_text = late_draft()
                lang = script_lang(draft_text, lang)
            text, lang, learn, contradicted = self._correct(
                samples, lang, draft_text, session, spoken_ms)
        asr_ms = int((time.perf_counter() - started) * 1000)
        if not text:
            # Contradicted: there was a draft, but it must not be shown.
            return ("", UNCLEAR if contradicted else "", asr_ms, 0, lang,
                    False)
        # SenseVoice sometimes labels Korean/Japanese speech as zh;
        # trust the corrected text's script over the draft language.
        lang = script_lang(text, lang)
        cleaned = strip_stray_script(text, lang)
        if cleaned != text:
            drops.note("source_stray_script_removed")
            text = cleaned
            learn = False  # misheard somewhere: no example to learn from
        reason = suspect_reason(text, lang)
        if reason in GARBLED or (reason == "han" and contradicted):
            # Translating this would only produce fluent nonsense. Made-up
            # Chinese is hidden as well: it reads like a translation.
            drops.drop("asr_garbled", reason)
            return ("" if reason in ("cantonese", "han") else text,
                    UNCLEAR, asr_ms, 0, lang, False)
        translated = ""
        mt_ms = 0
        bare = text.strip().rstrip(".。!！?？~ ")
        cached = learning.lookup_phrase(lang, text, self.cache_version)
        if bare in SHORT_PHRASES:
            translated = SHORT_PHRASES[bare]
        elif is_laughter(text):
            translated = "哈哈哈"
            learn = False
        elif cached is not None:
            # Exact repeat with an agreed past translation: instant and
            # consistent, and it skips the HY-MT call entirely.
            translated = cached
            learn = False  # recording a hit would only confirm itself
            print("[learning] phrase cache hit", flush=True)
        elif (not self._switching and self.translator is not None
              and lang not in ("zh", "yue")):
            before = trim_context(context, lang)
            if before:
                drops.note("context_sentences", len(before))
            started = time.perf_counter()
            translated = self._translate(text, lang, before)
            mt_ms = int((time.perf_counter() - started) * 1000)
            self._watch_translator(mt_ms)
            # A doubtful one is shown, but must not get into the cache.
            learn = learn and translated != UNCLEAR and not self._doubtful
        elif lang in ("zh", "yue"):
            # Real Chinese is shown as it is, never translated.
            translated = text = to_traditional(text)
        return text, translated, asr_ms, mt_ms, lang, learn

    def close(self):
        self._closed = True
        if self.translator is not None:
            self.translator.close()
        if self.whisper is not None:
            self.whisper.close()
