"""Local self-improvement that is applied automatically, not just logged.

Every corrected sentence is appended to learning.jsonl next to the
backend (rotated at 5 MB, text only, no audio). The same data is mined
in-process and fed back into the pipeline on the very next sentence:

- Phrase cache: a source sentence seen at least twice with the same
  translation is served from cache afterwards (instant, consistent).
  If the same source ever got a different translation it is treated as
  context-dependent and never cached. A sighting counts only half when
  the draft heard something else (see agreement()): the source sentence
  itself may then be misheard. Entries belong to one version
  (translation model + glossary hash), so changing either one retires
  every old entry.
- Learned ASR terms: words that keep appearing in the corrected text
  (especially when the SenseVoice draft heard them too, i.e. two
  recognizers agree). They are counted but NOT put in the Whisper
  prompt by default: words both recognizers already hear need no help,
  and words both mishear are never learned. WLT_LEARN_TERMS=on puts
  them back in the prompt.

Everything stays on this machine. Delete learning.jsonl (and .1) to
reset what was learned; set WLT_LEARNING=off to disable learning and
its use entirely. Pseudo-labels can be wrong, so thresholds are
conservative: nothing is applied from a single occurrence.
"""
import json
import os
import re
import threading
import time
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

LOG = Path(os.environ.get(
    "WLT_LEARNING_LOG", Path(__file__).parent / "learning.jsonl"))
MAX_BYTES = 5_000_000
ENABLED = os.environ.get("WLT_LEARNING", "").lower() not in ("off", "0", "no")
TERMS_IN_PROMPT = ENABLED and os.environ.get(
    "WLT_LEARN_TERMS", "").lower() in ("on", "1", "yes")

PHRASE_MIN_COUNT = 2       # agreeing occurrences before caching
AGREE_MIN = 0.8            # draft this similar to the correction: same words
DISAGREE_WEIGHT = 0.5      # what an occurrence counts when it is not
TERM_MIN_OCCURRENCES = 3   # distinct sentences before a term is learned
TERM_MIN_AGREED = 1        # ... with at least one draft/corrected agreement
TERM_STRONG_OCCURRENCES = 5  # or this many corrected-only occurrences
MAX_LEARNED_TERMS = 20     # per language, prepended to the Whisper prompt
MAX_LEARNED_CHARS = 160    # hard cap on the learned prompt text

_TOKEN_RE = re.compile(
    r"[\uac00-\ud7a3]{2,10}|[\u30a1-\u30f6\u30fc]{2,10}|[A-Za-z]{3,24}")
_PUNCT_RE = re.compile(r"[\s\.\u3002!！\?？,，、~…·:：;；\"'“”‘’()（）]+")

# Function words / fillers that are frequent but useless as prompt bias.
_STOPWORDS = {
    "그리고", "그래서", "그런데", "하지만", "그러면", "그러니까", "저는", "제가",
    "우리는", "우리가", "여러분", "진짜", "정말", "너무", "그냥", "약간", "조금",
    "지금", "오늘", "내일", "어제", "여기", "저기", "거기", "이거", "그거", "저거",
    "이렇게", "그렇게", "어떻게", "무슨", "뭐가", "뭐를", "아니", "맞아", "그래",
    "네네", "응응", "음음", "아아", "오오", "와아", "the", "and", "you", "that",
    "this", "with", "have", "what", "just", "like", "really", "very", "yeah",
    "근데", "이제", "같아요", "같아", "같은", "같이", "그럼", "이런", "그런", "저런",
    "이게", "그게", "저게", "뭔가", "우리", "저희", "저도", "나도", "나는", "내가",
    "있는", "있어", "있어요", "없어요", "했어요", "하고", "해서", "하는", "되게",
    "많이", "다시", "계속", "사실", "일단", "아니요", "아니에요", "맞아요", "때문에",
    "for", "are", "but", "not", "was", "can", "know", "think", "okay",
}

_lock = threading.Lock()
_loaded = False
_entries = 0
# (version, lang, source key) -> [translation, weighted count, conflicted]
_phrases = {}
# lang -> token -> [occurrences, agreed occurrences]
_terms = defaultdict(lambda: defaultdict(lambda: [0, 0]))
_terms_version = 0
_terms_cache = {}


def _normalize(text):
    return _PUNCT_RE.sub("", (text or "").strip().lower())


def _source_key(text):
    """Normalized source; a question stays apart from the statement."""
    key = _normalize(text)
    return key + "?" if key and re.search(r"[?？]", text) else key


def agreement(draft, corrected):
    """0-1: how much of the sentence both recognizers heard the same way."""
    draft, corrected = _normalize(draft), _normalize(corrected)
    if draft == corrected:
        return 1.0
    return SequenceMatcher(None, draft, corrected).ratio()


def _tokens(text):
    out = set()
    for tok in _TOKEN_RE.findall(text or ""):
        tok = tok.lower() if tok.isascii() else tok
        if tok not in _STOPWORDS:
            out.add(tok)
    return out


def _is_learned(occurrences, agreed):
    return (occurrences >= TERM_MIN_OCCURRENCES and agreed >= TERM_MIN_AGREED) \
        or occurrences >= TERM_STRONG_OCCURRENCES


def _apply(lang, draft, corrected, translated, version):
    """Fold one record into the in-memory state.

    Returns the list of terms that crossed the learning threshold with
    this record (so the caller can log the moment learning kicks in).
    Caller must hold _lock.
    """
    global _entries, _terms_version
    _entries += 1
    newly = []
    if not corrected or "www." in corrected or "http" in corrected:
        return newly

    if translated and _normalize(translated) != _normalize(corrected) \
            and lang not in ("zh", "yue"):
        key = (version, lang, _source_key(corrected))
        if key[2]:
            weight = (1 if agreement(draft, corrected) >= AGREE_MIN
                      else DISAGREE_WEIGHT)
            slot = _phrases.get(key)
            if slot is None:
                _phrases[key] = [translated.strip(), weight, False]
            elif slot[2]:
                pass  # already known context-dependent
            elif _normalize(slot[0]) == _normalize(translated):
                slot[1] += weight
            else:
                slot[2] = True

    corrected_tokens = _tokens(corrected)
    agreed_tokens = corrected_tokens & _tokens(draft)
    for tok in corrected_tokens:
        stats = _terms[lang][tok]
        was = _is_learned(stats[0], stats[1])
        stats[0] += 1
        if tok in agreed_tokens:
            stats[1] += 1
        if not was and _is_learned(stats[0], stats[1]):
            newly.append(tok)
            _terms_version += 1
    return newly


def _ensure_loaded():
    """Load learning.jsonl.1 then learning.jsonl once. Caller holds _lock."""
    global _loaded
    if _loaded:
        return
    _loaded = True
    if not ENABLED:
        return
    for path in (LOG.with_suffix(".jsonl.1"), LOG):
        try:
            lines = path.read_text(encoding="utf-8",
                                   errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:  # one may be damaged, e.g. by a power cut
            try:
                rec = json.loads(line)
                _apply(rec.get("lang", ""), rec.get("draft", ""),
                       rec.get("corrected", ""), rec.get("translated", ""),
                       rec.get("v", ""))
            except (ValueError, TypeError, AttributeError):
                continue


def record(lang, draft, corrected, translated, version=""):
    """Append one corrected sentence and learn from it immediately.

    version names the translation model + glossary that produced it.
    Returns newly learned ASR terms (usually empty)."""
    if not ENABLED:
        return []
    with _lock:
        _ensure_loaded()
        newly = _apply(lang, draft, corrected, translated, version)
    try:
        if LOG.exists() and LOG.stat().st_size > MAX_BYTES:
            LOG.replace(LOG.with_suffix(".jsonl.1"))
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "t": int(time.time()), "lang": lang,
                "draft": draft, "corrected": corrected,
                "translated": translated, "v": version,
            }, ensure_ascii=False) + "\n")
    except OSError:
        pass
    return newly


def lookup_phrase(lang, text, version=""):
    """Cached translation for an exact repeat, or None."""
    if not ENABLED or lang in ("zh", "yue"):
        return None
    with _lock:
        _ensure_loaded()
        slot = _phrases.get((version, lang, _source_key(text)))
        if slot and not slot[2] and slot[1] >= PHRASE_MIN_COUNT:
            return slot[0]
    return None


def learned_terms(lang, exclude_text=""):
    """Top learned terms for the Whisper prompt, excluding ones the
    built-in prompt already contains. Capped in count and length."""
    if not ENABLED:
        return []
    with _lock:
        _ensure_loaded()
        cache_key = (lang, exclude_text, _terms_version)
        cached = _terms_cache.get(cache_key)
        if cached is not None:
            return list(cached)
        exclude = (exclude_text or "").lower()
        ranked = sorted(
            ((tok, occ, agreed)
             for tok, (occ, agreed) in _terms.get(lang, {}).items()
             if _is_learned(occ, agreed) and tok.lower() not in exclude),
            key=lambda item: (item[2], item[1]),
            reverse=True,
        )
        terms, total = [], 0
        for tok, _occ, _agreed in ranked:
            if len(terms) >= MAX_LEARNED_TERMS:
                break
            if total + len(tok) + 2 > MAX_LEARNED_CHARS:
                continue
            terms.append(tok)
            total += len(tok) + 2
        _terms_cache.clear()
        _terms_cache[cache_key] = terms
        return list(terms)


def stats(version=""):
    """(entries seen, cache-ready phrases of this version, learned terms)
    for startup log."""
    if not ENABLED:
        return (0, 0, 0)
    with _lock:
        _ensure_loaded()
        cache_ready = sum(
            1 for key, (_t, count, conflict) in _phrases.items()
            if key[0] == version and count >= PHRASE_MIN_COUNT
            and not conflict)
        learned = sum(
            1 for per_lang in _terms.values()
            for occ, agreed in per_lang.values() if _is_learned(occ, agreed))
        return (_entries, cache_ready, learned)
