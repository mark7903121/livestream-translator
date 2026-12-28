"""Local speech-recognition backend for the Weverse live translator.

Listens on ws://127.0.0.1:8765 (localhost only).
Client sends binary int16 PCM, 16 kHz mono. Server replies with JSON:
  {"type": "transcript", "seq": n, "lang": "ko|ja|en|zh|yue",
   "text": "...", "asr_ms": int, "audio_ms": int}
plus "corrected" results and, with WLT_PARTIAL=on, "partial" drafts (see
handle_client). "translate": false on a draft: show only the source, the
translation comes with the correction. "covers" on a correction: the
sentence before it is part of it. A sentence whose draft looks misheard
only gets a "corrected" message. Whisper gets every sentence right away and
decides alone, so its "corrected" may even arrive before the "transcript"
of SenseVoice. Only with WLT_LANG=auto, or without Whisper, does the draft
come first. An idle Whisper even starts in the pause, before the sentence is
known to be over (WLT_SPECULATIVE=off: never). With speaker labels on, "transcript" and
"corrected" may have a "speaker": A-H, "?" (could not tell) or "+" (several
at once), see speakers.py. The client may report
{"type": "drop", "reason": "ui_..."} for the log.
Audio is processed in memory only; nothing is saved or uploaded.
"""
import argparse
import asyncio
import functools
import json
import os
import re
import socket
import sys
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np

from accurate import SessionLanguages, lang_setting
from glossary import script_lang
from langguard import GARBLED, UNCLEAR, suspect_reason
from textguard import (collapse_repeats, join_fragments, looks_unfinished,
                       to_traditional)
from speakers import MANY, UNSURE, SpeakerTracker, load_embedder
from vad import SHORT_SPEECH_FRAMES, Segmenter
import drops
import learning
import speakers

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "models" / "sense-voice"
LANG_TAGS = ("ko", "ja", "en", "zh", "yue")
TAG_RE = re.compile(r"<\|([^|]+)\|>")
# Only the browser extension may connect; any web page could otherwise
# use the GPU and feed the learning data.
ALLOWED_ORIGINS = [re.compile(r"chrome-extension://[a-p]{32}")]
SUMMARY_SECONDS = 60


def switched_on(name):
    return os.environ.get(name, "").strip().lower() == "on"


def switched_off(name):
    return os.environ.get(name, "").strip().lower() == "off"


# Extras that cost more time than they are worth on most PCs. Off unless the
# variable is "on"; WLT_SPEAKERS is the third one, see main().
PARTIALS = switched_on("WLT_PARTIAL")  # drafts of a sentence still going on
DRAFT_TRANSLATE = switched_on("WLT_DRAFT_TRANSLATE")  # by Chrome, not HY-MT

# On unless the variable is "off": Whisper hears a sentence after 320 ms of
# silence already. If it is over at 660 ms, the answer is there 340 ms sooner.
SPECULATIVE = not switched_off("WLT_SPECULATIVE")
# This many failures in a row turn it off until the next connection.
EARLY_FAILURE_LIMIT = 2

CONTEXT_SENTENCES = 3
CONTEXT_ANYBODY = 2   # the newest ones count whoever said them
CONTEXT_LOOKBACK = 8  # of all speakers, to find older ones of the same one
# The speaker is looked up while the sentence is being recognized. A draft
# waits this much longer for it at most, then goes out without a label.
SPEAKER_WAIT_S = 0.1
# Sentences waiting for their correction. When there are more, the oldest one
# goes: without its correction it has no translation, so keep a few.
CORRECTION_QUEUE = 3
# A correction this long after its draft is dropped, unless its sentence is
# still the newest one. Before that the browser decides, since only it
# knows what is on screen.
CORRECTION_STALE_MS = 6000
# Two sentences close to each other are heard again as one when either is
# short, since a word or two alone is what gets misheard most, or when the
# first clearly goes on ("...했으니까"). The first one is corrected on its own
# right away as well, so merging never makes a subtitle wait.
MERGE_SHORT_MS = 1000       # less speech than this is short
MERGE_GAP_MAX_MS = 1000     # pause between the two; the VAD needs 660 to cut
MERGE_TOTAL_MAX_MS = 12000  # audio of both, a little over the VAD maximum
# How long a sentence Whisper broke down on waits for its draft.
LATE_DRAFT_WAIT_S = 2
# A sentence still being spoken is recognized this often, and sooner again
# when there was nothing to show yet.
PARTIAL_EVERY_S = 1.0
PARTIAL_RETRY_S = 0.5


def explain_rejected_origin(_connection, request):
    """Say in the backend window why a connection is about to get 403.
    The rejection itself is done by websockets (origins=)."""
    origins = request.headers.get_all("Origin")
    if len(origins) != 1 or not ALLOWED_ORIGINS[0].fullmatch(origins[0]):
        print(f"Rejected connection, Origin {', '.join(origins) or 'missing'}: "
              "only the Chrome extension may connect. Local test tools must "
              "send Origin: chrome-extension:// plus 32 letters a-p.",
              flush=True)


def strip_gibberish(text):
    """Remove 25+ letter "words" ASR hallucinates on noise/music, keeping
    the rest of the sentence ("Congratulations" is a real word)."""
    tokens = text.split()
    kept = []
    for token in tokens:
        bare = token.strip(".。!！?？,，~")
        if not (len(bare) >= 25 and bare.isalpha() and bare.isascii()):
            kept.append(token)
    return text if len(kept) == len(tokens) else " ".join(kept)


def has_speech_text(text):
    """False for punctuation-only output SenseVoice emits on silence,
    and for gibberish tokens ASR hallucinates on noise/music."""
    text = strip_gibberish(text)
    if not any(ch.isalnum() for ch in text):
        return False
    for token in text.split():
        bare = token.strip(".。!！?？,，~")
        if any(not run[1].isdigit()  # 100000000 is a number
               for run in re.finditer(r"(.{2,4})\1{3,}", bare)):
            return False
    return True


def clean_draft(lang, text):
    """(text to show, reason it was dropped); exactly one is empty."""
    if not any(ch.isalnum() for ch in text):
        return "", "draft_no_text"
    text = collapse_repeats(text)
    if not text:
        return "", "draft_repeat"
    if not has_speech_text(text):
        return "", "draft_gibberish"
    # SenseVoice writes Chinese in Simplified characters, and the browser
    # shows zh drafts untranslated.
    return (to_traditional(text) if lang in ("zh", "yue") else text), ""


def context_for(history, who, alone=False):
    """(lang, source, translation) of the last sentences: the newest two
    whoever said them, since an answer needs its question, and before that
    one of the same speaker. alone: no speaker labels, or fewer than two
    voices have a name. Then simply the last three."""
    entries = list(history)
    if alone:
        return [entry[2:] for entry in entries[-CONTEXT_SENTENCES:]]
    known = who not in (UNSURE, MANY)
    own = [entry for entry in entries[:-CONTEXT_ANYBODY]
           if known and entry[1] == who]
    return [entry[2:] for entry in own[CONTEXT_ANYBODY - CONTEXT_SENTENCES:]
            + entries[-CONTEXT_ANYBODY:]]


def can_merge(head, lang, span, audio_ms, spoken_ms, who=""):
    """head is the sentence before this one, or None. Two people never end
    up in one sentence. A fragment is often too short to tell whose it is;
    then the pause alone decides, as without speaker labels."""
    if head is None or head["lang"] != lang:
        return False
    if MANY in (head["who"], who) or (
            head["who"] != who and UNSURE not in (head["who"], who)):
        return False
    gap_ms = (span[0] - head["end"]) * 20
    if (gap_ms > MERGE_GAP_MAX_MS
            or head["ms"] + audio_ms > MERGE_TOTAL_MAX_MS):
        return False
    return (min(head["spoken_ms"], spoken_ms) < MERGE_SHORT_MS
            or looks_unfinished(head["text"], lang))


def late_draft(drafts, lang):
    """The draft of a sentence that did not wait for it, "" if there is
    none. Blocks, so only for the correction thread. drafts: a Future for
    each of its parts."""
    text = ""
    for draft in drafts:
        try:
            part = draft.result(LATE_DRAFT_WAIT_S)
        except Exception:
            part = ""
        text = join_fragments(text, part, lang) if text and part \
            else text or part
    return text


def unsure_reason(scores, spoken):
    """Which rule of SpeakerTracker._identify() made a voice UNSURE. scores:
    likeness to every known voice, None without a voiceprint. spoken: frames
    of speech."""
    if scores is None:
        return "too_short"  # under 0.8 s
    best, second = sorted([*scores, -1.0, -1.0], reverse=True)[:2]
    if best >= speakers.MATCH and best - second < speakers.MARGIN:
        return "margin"
    if speakers.NEW <= best < speakers.MATCH:
        return "dead_zone"
    if best < speakers.NEW and spoken < speakers.NEW_FRAMES:
        return "new_voice_short"  # under 1.2 s
    return "other"  # all names are taken


class CountingTracker(SpeakerTracker):
    """Also counts why a voice is UNSURE; decides nothing itself."""

    def _identify(self, vector, spoken):
        who = super()._identify(vector, spoken)
        if who == UNSURE:  # then the known voices are still the same
            scores = None if vector is None else [
                voice.likeness(vector) for voice in self._voices]
            drops.note(f"speaker_unsure_{unsure_reason(scores, spoken)}")
        return who


def parse_sense_voice(text):
    """Split SenseVoice output like '<|ko|><|NEUTRAL|>...' into (lang, text)."""
    lang = "auto"
    for tag in TAG_RE.findall(text):
        if tag in LANG_TAGS:
            lang = tag
            break
    clean = TAG_RE.sub("", text).strip()
    # Segment decoding sometimes spaces out every CJK character
    # ("조 금만 생각 을 ..."). Only collapse when most tokens are single
    # characters, so normal Korean word spacing is preserved.
    tokens = clean.split()
    if len(tokens) >= 5 and sum(len(t) == 1 for t in tokens) / len(tokens) > 0.4:
        clean = re.sub(
            r"(?<=[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7a3])\s+"
            r"(?=[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7a3])",
            "",
            clean,
        )
    return lang, strip_gibberish(clean)


class Recognizer:
    def __init__(self, num_threads=4):
        import sherpa_onnx

        model = MODEL_DIR / "model.int8.onnx"
        tokens = MODEL_DIR / "tokens.txt"
        if not model.exists() or not tokens.exists():
            sys.exit(
                "Model files missing. Run download_model.py first "
                f"(expected in {MODEL_DIR})."
            )
        kwargs = dict(
            model=str(model),
            tokens=str(tokens),
            num_threads=num_threads,
            use_itn=True,
            debug=False,
        )
        try:
            self._rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                language="auto", **kwargs
            )
        except TypeError:
            self._rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(**kwargs)

    def transcribe(self, samples):
        stream = self._rec.create_stream()
        stream.accept_waveform(16000, samples)
        self._rec.decode_stream(stream)
        result = stream.result
        lang, text = parse_sense_voice(result.text)
        # sherpa-onnx exposes the detected language separately, e.g. "<|ko|>".
        raw_lang = getattr(result, "lang", "") or ""
        detected = raw_lang.strip("<|>")
        if detected in LANG_TAGS:
            lang = detected
        # Trust the script over the model label: a Korean segment
        # mislabelled en/ja breaks prompts and translation.
        return script_lang(text, lang), text


async def handle_client(ws, recognizer, executor, debug_text,
                        accurate=None, correction_executor=None, partial_executor=None,
                        embed=None):
    segmenter = Segmenter()
    tracker = CountingTracker(embed) if embed else None
    speaker_executor = ThreadPoolExecutor(max_workers=1) if embed else None
    seq = 0
    loop = asyncio.get_running_loop()
    partial_task = None
    last_partial_at = 0.0
    correction_queue = asyncio.Queue(maxsize=CORRECTION_QUEUE)
    merged_away = set()  # sentences that are part of the one after them
    # (seq, who, lang, source, translation) of the last sentences, those of
    # one speaker always in one language. who is "" without speaker labels.
    # Local to the connection, so a reconnect starts empty.
    history = deque(maxlen=CONTEXT_LOOKBACK)
    languages = SessionLanguages(lang_setting())  # updated by accurate
    head = None  # job of the last sentence, if the next may be merged with it
    latest_seq = [0]  # newest sentence shown as a draft or sent to Whisper
    drafted_seq = [0]  # newest one with a draft, partial drafts included
    lengths = []  # audio of every segment in ms
    summarized = [0]  # how many of them the last summary had
    correcting = False  # the correction worker is busy, so is the GPU
    # {"span", "lang", "heard": task} of the pause Whisper was sent early
    early = None
    early_failures = 0  # in a row
    postponed = None  # span of the last pause that found the GPU busy

    async def run_early(audio, lang):
        """What Whisper heard, None if it failed. Never raises."""
        nonlocal early_failures
        try:
            heard = await loop.run_in_executor(
                correction_executor, accurate.transcribe_early, audio, lang)
        except Exception:
            heard = None
        early_failures = 0 if heard is not None else early_failures + 1
        if early_failures == EARLY_FAILURE_LIMIT:
            print("[speculative] Whisper failed or was too slow "
                  f"{EARLY_FAILURE_LIMIT} times in a row: no more early "
                  "starts until the next connection. Subtitles go on as "
                  "usual.", flush=True)
        return heard

    def drop_early():
        """Forget the early answer: the sentence went on, or it became part
        of something else. It is then heard as usual."""
        nonlocal early
        if early:
            drops.note("speculative_discarded")
            early = None

    def start_early(span, audio):
        """Send a sentence to Whisper in the pause that probably ends it. Only
        when nothing else needs the GPU. Corrections use the same single
        thread, so at worst one waits until this attempt is over. False when
        it was not sent: ask again as long as the pause lasts."""
        nonlocal early, postponed
        if not (SPECULATIVE and worker_task and languages.locked
                and accurate.whisper) or early_failures >= EARLY_FAILURE_LIMIT:
            return False
        if correcting or not correction_queue.empty() or (
                early and not early["heard"].done()):
            postponed = span
            return False
        lang = languages.locked
        if postponed == span:
            # A merged sentence cannot use the answer. Started this late, the
            # attempt would still be running and only hold it up. Who speaks
            # is not known yet.
            audio_ms = int(len(audio) / 16)
            if can_merge(head, lang, span, audio_ms,
                         min(span[2] * 20, audio_ms), UNSURE):
                return False
            drops.note("speculative_postponed")
        drop_early()  # from an earlier pause in this sentence
        early = {"span": span, "lang": lang,
                 "heard": asyncio.create_task(run_early(audio, lang))}
        drops.note("speculative_started")
        return True

    def take_early(span):
        """The task with the early answer for this finished sentence, None if
        there is none or if anything was said after it was sent."""
        nonlocal early
        if (early and early["span"] == span == segmenter.unchanged
                and early["lang"] == languages.locked):
            task, early = early["heard"], None
            return task
        drop_early()
        return None

    def first_draft(seq_no, seg, asr_ms):
        if seq_no > drafted_seq[0]:
            drafted_seq[0] = seq_no
            drops.draft_latency(int(len(seg) / 16) + asr_ms)

    def too_late(seq_no, queued_at, held):
        late_ms = int((time.perf_counter() - queued_at) * 1000)
        if seq_no >= latest_seq[0] or late_ms <= CORRECTION_STALE_MS:
            return False
        drops.drop("suspect_lost" if held else "correction_stale",
                   f"seq {seq_no}, {late_ms} ms late and a newer "
                   "sentence is out")
        return True

    def enqueue(seq_no, seg, lang, draft, held, span, spoken_ms, who, label,
                late=None, heard=None):
        """Queue a sentence for its correction, together with the one before
        it if they belong together. late: Future of a draft nobody waits
        for; draft is "" then. heard: task from take_early()."""
        nonlocal head
        audio_ms = int(len(seg) / 16)
        job = {
            "seq": seq_no, "seg": seg, "lang": lang, "draft": draft,
            "drafts": [late] if late else [], "held": held, "covers": 0,
            "spoken_ms": spoken_ms, "who": who, "label": label,
            "queued_at": time.perf_counter(), "heard": heard,
            "alone": (seg, spoken_ms),  # without the sentence before it
            # For can_merge(). text becomes what Whisper heard.
            "text": draft, "ms": audio_ms, "end": span[1],
        }
        if can_merge(head, lang, span, audio_ms, spoken_ms, who):
            merged_away.add(head["seq"])  # skipped if still waiting
            job.update(
                covers=head["seq"],
                seg=np.concatenate([head["seg"], seg]),
                draft=(join_fragments(head["draft"], draft, lang)
                       if head["draft"] else draft),
                drafts=head["drafts"] + job["drafts"],
                spoken_ms=head["spoken_ms"] + spoken_ms,
                heard=None)  # that was only the second half
            if heard:
                drops.note("speculative_discarded")
            drops.note("merged")
            print(f"[merge] seq {head['seq']}+{seq_no}", flush=True)
        # At most two parts: a merged sentence is never a head.
        head = job if not job["covers"] and held in ("", "short") else None
        if correction_queue.full():
            if held == "short" and not job["covers"]:
                # Not worth pushing out a whole sentence. As a head it still
                # gets its chance with the next one.
                drops.drop("suspect_lost", f"seq {seq_no}, short and the "
                           "correction is busy")
                return
            # Live: the newest sentence matters most. The oldest one keeps
            # its draft subtitle.
            old = correction_queue.get_nowait()
            correction_queue.task_done()
            if old["seq"] not in merged_away:
                drops.drop(
                    "suspect_lost" if old["held"] else "correction_queue_full",
                    f"seq {old['seq']} " + (
                        "pushed out before it was heard again"
                        if old["held"] else "keeps its draft"))
        correction_queue.put_nowait(job)

    async def correct(job):
        seq_no, held, who = job["seq"], job["held"], job["who"]
        heard = None
        if job["heard"]:
            heard = await job["heard"]
            if not heard or not any(ch.isalnum() for ch in heard):
                heard = None  # failed or no words: ask again, lose nothing
            drops.note("speculative_discarded" if heard is None
                       else "speculative_adopted")
        # Do not spend GPU time on what nobody will see.
        if seq_no in merged_away:
            drops.note("merged_skipped")
            return
        if too_late(seq_no, job["queued_at"], held):
            return
        if job["covers"] and history and history[-1][0] == job["covers"]:
            history.pop()  # now part of this sentence
        wait_ms = int((time.perf_counter() - job["queued_at"]) * 1000)
        # Labels only start with the second named voice. Asked now, not when
        # queued: that voice may just have got its name.
        alone = tracker is None or not tracker.label(UNSURE)
        drafts = job["drafts"]
        # lang is the language of the corrected text from here on.
        (text, translated, asr_ms, mt_ms, lang,
         learn) = await loop.run_in_executor(
            correction_executor,
            functools.partial(
                accurate.process, session=languages,
                spoken_ms=job["spoken_ms"], early=heard,
                late_draft=(functools.partial(late_draft, drafts, job["lang"])
                            if drafts else None)),
            job["seg"], job["lang"], job["draft"],
            context_for(history, who, alone),
        )
        job["text"] = text
        print(f"[corrected {lang}] asr {asr_ms} ms, "
              f"hy-mt {mt_ms} ms, queue {wait_ms} ms"
              + (" (speculative)" if heard is not None else ""), flush=True)
        drops.latency(wait_ms + asr_ms + mt_ms)
        if debug_text:
            print(f"  {text} -> {translated}", flush=True)
        if not text and not translated:
            drops.drop("suspect_lost", f"seq {seq_no}, no words heard")
            return
        newly = []
        if learn and who != MANY:
            # Only drafts that are there already: nothing waits for them.
            draft = job["draft"] or late_draft(
                [part for part in drafts if part.done()], job["lang"])
            newly = learning.record(lang, draft, text, translated,
                                    accurate.cache_version)
        if newly and learning.TERMS_IN_PROMPT:
            print(f"[learning] {len(newly)} new ASR terms learned"
                  + (f": {', '.join(newly)}" if debug_text else ""),
                  flush=True)
        if translated != UNCLEAR:  # says nothing about what follows
            if history and history[-1][1] == who and history[-1][2] != lang:
                history.clear()
            if translated:
                history.append((seq_no, who, lang, text, translated))
        if held == "short" and translated == UNCLEAR and (
                not text or suspect_reason(text, lang) in GARBLED):
            # Most likely no speech at all: no subtitle for it.
            drops.drop("short_unclear", f"seq {seq_no}")
            return
        if held == "ja" and translated == UNCLEAR:
            # Nobody has seen the draft, so there is nothing to replace:
            # Korean spelled out in katakana stays hidden.
            drops.drop("suspect_lost", f"seq {seq_no}, no usable text "
                       "for a Japanese draft")
            return
        if too_late(seq_no, job["queued_at"], held):
            return
        await ws.send(json.dumps({
            "type": "corrected",
            "seq": seq_no,
            "lang": lang,
            "text": text,
            "translated": translated,
            # The browser then translates text itself.
            "translation_failed": not translated,
            "asr_ms": asr_ms,
            "mt_ms": mt_ms,
            **({"covers": job["covers"]} if job["covers"] else {}),
            **({"speaker": job["label"]} if job["label"] else {}),
        }, ensure_ascii=False))
        drops.note("corrected_sent")

    async def correction_worker():
        nonlocal correcting
        while True:
            job = await correction_queue.get()
            correcting = True
            try:
                await correct(job)
                # The subtitle is out. Checking the language may change it
                # for the next sentences, but must not make them wait.
                seg, spoken_ms = job["alone"]
                if languages.wants_check(spoken_ms) \
                        and correction_queue.empty():
                    await loop.run_in_executor(
                        correction_executor, accurate.check_language, seg,
                        languages)
            except Exception as exc:
                drops.drop("correction_error", type(exc).__name__)
                if job["held"]:
                    drops.drop("suspect_lost", f"seq {job['seq']}")
                print(f"Correction failed ({type(exc).__name__}: {exc})",
                      flush=True)
            finally:
                correcting = False
                correction_queue.task_done()

    worker_task = None
    if accurate is not None and accurate.enabled:
        worker_task = asyncio.create_task(correction_worker())
    # Without a correction stage the draft is all there is: translate it.
    source_only = worker_task is not None and not DRAFT_TRANSLATE
    draft_extra = {"translate": False} if source_only else {}
    print("Extension connected.", flush=True)
    print("[config] " + ", ".join(
        f"{name} {'on' if on else 'off'}" for name, on in (
            ("speaker labels", tracker), ("draft translation", not source_only),
            ("partial drafts", PARTIALS),
            ("speculative Whisper",
             SPECULATIVE and worker_task and languages.locked)))
        + f", language {languages.locked or 'auto'} (WLT_LANG)", flush=True)

    def why_held(text, lang):
        """Why a draft must not be shown, "" when it may. Without a
        correction to wait for, only hopeless drafts are kept back. "ja":
        Japanese in a Korean broadcast, probably misheard."""
        if worker_task and lang == "ja" and (
                languages.locked == "ko" or languages.mostly_korean()):
            return "ja"
        reason = suspect_reason(text, lang)
        return reason if worker_task or reason in GARBLED else ""

    def print_summary(label, total=False):
        if segmenter.quiet_frames >= 50:
            drops.note("vad_too_quiet_seconds", segmenter.quiet_frames // 50)
            segmenter.quiet_frames %= 50
        line = drops.summary(label, total)
        heard = lengths if total else lengths[summarized[0]:]
        summarized[0] = len(lengths)
        if line and heard:
            line += (f" | segments average {sum(heard) / len(heard) / 1000:.1f}"
                     f" s{' (whole session)' if total else ''}")
        if line:
            print(f"{line} | lang_locked {languages.locked or 'auto'}, "
                  f"lang_switches {languages.switches}", flush=True)

    async def summary_loop():
        while True:
            await asyncio.sleep(SUMMARY_SECONDS)
            print_summary(f"{SUMMARY_SECONDS} s")

    summary_task = asyncio.create_task(summary_loop())

    async def send_partial(seg, seg_seq):
        nonlocal last_partial_at
        started = time.perf_counter()
        try:
            lang, text = await loop.run_in_executor(
                partial_executor or executor, recognizer.transcribe, seg
            )
            text, reason = clean_draft(lang, text)
            if not reason and why_held(text, lang):
                reason = "draft_suspect"
            if reason:
                # Not lost, and nothing for Whisper: the sentence is still
                # growing and its final version goes there anyway.
                drops.note(f"partial_{reason}")
                last_partial_at -= PARTIAL_EVERY_S - PARTIAL_RETRY_S
                return
            asr_ms = int((time.perf_counter() - started) * 1000)
            await ws.send(json.dumps({
                "type": "partial",
                "seq": seg_seq,
                "lang": lang,
                "text": text,
                "asr_ms": asr_ms,
                "audio_ms": int(len(seg) / 16),
                **draft_extra,
            }, ensure_ascii=False))
            drops.note("partials_sent")
            first_draft(seg_seq, seg, asr_ms)
        except Exception:
            drops.note("partial_error")

    async def hear(seg):
        """(lang, text), or the exception: one bad segment does not end
        the session."""
        try:
            return await loop.run_in_executor(
                executor, recognizer.transcribe, seg)
        except Exception as exc:
            return exc

    async def sentences(segments):
        """(audio, span, who, label, task with the draft, start time, second
        half of a segment) of every sentence. Normally a segment is one
        sentence and comes at once, its draft still being made. With speaker
        labels it first has to be known who it is: when the speaker changes
        in the middle, the halves are recognized again, each on its own."""
        for seg in segments:
            span = segmenter.spans.popleft()
            started = time.perf_counter()
            voices = None
            if tracker and tracker.on:
                voices = loop.run_in_executor(
                    speaker_executor, tracker.analyze, seg)
            draft = asyncio.ensure_future(hear(seg))
            parts = [(seg, "", "")]
            if voices is not None:
                await draft
                done, _ = await asyncio.wait([voices], timeout=SPEAKER_WAIT_S)
                if done:
                    parts = voices.result()
                else:
                    drops.note("speaker_late")
                    parts = [(seg, UNSURE, tracker.label(UNSURE))]
            if len(parts) > 1:
                drop_early()  # Whisper heard both of them as one
            for i, (part, who, label) in enumerate(parts):
                if len(parts) > 1:
                    draft = asyncio.ensure_future(hear(part))
                yield part, span, who, label, draft, started, i > 0

    try:
        async for message in ws:
            segments = []
            if isinstance(message, (bytes, bytearray)):
                pcm = np.frombuffer(bytes(message), dtype=np.int16)
                segments = segmenter.feed(pcm.astype(np.float32) / 32768.0)
            else:
                try:
                    cmd = json.loads(message)
                except (ValueError, TypeError):
                    continue
                if cmd.get("type") == "ping":
                    await ws.send(json.dumps({"type": "pong", "ready": True}))
                    continue
                if cmd.get("type") == "drop":
                    drops.from_extension(cmd.get("reason"))
                    continue
                if cmd.get("type") == "flush":
                    segments = segmenter.flush()
            for _ in range(segmenter.dropped_short):
                drops.drop("vad_too_short", "under 0.16 s of speech")
            segmenter.dropped_short = 0
            async for (seg, span, who, label, draft, started,
                       second_half) in sentences(segments):
                audio_ms = int(len(seg) / 16)
                # Half a segment has no count of its own, only a length.
                spoken_ms = min(span[2] * 20, audio_ms)
                short = span[2] < SHORT_SPEECH_FRAMES
                drops.note("segments")
                lengths.append(audio_ms)
                if second_half:
                    head = None  # that was somebody else
                # Whisper knows the language and does not need the draft,
                # which then is only the gray line until the subtitle comes.
                late = None
                if worker_task and languages.locked and accurate.whisper:
                    seq += 1
                    latest_seq[0] = seq
                    late = Future()
                    enqueue(seq, seg, languages.locked, "",
                            "short" if short else "", span, spoken_ms, who,
                            label, late, take_early(span))
                draft = await draft
                asr_ms = int((time.perf_counter() - started) * 1000)
                if isinstance(draft, Exception):
                    if late:
                        late.set_result("")
                        drops.note("gray_draft_error")
                    else:
                        drops.drop("draft_error", type(draft).__name__)
                    continue
                lang, text = draft
                if debug_text:
                    print(f"[{lang}] {text}  (asr {asr_ms} ms)", flush=True)
                else:
                    print(f"[{lang}] audio {audio_ms} ms, asr {asr_ms} ms",
                          flush=True)
                text, reason = clean_draft(lang, text)
                if late:
                    late.set_result(text)
                if reason:
                    if late:  # nothing is lost, Whisper has the sentence
                        drops.note(f"gray_{reason}")
                    else:
                        drops.drop(reason, f"audio {audio_ms} ms")
                    continue
                if lang == "ja":
                    drops.note("ja_drafts")
                held = why_held(text, lang)
                if worker_task and short:
                    # "네", or a knock on the table: Whisper decides.
                    held = "short"
                    drops.note("short_held")
                elif held == "ja":
                    drops.note("ja_held")
                elif held and late:
                    drops.note("gray_draft_suspect")
                elif held:
                    drops.drop("draft_suspect", f"{held}, " + (
                        "waiting for the correction" if worker_task
                        else "no correction stage to ask"))
                    if worker_task is None:
                        continue
                if not late:
                    seq += 1
                # The draft goes out first, unless it is held back above or
                # Whisper was faster; whatever happens to the correction,
                # the sentence has been on its way.
                if not held:
                    latest_seq[0] = seq
                    await ws.send(json.dumps({
                        "type": "transcript",
                        "seq": seq,
                        "lang": lang,
                        "text": text,
                        "asr_ms": asr_ms,
                        "audio_ms": audio_ms,
                        **draft_extra,
                        **({"speaker": label} if label else {}),
                    }, ensure_ascii=False))
                    drops.note("drafts_sent")
                    if source_only:
                        drops.note("drafts_source_only")
                    first_draft(seq, seg, asr_ms)
                if worker_task and not late:
                    enqueue(seq, seg, lang, text, held, span, spoken_ms, who,
                            label)
            # After the finished sentences above, which go first. With the
            # GPU busy the offer stays, and the next 40 ms of audio ask again.
            if segmenter.paused and start_early(*segmenter.paused):
                segmenter.paused = None
            # With WLT_PARTIAL=on: while a sentence is still being spoken,
            # recognize the growing segment about once a second so a draft
            # subtitle appears early instead of one sentence behind. The
            # first time is after 0.6 s of speech, see current_segment().
            if PARTIALS and not segments:
                now = time.monotonic()
                if (
                    (partial_task is None or partial_task.done())
                    and now - last_partial_at >= PARTIAL_EVERY_S
                ):
                    current = segmenter.current_segment()
                    if current is not None:
                        last_partial_at = now
                        partial_task = asyncio.create_task(
                            send_partial(current, seq + 1)
                        )
    except Exception as exc:  # connection closed etc.
        print(f"Client disconnected ({type(exc).__name__}).", flush=True)
    finally:
        if worker_task is not None:
            worker_task.cancel()
        summary_task.cancel()
        if speaker_executor is not None:
            speaker_executor.shutdown(wait=False)
        drop_early()
        print_summary("end of session", total=True)


def lower_priority():
    """Keep the PC responsive: run below normal priority on Windows."""
    try:
        if sys.platform.startswith("win"):
            import ctypes
            BELOW_NORMAL = 0x00004000
            ctypes.windll.kernel32.SetPriorityClass(
                ctypes.windll.kernel32.GetCurrentProcess(), BELOW_NORMAL)
    except Exception:
        pass


def reserve_port(port):
    """Take the port before the models are loaded, so that a second backend
    stops right away. Not listening yet: until "Ready" the extension gets
    its "backend not started" message instead of waiting."""
    sock = socket.socket()
    if os.name == "posix":  # as asyncio does; on Windows it means sharing
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("127.0.0.1", port))
    except OSError as exc:
        sock.close()
        sys.exit(f"ERROR: port {port} is already in use ({exc}). The backend "
                 "is probably running in another window: use that one, or "
                 "close it and start again.")
    return sock


async def main():
    lower_priority()
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--debug-text", action="store_true",
                        help="also print transcripts (off by default)")
    parser.add_argument("--no-accurate", action="store_true",
                        help="disable Qwen correction + HY-MT translation")
    parser.add_argument("--qwen", action="store_true",
                        help="enable Qwen CPU correction (slow; off by "
                             "default since it auto-disables on most PCs)")
    args = parser.parse_args()

    import websockets

    sock = reserve_port(args.port)
    print("Loading SenseVoice model...", flush=True)
    recognizer = Recognizer(num_threads=args.threads)
    executor = ThreadPoolExecutor(max_workers=1)
    partial_executor = ThreadPoolExecutor(max_workers=1)
    accurate = None
    correction_executor = None
    if not args.no_accurate:
        try:
            from accurate import AccurateStage
            accurate = AccurateStage(use_qwen=args.qwen)
            if accurate.enabled:
                correction_executor = ThreadPoolExecutor(max_workers=1)
            else:
                accurate = None
        except Exception as exc:
            print(f"Accuracy stage off ({exc}).", flush=True)
            accurate = None
    embed = None
    if switched_on("WLT_SPEAKERS"):
        embed = load_embedder()
    else:
        print("Speaker labels off (WLT_SPEAKERS=on turns them on).", flush=True)
    print(f"Ready. Listening on ws://127.0.0.1:{args.port}", flush=True)
    print("Keep this window open while watching. Ctrl+C to stop.", flush=True)
    try:
        async with websockets.serve(
            lambda ws: handle_client(ws, recognizer, executor, args.debug_text,
                                     accurate, correction_executor,
                                     partial_executor, embed),
            sock=sock,
            max_size=2 ** 22,
            origins=ALLOWED_ORIGINS,
            process_request=explain_rejected_origin,
        ):
            await asyncio.Future()
    finally:  # also when the server could not start
        if accurate is not None:
            accurate.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Stopped.")
