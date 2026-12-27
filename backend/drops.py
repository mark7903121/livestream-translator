"""Counts every place in the pipeline where speech can get lost, so one
screenshot of the backend window shows why a sentence had no translation.
Reasons and numbers only, never transcript text."""
import re
import threading
from collections import Counter

_lock = threading.Lock()
_drops = Counter()
_notes = Counter()
_latencies = []
_draft_latencies = []
_session = Counter()  # everything since the last summary(total=True)

# Losses the browser has not reported yet, from the last summary. Its report
# only comes with the next subtitle, so maybe after that summary.
_unreported = 0

# Segments that ended without any subtitle. Not vad_too_short: less than
# 0.16 s of speech is mostly noise, so the summary lists it on its own.
_MISSED = ("draft_no_text", "draft_repeat", "draft_gibberish", "draft_error")
# These had a number already, so the browser reports them as never shown, too.
_NUMBERED = ("suspect_lost", "short_unclear")

_UI_REASON_RE = re.compile(r"ui_[a-z_]{1,30}")
MAX_LINES = 5  # per reason between two summaries; all of them are counted


def drop(reason, detail=""):
    """Something was lost or replaced by a fallback: log it and count it."""
    with _lock:
        _drops[reason] += 1
        count = _drops[reason]
    if count > MAX_LINES:
        return
    print(f"[drop] reason={reason}" + (f" ({detail})" if detail else "")
          + (" [more: see summary]" if count == MAX_LINES else ""),
          flush=True)


def note(reason, count=1):
    """Only worth a number in the summary."""
    with _lock:
        _notes[reason] += count


def from_extension(reason):
    """Drops the browser side reports. Replaced drafts are routine."""
    if not isinstance(reason, str) or not _UI_REASON_RE.fullmatch(reason):
        return
    if reason.endswith("_draft"):
        note(reason)
    else:
        drop(reason)


def latency(ms):
    """Correction latency (queue + ASR + translation) of one sentence."""
    with _lock:
        _latencies.append(ms)


def draft_latency(ms):
    """Start of speech until the first draft of one sentence went out."""
    with _lock:
        _draft_latencies.append(ms)


def _numbered(counts):
    return sum(counts[reason] for reason in _NUMBERED)


def _estimate(counts):
    """How much of what was heard got through. An upper limit for the
    misses: noises that were rightly ignored count as well. ui_never_shown
    must be without the sentences in _NUMBERED here."""
    heard = counts["segments"]
    missed = min(heard, sum(counts[reason] for reason in _MISSED)
                 + _numbered(counts) + counts["ui_never_shown"])
    return (f"corrected {counts['corrected_sent']}/{counts['segments']} "
            f"segments, missed at most {missed}/{heard} "
            f"({100 * missed // max(heard, 1)}%)")


def _early_share(counts):
    """How often Whisper's early answer could be used, "" if never tried.
    Not a share of speculative_started: one may still be running."""
    used = counts["speculative_adopted"]
    settled = used + counts["speculative_discarded"]
    return (f"speculative adopted {used}/{settled} "
            f"({100 * used // settled}%)") if settled else ""


def summary(label, total=False):
    """One line with everything since the last call; "" if nothing.
    total: also the estimate for the whole session, which ends here."""
    global _unreported
    with _lock:
        lost, seen = dict(_drops), dict(_notes)
        times = sorted(_latencies)
        drafts = sorted(_draft_latencies)
        counts = _drops + _notes
        _session.update(counts)
        session = Counter(_session) if total else Counter()
        # The reports carry no sentence number, so they are matched by
        # count: with the losses of the last summary first, then with these.
        reported = counts["ui_never_shown"]
        earlier = min(reported, _unreported)
        now = min(reported - earlier, _numbered(counts))
        _unreported = 0 if total else _numbered(counts) - now
        if total:
            _session.clear()
        _drops.clear()
        _notes.clear()
        _latencies.clear()
        _draft_latencies.clear()
    if not (lost or seen or times or session):
        return ""
    short = lost.pop("vad_too_short", 0)
    if earlier + now:
        seen["ui_never_shown_known"] = earlier + now
        counts["ui_never_shown"] = reported - earlier - now
        lost["ui_never_shown"] = counts["ui_never_shown"]
        if not lost["ui_never_shown"]:
            del lost["ui_never_shown"]
    session["ui_never_shown"] = max(
        0, session["ui_never_shown"] - _numbered(session))

    def listing(counts):
        return ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) or "none"

    line = f"[summary {label}] {listing(seen)} | drops: {listing(lost)}"
    if short:
        line += f" | vad_too_short {short} (not in the estimate)"
    if times:
        p95 = times[int(0.95 * (len(times) - 1))]
        line += (f" | correction latency median {times[len(times) // 2]} ms, "
                 f"p95 {p95} ms")
    if drafts:
        line += (f" | first draft median {drafts[len(drafts) // 2]} ms "
                 "after speech starts")
    if _early_share(counts):
        line += f" | {_early_share(counts)}"
    if counts["segments"]:
        line += f" | estimate: {_estimate(counts)}"
    if session["segments"]:
        line += f" | whole session: {_estimate(session)}"
        if _early_share(session):
            line += f", {_early_share(session)}"
    return line
