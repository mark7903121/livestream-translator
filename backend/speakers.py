"""Who is speaking: speaker labels, and speaker changes inside a segment.

One small voiceprint model on the CPU, run by the sherpa-onnx package that
is installed anyway. No GPU memory. Without the model file all of this is
off and the pipeline works as before. Running this file downloads the model
(setup-speakers.bat). Voiceprints stay in memory until the connection ends.

A wrong name is worse than none, so everything doubtful is UNSURE. The
limits below are estimates, not measured on real broadcasts.
"""
import os
import time
from collections import deque
from pathlib import Path

import numpy as np

import drops

MODEL_NAME = "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
MODEL = Path(__file__).resolve().parent / "models" / "speaker" / MODEL_NAME
MODEL_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/"
             "speaker-recongition-models/" + MODEL_NAME)  # their spelling

UNSURE = "?"
MANY = "+"  # several people at once

# Cosine similarity of two voiceprints: 1 is the same, 0 is unrelated.
MATCH = 0.45    # at least this: a known voice...
MARGIN = 0.08   # ...if it also beats the second best by this much
NEW = 0.36      # less than this to everybody: a new voice
ALIKE = 0.50    # between NEW and MATCH: new once two segments are this alike
CHANGE = 0.25   # less than this before and after a pause: two people
BALANCE = 0.15  # similar to two unlike voices about equally: both talk

FRAME = 320  # 20 ms, as in vad.py
QUIET_SHARE = 0.2       # of the loudest frames; anything below is a pause
MIN_FRAMES = 40         # 0.8 s of speech, or there is no usable voiceprint
NEW_FRAMES = 60         # 1.2 s before a new voice is believed
CANDIDATES = 4          # voiceprints between NEW and MATCH kept, the latest
PAUSE_FRAMES = 3        # 60 ms: people taking turns leave at least this
SIDE_FRAMES = 50        # 1 s of speech on both sides of a cut. Far more
                        # than a "short" segment, so no part can get lost.
MAX_CUTS = 2            # pauses examined per segment, the longest ones
SIDE_WINDOW = 100       # 2 s next to the pause are compared
WHOLE_WINDOW = 150      # 3 s are enough for a segment without such a pause
EDGE = np.zeros(3200, dtype=np.float32)  # silence where a segment was cut
NAMES = "ABCDEFGH"

WARMUP_MAX_MS = 150     # for 2 s of audio on an idle PC; slower: off
SLOW_MS = 400           # one segment while everything else is running
SLOW_LIMIT = 3          # this many slow ones in a row: off


class Embedder:
    """samples -> voiceprint of length 1"""

    def __init__(self, model):
        import sherpa_onnx

        config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(model), num_threads=1, debug=False, provider="cpu")
        if not config.validate():
            raise RuntimeError(f"{model} is not usable")
        self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)

    def __call__(self, samples):
        stream = self._extractor.create_stream()
        stream.accept_waveform(16000, samples)
        stream.input_finished()
        return _unit(np.asarray(self._extractor.compute(stream),
                                dtype=np.float32))


def _unit(vector):
    return vector / max(float(np.linalg.norm(vector)), 1e-9)


def warm_up(embed):
    """Milliseconds for 2 s of audio; the first run is not counted."""
    noise = np.random.default_rng(0).normal(0, 0.01, 32000).astype(np.float32)
    for _ in range(2):
        started = time.perf_counter()
        embed(noise)
        ms = int((time.perf_counter() - started) * 1000)
    return ms


def load_embedder():
    """The voiceprint model, or None. Says which, and why."""
    if os.environ.get("WLT_SPEAKERS", "").strip().lower() == "off":
        print("Speaker labels off (WLT_SPEAKERS=off).", flush=True)
        return None
    if not MODEL.exists():
        print("Speaker labels off: run setup-speakers.bat once to install "
              "them (about 28 MB).", flush=True)
        return None
    try:
        embed = Embedder(MODEL)
        ms = warm_up(embed)
    except Exception as exc:
        print(f"Speaker labels off ({type(exc).__name__}: {exc}).", flush=True)
        return None
    if ms > WARMUP_MAX_MS:
        print(f"Speaker labels off: too slow on this PC ({ms} ms, limit "
              f"{WARMUP_MAX_MS} ms).", flush=True)
        return None
    print(f"Speaker labels on ({ms} ms for 2 s of audio, CPU).", flush=True)
    return embed


class Voice:
    def __init__(self, vector):
        self._sum = vector
        self.name = ""  # until it was heard twice

    @property
    def centre(self):
        return _unit(self._sum)

    def likeness(self, vector):
        return float(self.centre @ vector)

    def add(self, vector):
        self._sum = self._sum + vector


def _pauses(speech):
    """Middle frames of the longest pauses that could separate two people."""
    before = np.cumsum(speech)
    found, start = [], None
    for i, loud in enumerate(speech):
        if not loud:
            start = i if start is None else start
            continue
        if (start is not None and i - start >= PAUSE_FRAMES
                and before[start] >= SIDE_FRAMES
                and before[-1] - before[start] >= SIDE_FRAMES):
            found.append((i - start, (start + i) // 2))
        start = None
    return [middle for _length, middle in sorted(found)[::-1][:MAX_CUTS]]


class SpeakerTracker:
    """The voices of one connection. analyze() runs on one worker thread."""

    def __init__(self, embed):
        self._embed = embed
        self._voices = []
        self._candidates = deque(maxlen=CANDIDATES)
        self._slow = 0
        self.on = True

    def analyze(self, seg):
        """[(audio, who, label)]: one entry, or two if somebody else takes
        over after a pause too short for the VAD. who is a Voice, UNSURE or
        MANY; label is what to show, "" as long as only one person talks."""
        started = time.perf_counter()
        try:
            parts = self._parts(seg)
        except Exception:
            drops.note("speaker_error")
            parts = [(seg, UNSURE)]
        ms = int((time.perf_counter() - started) * 1000)
        self._slow = self._slow + 1 if ms > SLOW_MS else 0
        if self._slow >= SLOW_LIMIT:
            self.on = False
            print(f"Speaker labels off: {SLOW_LIMIT} segments in a row took "
                  f"over {SLOW_MS} ms, last one {ms} ms.", flush=True)
        for _part, who in parts:
            if who in (UNSURE, MANY):
                drops.note("speaker_unsure" if who == UNSURE
                           else "speaker_many")
        return [(part, who, self.label(who)) for part, who in parts]

    def label(self, who):
        if sum(bool(voice.name) for voice in self._voices) < 2:
            return ""
        return (who.name or UNSURE) if isinstance(who, Voice) else who

    def _parts(self, seg):
        count = len(seg) // FRAME
        frames = seg[:count * FRAME].reshape(count, FRAME)
        levels = np.sqrt(np.mean(frames * frames, axis=1))
        # The fifth loudest frame: a click does not set the scale.
        speech = levels > QUIET_SHARE * np.sort(levels)[-5:][0]
        spoken = int(speech.sum())
        if spoken < MIN_FRAMES:
            return [(seg, self._identify(None, spoken))]

        def voiceprint(first, last):
            loud = first + np.flatnonzero(speech[first:last])
            return self._embed(seg[loud[0] * FRAME:(loud[-1] + 1) * FRAME])

        compared = []
        for cut in _pauses(speech):
            left = voiceprint(max(0, cut - SIDE_WINDOW), cut)
            right = voiceprint(cut, min(count, cut + SIDE_WINDOW))
            compared.append((float(left @ right), cut, left, right))
        if compared:
            likeness, cut, left, right = min(compared, key=lambda c: c[0])
            if likeness < CHANGE:
                drops.note("speaker_split")
                at = cut * FRAME
                return [
                    (np.concatenate([seg[:at], EDGE]),
                     self._identify(left, int(speech[:cut].sum()))),
                    (np.concatenate([EDGE, seg[at:]]),
                     self._identify(right, int(speech[cut:].sum())))]
            whole = _unit(left + right)
        else:
            loud = np.flatnonzero(speech)
            first = max(loud[0], (loud[0] + loud[-1] - WHOLE_WINDOW) // 2)
            whole = voiceprint(first, first + WHOLE_WINDOW)
        return [(seg, self._identify(whole, spoken))]

    def _identify(self, vector, spoken):
        if vector is None:
            # Too short to tell, but with one voice so far it is that one.
            return self._voices[0] if len(self._voices) == 1 else UNSURE
        ranked = sorted(((voice.likeness(vector), voice)
                         for voice in self._voices),
                        key=lambda pair: pair[0], reverse=True)
        score, voice = ranked[0] if ranked else (-1.0, None)
        second, other = ranked[1] if len(ranked) > 1 else (-1.0, None)
        if (second >= MATCH and score - second < BALANCE
                and voice.name and other.name
                and voice.likeness(other.centre) < NEW):
            return MANY
        if score >= MATCH and score - second >= MARGIN:
            return self._heard_again(voice, vector)
        if score >= MATCH or spoken < NEW_FRAMES:
            return UNSURE
        if score < NEW:
            return self._new_voice(vector)
        return self._candidate(vector)

    def _heard_again(self, voice, vector):
        voice.add(vector)
        if not voice.name:  # heard twice: not just a noise or a song
            voice.name = NAMES[sum(bool(v.name) for v in self._voices)]
        return voice

    def _candidate(self, vector):
        """Somewhat like a known voice: the same person sounding different,
        or somebody similar. Two such segments that are clearly more like
        each other than like any known voice are a new one."""
        # Known voices move and get more, so the old ones are checked again.
        # That also removes those that have become a voice themselves.
        self._candidates = deque(
            (old for old in self._candidates
             if all(voice.likeness(old) < MATCH for voice in self._voices)),
            maxlen=CANDIDATES)
        twin = max(self._candidates, key=lambda old: float(old @ vector),
                   default=None)
        if twin is not None and float(twin @ vector) >= ALIKE:
            voice = self._new_voice(twin)
            if voice != UNSURE:
                return self._heard_again(voice, vector)
        self._candidates.append(vector)
        return UNSURE

    def _new_voice(self, vector):
        if len(self._voices) == len(NAMES):
            once = [voice for voice in self._voices if not voice.name]
            if not once:
                return UNSURE
            self._voices.remove(once[0])
        self._voices.append(Voice(vector))
        return self._voices[-1]


def main():
    """Download the model. It only gets its real name after it has worked."""
    from download_accurate import download, sha256_of

    if MODEL.exists():
        print(f"Already installed: {MODEL}")
        return
    unchecked = MODEL.with_suffix(".unchecked")
    download(MODEL_URL, unchecked)
    ms = warm_up(Embedder(unchecked))
    # Not pinned: the official value could not be looked up offline.
    print(f"SHA-256 (not verified): {sha256_of(unchecked)}")
    unchecked.replace(MODEL)
    print(f"Speaker model works, {ms} ms for 2 s of audio. Restart the "
          "backend to use it.")


if __name__ == "__main__":
    main()
