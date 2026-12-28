"""Energy-based voice activity detection and sentence segmentation.

Input: 16 kHz mono float32 samples in [-1, 1], fed in arbitrary chunks.
Output: complete speech segments (numpy float32 arrays) via feed()/flush().

Rules (tuned for live-stream speech):
- A segment starts after 2 consecutive speech frames (20 ms each),
  including 300 ms of pre-roll so word onsets are not clipped.
- A segment ends after 660 ms of silence (650 in whole frames). A breath
  in the middle of a sentence is shorter, so Whisper hears it in one piece.
- 160 ms of speech make a segment: a one-syllable answer ("네") has about
  150-300 ms of voice. Under 300 ms its draft is not shown.
- 80-160 ms is too little to recognize alone and is put in front of the
  next segment if that starts within 1 s. Less is a click: dropped.
- Segments are force-cut at 11 s so subtitles keep flowing during
  long monologues without pauses. The cut goes to a clear dip in the last
  1.5 s if there is one, and the audio after it opens the next segment.
- Soft speech counts too when it stands out from the last 4 s (see
  _is_speech); speech at normal volume is cut exactly as without that.
- After 320 ms of silence the segment is offered early (see paused), since
  most pauses that long do end it. This never changes where it is cut.
"""
from collections import deque

import numpy as np

SAMPLE_RATE = 16000
FRAME = 320  # 20 ms
PRE_ROLL_FRAMES = 15  # 300 ms
START_FRAMES = 2
END_SILENCE_FRAMES = 33  # 660 ms
EARLY_SILENCE_FRAMES = 16  # 320 ms
SOFT_TAIL_FRAMES = 3  # 60 ms of sound after that may be a soft last word
MIN_SPEECH_FRAMES = 8  # 160 ms
SHORT_SPEECH_FRAMES = 15  # 300 ms; less than this may well be a noise
MIN_FRAGMENT_FRAMES = 4  # 80 ms
FRAGMENT_GAP_FRAMES = 50  # 1 s; has to be more than END_SILENCE_FRAMES
PARTIAL_MIN_FRAMES = 30  # 600 ms
MAX_SEGMENT_FRAMES = 550  # 11 s
CUT_SEARCH_FRAMES = 75  # 1.5 s
CUT_LEVEL = 0.5  # of the median level: anything above is no clear dip
SPEECH_RMS = 0.008
QUIET_RMS = 0.005  # lowest level that can be speech, about -46 dBFS
FLOOR_FRAMES = 200  # 4 s
FLOOR_PERCENTILE = 20


class Segmenter:
    def __init__(self):
        self._pending = np.zeros(0, dtype=np.float32)
        self._pre_roll = deque(maxlen=PRE_ROLL_FRAMES)
        self._segment = []
        self._speech_frames = 0
        self._silence_frames = 0
        self._loud_run = 0
        self._noise_rms = 0.002
        self._recent = deque(maxlen=FLOOR_FRAMES)  # levels, speech included
        self._flags = deque(maxlen=CUT_SEARCH_FRAMES)  # speech or not
        self._loud = False  # the current segment has normal volume
        # (frames, speech frames, first, last speech frame) of a sound that
        # was too short alone and waits for the next segment.
        self._fragment = None
        self._frame_no = 0
        self._start_frame = 0
        # (first, last speech frame, number of speech frames) of every
        # segment handed out, in order.
        self.spans = deque()
        # (span so far, audio) once the current segment has been silent for
        # 320 ms; None again when it goes on or ends, or when something soft
        # is heard. The server sets it to None once it has used it.
        self.paused = None
        # Span of the newest segment, None when something soft was heard
        # after its last pause of 320 ms. If the span of paused is the same,
        # the segment has nothing that the audio of paused lacks.
        self.unchanged = None
        self._soft_frames = 0  # since that pause
        # Read and reset by the server, to log speech lost in here.
        self.dropped_short = 0
        self.quiet_frames = 0

    def _is_speech(self, frame):
        rms = float(np.sqrt(np.mean(frame * frame))) if frame.size else 0.0
        self._recent.append(rms)
        threshold = max(SPEECH_RMS, self._noise_rms * 3.0)
        if rms > threshold:
            self._loud = bool(self._segment)
            return True
        if rms > QUIET_RMS and not self._loud:
            # Soft speech has gaps that show the real background, steady
            # music has none: its own level becomes the floor within 4 s.
            # This only ever lowers the threshold.
            floor = float(np.percentile(self._recent, FLOOR_PERCENTILE))
            threshold = min(threshold, max(QUIET_RMS, floor * 3.0))
            if rms > threshold:
                return True
        if rms > threshold / 2:  # maybe speech, but too quiet
            if self._segment:
                self._soft_frames += 1
            else:
                self.quiet_frames += 1
        # Track the noise floor only on quiet frames.
        self._noise_rms = 0.95 * self._noise_rms + 0.05 * rms
        return False

    def _finish(self):
        audio = None
        self.paused = None
        last = self._frame_no - self._silence_frames
        if self._segment and self._speech_frames >= MIN_SPEECH_FRAMES:
            audio = np.concatenate(self._segment)
            span = (self._start_frame, last, self._speech_frames)
            self.spans.append(span)
            self.unchanged = (span if self._soft_frames < SOFT_TAIL_FRAMES
                              else None)
        elif self._segment and self._speech_frames >= MIN_FRAGMENT_FRAMES:
            self._fragment = (self._segment, self._speech_frames,
                              self._start_frame, last)
        elif self._segment:
            self.dropped_short += 1
        self._loud = False
        self._segment = []
        self._speech_frames = 0
        self._silence_frames = 0
        self._loud_run = 0
        return audio

    def _force_cut(self):
        """End a segment that got too long at the quietest moment of its
        last 1.5 s, so that the cut does not split a word. What follows is
        kept as the start of the next segment. It must hold enough speech
        never to count as short, or it might get lost: without such a
        moment the cut is made at the very end."""
        levels = list(self._recent)[-CUT_SEARCH_FRAMES:]
        quietest = CUT_LEVEL * float(np.median(levels))
        keep = kept_speech = speech = 0
        for back in range(1, len(levels) + 1):
            speech += self._flags[-back]
            if speech >= SHORT_SPEECH_FRAMES and levels[-back] < quietest:
                quietest, keep, kept_speech = levels[-back], back, speech
        if not keep:
            return self._finish()
        rest = self._segment[-keep:]
        silence, loud = self._silence_frames, self._loud
        del self._segment[-keep:]
        self._speech_frames -= kept_speech
        self._silence_frames = keep  # tells _finish() where this part ends
        audio = self._finish()
        self._segment = rest
        self._speech_frames = kept_speech
        self._silence_frames = silence
        self._start_frame = self._frame_no - keep + 1
        self._loud = loud
        return audio

    def _pause(self):
        """The current segment for self.paused, filled up with silence to the
        length it has if it ends here: Whisper may ignore very short audio."""
        self._soft_frames = 0
        missing = END_SILENCE_FRAMES - self._silence_frames
        return ((self._start_frame, self._frame_no - self._silence_frames,
                 self._speech_frames),
                np.concatenate([*self._segment,
                                np.zeros(missing * FRAME, dtype=np.float32)]))

    def feed(self, samples):
        """Feed samples; return a list of finished segments."""
        finished = []
        if samples.size:
            self._pending = np.concatenate([self._pending, samples])
        while self._pending.size >= FRAME:
            frame = self._pending[:FRAME]
            self._pending = self._pending[FRAME:]
            self._frame_no += 1
            speech = self._is_speech(frame)
            self._flags.append(speech)
            if not self._segment:
                self._pre_roll.append(frame)
                self._loud_run = self._loud_run + 1 if speech else 0
                if self._loud_run >= START_FRAMES:
                    before, spoken, first, _last = self._fragment or (
                        [], 0, self._frame_no - self._loud_run, 0)
                    self._fragment = None
                    self._segment = before + list(self._pre_roll)
                    self._speech_frames = spoken + self._loud_run
                    self._start_frame = first
                    self._silence_frames = 0
                    self._pre_roll.clear()
                elif (self._fragment and self._frame_no - self._fragment[3]
                        > FRAGMENT_GAP_FRAMES):
                    self._fragment = None
                    self.dropped_short += 1
                continue
            self._segment.append(frame)
            if speech:
                self._speech_frames += 1
                self._silence_frames = 0
                self.paused = None
            else:
                self._silence_frames += 1
                if (self._silence_frames == EARLY_SILENCE_FRAMES
                        and self._speech_frames >= MIN_SPEECH_FRAMES):
                    self.paused = self._pause()
                elif self._soft_frames >= SOFT_TAIL_FRAMES:
                    self.paused = None  # its audio lacks the soft part
            if self._silence_frames >= END_SILENCE_FRAMES:
                seg = self._finish()
                if seg is not None:
                    finished.append(seg)
            elif len(self._segment) >= MAX_SEGMENT_FRAMES:
                seg = self._force_cut()
                if seg is not None:
                    finished.append(seg)
        return finished

    def current_segment(self):
        """Audio of the in-progress segment, for partial recognition."""
        if self._speech_frames < PARTIAL_MIN_FRAMES or not self._segment:
            return None
        return np.concatenate(self._segment)

    def flush(self):
        """Return the pending segment, if any (used when stopping)."""
        finished = []
        if self._pending.size:
            # The padded frame can itself complete a segment.
            finished = self.feed(
                np.zeros(FRAME - self._pending.size, dtype=np.float32))
        seg = self._finish()
        if self._fragment:  # nothing follows that it could be part of
            self._fragment = None
            self.dropped_short += 1
        return finished + ([seg] if seg is not None else [])
