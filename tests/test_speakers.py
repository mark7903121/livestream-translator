"""Speaker labels without the model: every "voice" is a tone, and the fake
voiceprint says how much of each tone is in the audio."""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

import download_accurate  # noqa: E402
import drops  # noqa: E402
import speakers  # noqa: E402
from server import CountingTracker, unsure_reason  # noqa: E402
from speakers import MANY, UNSURE, SpeakerTracker, Voice  # noqa: E402

SR = 16000
ANN, BEA, CHO = 200, 320, 510  # Hz


def say(hz, seconds, amp=0.3):
    t = np.arange(int(SR * seconds)) / SR
    return (amp * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def pause(seconds):
    return np.zeros(int(SR * seconds), dtype=np.float32)


def fake_embed(samples):
    t = np.arange(len(samples)) / SR
    vector = np.array([abs(np.mean(samples * np.exp(-2j * np.pi * hz * t)))
                       for hz in (ANN, BEA, CHO)])
    return vector / np.linalg.norm(vector)


class TestTracker(unittest.TestCase):
    def setUp(self):
        self.tracker = SpeakerTracker(fake_embed)

    def labels(self, *segments):
        return [[label for _audio, _who, label in self.tracker.analyze(seg)]
                for seg in segments]

    def two_known(self):
        self.labels(*[say(ANN, 2)] * 2, *[say(BEA, 2)] * 2)

    def test_one_person_gets_no_label(self):
        parts = [self.tracker.analyze(say(ANN, 2))[0] for _ in range(3)]
        self.assertEqual([label for _, _, label in parts], ["", "", ""])
        self.assertIsInstance(parts[0][1], Voice)
        self.assertIs(parts[0][1], parts[2][1])

    def test_labels_start_once_a_second_voice_was_heard_twice(self):
        self.assertEqual(
            self.labels(say(ANN, 2), say(ANN, 2), say(BEA, 2), say(BEA, 2),
                        say(ANN, 2), say(CHO, 2), say(CHO, 2)),
            [[""], [""], [""], ["B"], ["A"], ["?"], ["C"]])

    def test_label_of_unsure_tells_whether_two_voices_have_a_name(self):
        # server.py decides by it whose sentences are context.
        for hz, want in ((ANN, ""), (ANN, ""), (BEA, ""), (BEA, "?")):
            self.tracker.analyze(say(hz, 2))
            self.assertEqual(self.tracker.label(UNSURE), want)

    def test_short_answer(self):
        # With one voice so far it is that one; with two nobody can tell.
        voice = self.tracker.analyze(say(ANN, 2))[0][1]
        self.assertIs(self.tracker.analyze(say(ANN, 0.5))[0][1], voice)
        self.two_known()
        self.assertEqual(self.tracker.analyze(say(ANN, 0.5))[0][1:],
                         (UNSURE, "?"))

    def test_doubtful_voice_is_new_once_heard_twice(self):
        self.two_known()
        blend = say(ANN, 2, 0.12) + say(CHO, 2, 0.275)  # 0.4 like Ann
        self.assertEqual(self.labels(blend, blend, say(ANN, 2), blend),
                         [["?"], ["C"], ["A"], ["C"]])

    def test_one_second_does_not_make_a_new_voice(self):
        self.two_known()
        self.assertEqual(self.labels(say(CHO, 1), say(CHO, 1)),
                         [["?"], ["?"]])

    def test_both_at_once(self):
        self.two_known()
        both = say(ANN, 2) + say(BEA, 2)
        self.assertEqual(self.tracker.analyze(both)[0][1:], (MANY, "+"))
        self.assertEqual(self.labels(say(ANN, 2)), [["A"]])

    def test_quick_change_of_speaker_is_cut_in_the_pause(self):
        self.two_known()
        seg = np.concatenate([say(ANN, 1.5), pause(0.1), say(BEA, 1.5)])
        parts = self.tracker.analyze(seg)
        self.assertEqual([label for _, _, label in parts], ["A", "B"])
        first, second = (part for part, _, _ in parts)
        edge = len(speakers.EDGE)
        # Nothing is lost, and both halves got some silence at the cut.
        np.testing.assert_array_equal(
            np.concatenate([first[:-edge], second[edge:]]), seg)
        self.assertFalse(first[-edge:].any() or second[:edge].any())
        # One person's pause is no reason to cut.
        same = np.concatenate([say(ANN, 1.5), pause(0.1), say(ANN, 1.5)])
        parts = self.tracker.analyze(same)
        self.assertEqual(len(parts), 1)
        self.assertIs(parts[0][0], same)

    def test_no_part_shorter_than_a_second(self):
        self.two_known()
        seg = np.concatenate([say(ANN, 2), pause(0.1), say(BEA, 0.6)])
        self.assertEqual(len(self.tracker.analyze(seg)), 1)

    def test_songs_heard_once_do_not_use_up_the_names(self):
        self.two_known()
        with mock.patch.object(speakers, "NAMES", "ABC"):
            self.assertEqual(self.labels(say(CHO, 2)), [["?"]])
            self.tracker._embed = lambda _samples: np.array([0.0, 0.0, -1.0])
            self.assertEqual(self.labels(say(CHO, 2), say(CHO, 2)),
                             [["?"], ["C"]])

    def test_failure_costs_only_the_label(self):
        seg = say(ANN, 2)
        self.tracker._embed = mock.Mock(side_effect=RuntimeError("x"))
        ((audio, who, label),) = self.tracker.analyze(seg)
        self.assertIs(audio, seg)
        self.assertEqual((who, label), (UNSURE, ""))

    def test_too_slow_turns_itself_off(self):
        with mock.patch.object(speakers, "SLOW_MS", -1), \
                contextlib.redirect_stdout(io.StringIO()) as log:
            for _ in range(speakers.SLOW_LIMIT):
                self.assertTrue(self.tracker.on)
                self.tracker.analyze(say(ANN, 2))
        self.assertFalse(self.tracker.on)
        self.assertIn("Speaker labels off", log.getvalue())


def like(score, axis):
    """A voiceprint this similar to like(1, ...); the rest of it is on an
    axis of its own, so two of them are only alike by score * score."""
    vector = np.zeros(16)
    vector[0], vector[axis] = score, np.sqrt(1 - score * score)
    return vector


class TestCandidates(unittest.TestCase):
    """_identify() with made-up voiceprints, to hit the limits exactly."""

    def setUp(self):
        self.start()

    def start(self):
        self.tracker = SpeakerTracker(fake_embed)
        self.known = self.hear(like(1, 1))

    def hear(self, vector, spoken=100):
        return self.tracker._identify(vector, spoken)

    def test_limits_of_known_and_new(self):
        for score, spoken, want in (
                (0.45, 40, "known"), (0.449, 200, "unsure"),
                (0.36, 200, "unsure"), (0.359, 60, "new"),
                (0.359, 59, "unsure")):
            with self.subTest(score=score, spoken=spoken):
                self.start()
                who = self.hear(like(score, 1), spoken)
                self.assertEqual("unsure" if who == UNSURE else
                                 "known" if who is self.known else "new",
                                 want)

    def test_limits_of_a_candidate(self):
        first = like(0.4, 1)
        for alike, spoken, promoted in (
                (0.51, (60, 60), True), (0.49, (200, 200), False),
                (0.51, (59, 60), False), (0.51, (60, 59), False)):
            with self.subTest(alike=alike, spoken=spoken):
                self.start()
                second = np.zeros(16)
                second[0] = 0.4
                second[1] = (alike - 0.4 * 0.4) / first[1]
                second[2] = np.sqrt(1 - second @ second)
                self.assertEqual(self.hear(first, spoken[0]), UNSURE)
                who = self.hear(second, spoken[1])
                self.assertEqual(isinstance(who, Voice), promoted)
                self.assertIsNot(who, self.known)

    def test_one_person_never_becomes_two(self):
        # Mostly 0.8 like the average of this voice, now and then only 0.4,
        # but then every time in a different way.
        self.tracker = SpeakerTracker(fake_embed)
        voice = self.hear(like(0.8, 1))
        for axis in (2, 3):
            self.assertIs(self.hear(like(0.8, axis)), voice)
        for axis in range(4, 14, 2):
            self.assertIs(self.hear(like(0.8, axis)), voice)
            self.assertEqual(self.hear(like(0.4, axis + 1)), UNSURE)
        self.assertEqual(self.tracker._voices, [voice])
        self.assertEqual(self.tracker.label(voice), "")

    def test_candidate_that_turned_out_to_be_known_does_not_count(self):
        candidate = like(0.4, 1)
        self.assertEqual(self.hear(candidate), UNSURE)
        self.assertIs(self.hear(like(0.7, 1)), self.known)
        self.assertGreater(self.known.likeness(candidate), speakers.MATCH)
        # Doubtful, and like the candidate.
        vector = np.zeros(16)
        vector[:3] = 0.15, 0.65, np.sqrt(1 - 0.15 ** 2 - 0.65 ** 2)
        self.assertGreater(candidate @ vector, speakers.ALIKE)
        self.assertEqual(self.hear(vector), UNSURE)
        self.assertEqual(self.tracker._voices, [self.known])

    def test_only_the_latest_candidates_are_kept(self):
        last = speakers.CANDIDATES + 1
        for axis in range(1, last + 1):
            self.assertEqual(self.hear(like(0.4, axis)), UNSURE)
        self.assertEqual(self.hear(like(0.4, 1)), UNSURE)
        self.assertIsInstance(self.hear(like(0.4, last)), Voice)

    def test_no_name_left(self):
        with mock.patch.object(speakers, "NAMES", "A"):
            self.assertIs(self.hear(like(1, 1)), self.known)
            for _ in range(3):
                self.assertEqual(self.hear(like(0.4, 1)), UNSURE)
        self.assertEqual(self.tracker._voices, [self.known])


class TestUnsureReasons(unittest.TestCase):
    def test_limits(self):
        for scores, spoken, want in (
                (None, 39, "too_short"),
                ([0.44, 0.1], 200, "dead_zone"), ([0.36], 200, "dead_zone"),
                ([0.47, 0.42], 200, "margin"),
                ([0.35], 59, "new_voice_short"), ([], 59, "new_voice_short"),
                ([0.1] * 8, 60, "other")):
            self.assertEqual(unsure_reason(scores, spoken), want)

    def test_every_unsure_segment_is_counted_with_its_reason(self):
        tracker = CountingTracker(fake_embed)
        drops.summary("", total=True)
        for hz in (ANN, ANN, BEA, BEA):
            tracker.analyze(say(hz, 2))
        self.assertEqual(drops.summary(""), "")
        for seg in (say(ANN, 0.5),
                    say(ANN, 2, 0.12) + say(CHO, 2, 0.275),
                    say(CHO, 1), say(CHO, 1)):
            self.assertIs(tracker.analyze(seg)[0][1], UNSURE)
        line = drops.summary("")
        for part in ("speaker_unsure 4", "speaker_unsure_too_short 1",
                     "speaker_unsure_dead_zone 1",
                     "speaker_unsure_new_voice_short 2"):
            self.assertIn(part, line)


class TestModel(unittest.TestCase):
    def setUp(self):
        self.model = Path(tempfile.mkdtemp()) / "voice.onnx"
        for patch in (mock.patch.object(speakers, "MODEL", self.model),
                      mock.patch.dict(os.environ, {"WLT_SPEAKERS": ""})):
            patch.start()
            self.addCleanup(patch.stop)

    def load(self):
        with contextlib.redirect_stdout(io.StringIO()) as log:
            return speakers.load_embedder(), log.getvalue()

    def test_off_without_the_model_file(self):
        embed, log = self.load()
        self.assertIsNone(embed)
        self.assertIn("setup-speakers.bat", log)

    def test_on_unless_slow_broken_or_switched_off(self):
        self.model.write_bytes(b"x")
        with mock.patch.object(speakers, "Embedder") as embedder:
            with mock.patch.object(speakers, "warm_up", return_value=30):
                self.assertIs(self.load()[0], embedder.return_value)
                with mock.patch.dict(os.environ, {"WLT_SPEAKERS": "off"}):
                    self.assertIsNone(self.load()[0])
            with mock.patch.object(speakers, "warm_up", return_value=999):
                embed, log = self.load()
                self.assertIsNone(embed)
                self.assertIn("too slow", log)
            embedder.side_effect = RuntimeError("bad file")
            embed, log = self.load()
            self.assertIsNone(embed)
            self.assertIn("bad file", log)

    def test_download_is_only_installed_after_it_worked(self):
        def download(_url, dest):
            dest.write_bytes(b"model")

        with mock.patch.object(download_accurate, "download", download), \
                mock.patch.object(speakers, "Embedder") as embedder, \
                contextlib.redirect_stdout(io.StringIO()):
            embedder.side_effect = RuntimeError("bad file")
            with self.assertRaises(RuntimeError):
                speakers.main()
            self.assertFalse(self.model.exists())
            embedder.side_effect = None
            speakers.main()
        self.assertEqual(self.model.read_bytes(), b"model")


if __name__ == "__main__":
    unittest.main()
