import asyncio
import contextlib
import io
import json
import os
import socket
import sys
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np
import websockets
import websockets.exceptions

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

import drops  # noqa: E402
import server  # noqa: E402
from accurate import AccurateStage  # noqa: E402
from server import (ALLOWED_ORIGINS, explain_rejected_origin,  # noqa: E402
                    has_speech_text, parse_sense_voice)
from vad import Segmenter  # noqa: E402

SR = 16000


def tone(seconds, amp=0.3, freq=220):
    t = np.arange(int(SR * seconds)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def silence(seconds):
    return np.zeros(int(SR * seconds), dtype=np.float32)


class TestParse(unittest.TestCase):
    def test_korean(self):
        lang, text = parse_sense_voice("<|ko|><|NEUTRAL|><|Speech|><|withitn|>안녕하세요.")
        self.assertEqual(lang, "ko")
        self.assertEqual(text, "안녕하세요.")

    def test_japanese(self):
        lang, text = parse_sense_voice("<|ja|><|HAPPY|>ありがとう")
        self.assertEqual((lang, text), ("ja", "ありがとう"))

    def test_spaced_cjk_collapsed(self):
        lang, text = parse_sense_voice("조 금만 생각 을 하 면서 살 면 훨씬 편할 거야.")
        self.assertNotIn("조 금", text)

    def test_normal_korean_spacing_kept(self):
        _, text = parse_sense_voice("안녕하세요 피어나 여러분 반가워요")
        self.assertEqual(text, "안녕하세요 피어나 여러분 반가워요")

    def test_no_tag(self):
        self.assertEqual(parse_sense_voice("hello"), ("auto", "hello"))


class TestSegmenter(unittest.TestCase):
    def test_sentence_split_on_pause(self):
        seg = Segmenter()
        out = seg.feed(np.concatenate([silence(0.3), tone(1.0), silence(0.8)]))
        self.assertEqual(len(out), 1)
        self.assertGreater(len(out[0]) / SR, 0.9)
        self.assertLess(len(out[0]) / SR, 2.0)

    def test_short_click_dropped(self):
        seg = Segmenter()
        out = seg.feed(np.concatenate([silence(0.2), tone(0.05), silence(0.8)]))
        self.assertEqual(out, [])

    def test_force_cut_long_speech(self):
        seg = Segmenter()
        self.assertEqual(seg.feed(tone(10.0)), [])
        out = seg.feed(tone(6.0))
        self.assertEqual(len(out), 1)
        self.assertLessEqual(len(out[0]) / SR, 11.1)

    def test_breath_inside_a_sentence_does_not_cut_it(self):
        for pause, count in ((0.5, 1), (0.8, 2)):
            out, _ = self.feed(tone(1.0), silence(pause), tone(1.0),
                               silence(0.8))
            self.assertEqual(len(out), count, pause)

    def test_force_cut_goes_to_the_pause_and_loses_nothing(self):
        # 11.0 s are full 0.6 s after a pause of 0.2 s.
        audio = np.concatenate([tone(10.2), silence(0.2), tone(1.8), silence(0.8)])
        out, seg = self.feed(audio)
        self.assertEqual([len(part) // 320 for part in out], [519, 124])
        np.testing.assert_array_equal(np.concatenate(out), audio[:643 * 320])
        self.assertEqual(out[0][-9 * 320:].any(), False)
        self.assertEqual(list(seg.spans), [(0, 519, 510), (520, 610, 90)])
        self.assertEqual(seg.dropped_short, 0)

    def test_force_cut_leaves_no_short_rest(self):
        # Only 0.1 s of speech after the pause: too little for a segment
        # that would be shown without asking Whisper. Cut at the end.
        out, _ = self.feed(tone(10.8), silence(0.1), tone(2.1), silence(0.8))
        self.assertEqual(len(out[0]) // 320, 550)

    def test_force_cut_without_a_clear_pause_is_at_the_end(self):
        out, _ = self.feed(tone(10.2), tone(0.2, 0.2), tone(2.0), silence(0.8))
        self.assertEqual(len(out[0]) // 320, 550)

    def test_current_segment_for_partial(self):
        seg = Segmenter()
        seg.feed(np.concatenate([silence(0.2), tone(0.5)]))
        self.assertIsNone(seg.current_segment())
        seg.feed(tone(1.5))
        current = seg.current_segment()
        self.assertIsNotNone(current)
        self.assertGreater(len(current) / SR, 1.2)

    def test_flush_returns_pending(self):
        seg = Segmenter()
        seg.feed(np.concatenate([silence(0.2), tone(1.0)]))
        out = seg.flush()
        self.assertEqual(len(out), 1)

    def test_two_sentences(self):
        seg = Segmenter()
        audio = np.concatenate([tone(0.8), silence(0.8), tone(0.8), silence(0.8)])
        out = seg.feed(audio)
        self.assertEqual(len(out), 2)
        # One span per segment; the pause between them is 0.8 s.
        (_, first_end, _), (second_start, _, _) = seg.spans
        self.assertAlmostEqual((second_start - first_end) * 0.02, 0.8,
                               delta=0.05)

    def test_dropped_click_is_counted(self):
        seg = Segmenter()
        seg.feed(np.concatenate([silence(0.2), tone(0.05), silence(0.8)]))
        self.assertEqual(seg.dropped_short, 1)

    def test_flush_keeps_a_segment_its_own_padding_completes(self):
        seg = Segmenter()
        # 32 silent frames and a bit: the padded 33rd ends the segment.
        audio = np.concatenate([tone(1.0), np.zeros(32 * 320 + 100, np.float32)])
        self.assertEqual(seg.feed(audio), [])
        self.assertEqual(len(seg.flush()), 1)
        self.assertEqual(len(seg.spans), 1)

    def feed(self, *parts):
        """(segments, segmenter)"""
        seg = Segmenter()
        return seg.feed(np.concatenate(parts)), seg

    def test_one_syllable_is_enough(self):
        out, seg = self.feed(silence(0.3), tone(0.2), silence(0.8))
        self.assertEqual(len(out), 1)
        self.assertEqual(seg.spans[0][2], 10)  # known to be short
        self.assertEqual(seg.dropped_short, 0)

    def test_fragment_joins_the_next_segment(self):
        out, seg = self.feed(silence(0.3), tone(0.1), silence(0.8), tone(1.0),
                             silence(0.8))
        self.assertEqual(len(out), 1)
        self.assertGreater(len(out[0]) / SR, 1.7)
        self.assertEqual((seg.spans[0][2], seg.dropped_short), (55, 0))

    def test_fragment_with_nothing_close_behind_is_dropped(self):
        out, seg = self.feed(silence(0.3), tone(0.1), silence(1.2), tone(1.0),
                             silence(0.8))
        self.assertEqual((len(out), seg.spans[0][2], seg.dropped_short),
                         (1, 50, 1))
        _, seg = self.feed(silence(0.3), tone(0.1))
        self.assertEqual((seg.flush(), seg.dropped_short), ([], 1))

    def test_clicks_stay_out(self):
        out, seg = self.feed(*[silence(0.8), tone(0.06)] * 10, silence(1.0))
        self.assertEqual((out, seg.dropped_short), ([], 10))

    # A sine with amplitude 0.0085 has a level of 0.006: under the normal
    # threshold of 0.008, above the one for a quiet background.
    SOFT = 0.0085

    @staticmethod
    def hiss(seconds, level):
        rng = np.random.default_rng(0)
        return rng.normal(0, level, int(SR * seconds)).astype(np.float32)

    def test_soft_speech_over_a_quiet_background(self):
        for background in (silence, lambda s: self.hiss(s, 0.001)):
            out, seg = self.feed(background(2), tone(1.0, self.SOFT),
                                 background(0.8))
            self.assertEqual(len(out), 1)
            self.assertEqual(seg.quiet_frames, 0)

    def test_soft_sound_over_a_noisy_background_is_no_speech(self):
        out, _ = self.feed(self.hiss(4, 0.003), tone(1.0, self.SOFT),
                           self.hiss(0.8, 0.003))
        self.assertEqual(out, [])

    def test_soft_music_does_not_keep_triggering(self):
        out, _ = self.feed(tone(30, self.SOFT))
        self.assertEqual(out, [])
        # Starting out of silence it is taken for speech once, for the
        # seconds the noise floor needs to notice.
        out, _ = self.feed(silence(3), tone(30, self.SOFT))
        self.assertLessEqual(len(out), 1)
        # A slow beat between levels of 0.003 and 0.007.
        t = np.arange(SR * 30) / SR
        beat = 1 + 0.4 * np.sin(2 * np.pi * 2 * t)
        out, _ = self.feed((tone(30, 0.0071) * beat).astype(np.float32))
        self.assertEqual(out, [])

    def test_pause_after_normal_speech_is_found_as_before(self):
        # The soft tail (level 0.006) does not hold the sentence open.
        out, seg = self.feed(silence(1), tone(1.0), tone(0.8, self.SOFT))
        self.assertEqual((len(out), seg.spans[0][2]), (1, 50))

    def test_segment_is_offered_early_and_as_long_as_the_final_one(self):
        _, seg = self.feed(silence(0.3), tone(1.0), silence(0.3))
        self.assertIsNone(seg.paused)
        self.assertEqual(seg.feed(silence(0.02)), [])  # 320 ms
        span, audio = seg.paused
        out = seg.feed(silence(0.4))
        self.assertEqual([len(part) for part in out], [len(audio)])
        np.testing.assert_array_equal(out[0], audio)
        self.assertEqual((seg.paused, list(seg.spans), seg.unchanged),
                         (None, [span], span))

    def test_early_offer_is_outdated_by_more_speech(self):
        for more, amp in ((0.5, 0.3), (0.2, self.SOFT)):
            _, seg = self.feed(silence(0.3), tone(1.0), silence(0.4))
            span, _ = seg.paused
            self.assertEqual(len(seg.feed(np.concatenate(
                [tone(more, amp), silence(0.8)]))), 1)
            # The soft tail is in the audio, but does not count as speech.
            self.assertEqual(seg.spans[0] == span, amp == self.SOFT)
            self.assertNotEqual(seg.unchanged, span)

    def test_early_offer_stays_until_something_soft_is_heard(self):
        _, seg = self.feed(silence(0.3), tone(1.0), silence(0.4))
        offer = seg.paused
        seg.feed(silence(0.1))
        self.assertIs(seg.paused, offer)
        seg.feed(tone(0.1, self.SOFT))
        self.assertIsNone(seg.paused)

    def test_nothing_is_offered_early_without_enough_speech(self):
        _, seg = self.feed(silence(0.3), tone(0.1), silence(0.4))
        self.assertIsNone(seg.paused)

    def test_partial_starts_after_600_ms(self):
        _, seg = self.feed(silence(0.2), tone(0.58))
        self.assertIsNone(seg.current_segment())
        seg.feed(tone(0.04))
        self.assertIsNotNone(seg.current_segment())


class TestSpeechText(unittest.TestCase):
    def test_punctuation_only(self):
        self.assertFalse(has_speech_text("。"))
        self.assertFalse(has_speech_text("..."))
        self.assertFalse(has_speech_text(""))

    def test_real_text(self):
        self.assertTrue(has_speech_text("안녕하세요."))
        self.assertTrue(has_speech_text("hello"))

    def test_long_real_word_passes(self):
        self.assertTrue(has_speech_text("Congratulations"))
        self.assertEqual(parse_sense_voice("<|en|>Congratulations, everyone!"),
                         ("en", "Congratulations, everyone!"))

    def test_long_numbers_are_not_gibberish(self):
        self.assertTrue(has_speech_text("100000000원 벌었어요"))
        self.assertTrue(has_speech_text("조회수 55555555"))
        self.assertFalse(has_speech_text("오마로오마로오마로오마로"))

    def test_only_the_gibberish_token_is_dropped(self):
        junk = "abcdefghijklmnopqrstuvwxy"  # 25 letters
        self.assertFalse(has_speech_text(junk))
        self.assertTrue(has_speech_text(f"hello {junk} everyone"))
        self.assertEqual(parse_sense_voice(f"<|en|>hello {junk} everyone"),
                         ("en", "hello everyone"))
        self.assertTrue(has_speech_text(junk[:24]))


class TestOrigin(unittest.TestCase):
    """Real handshakes on a free localhost port."""

    def connect(self, origin):
        """HTTP status of the refusal, or 101 when accepted."""
        async def run():
            async def handler(ws):
                await ws.wait_closed()

            async with websockets.serve(
                handler, "127.0.0.1", 0, origins=ALLOWED_ORIGINS,
                process_request=explain_rejected_origin,
            ) as server:
                port = server.sockets[0].getsockname()[1]
                try:
                    async with websockets.connect(
                            f"ws://127.0.0.1:{port}", origin=origin,
                            proxy=None):
                        return 101
                except websockets.exceptions.InvalidStatus as exc:
                    return exc.response.status_code

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            status = asyncio.run(run())
        return status, out.getvalue()

    def test_extension_accepted(self):
        self.assertEqual(self.connect("chrome-extension://" + "a" * 32),
                         (101, ""))

    def test_web_page_and_missing_origin_rejected_with_reason(self):
        for origin in ("https://evil.example", None,
                       "https://evil.example/chrome-extension://" + "a" * 32):
            status, log = self.connect(origin)
            self.assertEqual(status, 403)
            self.assertIn("only the Chrome extension may connect", log)


class TestStartAndStop(unittest.TestCase):
    """server.main() with the models replaced by mocks."""

    def run_main(self, port):
        with mock.patch.object(sys, "argv", ["server.py", "--port", str(port)]), \
                mock.patch.object(server, "lower_priority"), \
                mock.patch.object(server, "Recognizer") as recognizer, \
                mock.patch("accurate.AccurateStage") as stage, \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises((SystemExit, OSError)) as stopped:
                asyncio.run(server.main())
        return stopped.exception, recognizer, stage.return_value

    def test_second_backend_stops_before_loading_models(self):
        with socket.socket() as taken:
            taken.bind(("127.0.0.1", 0))
            taken.listen()
            port = taken.getsockname()[1]
            error, recognizer, _ = self.run_main(port)
        self.assertIsInstance(error, SystemExit)
        self.assertIn(f"port {port} is already in use", str(error))
        recognizer.assert_not_called()

    def test_models_are_closed_when_the_server_cannot_start(self):
        with mock.patch.object(websockets, "serve", side_effect=OSError("x")):
            _, recognizer, stage = self.run_main(0)
        recognizer.assert_called_once()
        stage.close.assert_called_once_with()

    def test_speaker_labels_only_on_request(self):
        for value, loaded in (("", 0), ("off", 0), ("on", 1), (" ON ", 1)):
            with mock.patch.dict(os.environ, {"WLT_SPEAKERS": value}), \
                    mock.patch.object(server, "load_embedder",
                                      return_value=None) as load, \
                    mock.patch.object(websockets, "serve",
                                      side_effect=OSError("x")):
                self.run_main(0)
            self.assertEqual(load.call_count, loaded, value)

    def test_reserved_port_is_used_but_not_open_yet(self):
        async def run():
            sock = server.reserve_port(0)
            address = sock.getsockname()
            with self.assertRaises(OSError):
                socket.create_connection(address, timeout=3)

            async def handler(ws):
                await ws.send("hello")

            async with websockets.serve(handler, sock=sock):
                async with websockets.connect(f"ws://127.0.0.1:{address[1]}",
                                              proxy=None) as ws:
                    return await ws.recv()

        self.assertEqual(asyncio.run(run()), "hello")


class TestCorrectionMessage(unittest.TestCase):
    """The corrected language reaches the learning log and the browser."""

    def run_client(self, learn, newly=(), debug_text=False):
        class FakeSocket:
            def __init__(self):
                self.sent = []

            async def send(self, data):
                self.sent.append(json.loads(data))

            async def __aiter__(self):
                audio = np.concatenate([silence(0.3), tone(1.0), silence(0.8)])
                yield (audio * 32767).astype(np.int16).tobytes()
                for _ in range(200):  # let the worker finish
                    if any(m["type"] == "corrected" for m in self.sent):
                        break
                    await asyncio.sleep(0.01)

        accurate = mock.Mock(enabled=True, cache_version="v1")
        accurate.process.return_value = (
            "Thank you", "謝謝", 1, 2, "en", learn)
        recognizer = mock.Mock()
        recognizer.transcribe.return_value = ("ko", "땡큐")
        ws = FakeSocket()
        with ThreadPoolExecutor(1) as first, ThreadPoolExecutor(1) as second, \
                mock.patch.dict(os.environ, {"WLT_LANG": "auto"}), \
                mock.patch.object(server.learning, "record",
                                  return_value=list(newly)) as record, \
                contextlib.redirect_stdout(io.StringIO()) as log:
            asyncio.run(server.handle_client(
                ws, recognizer, first, debug_text, accurate, second, first))
        self.log = log.getvalue()
        corrected = [m for m in ws.sent if m["type"] == "corrected"]
        return corrected, record

    def test_language_and_version_used(self):
        corrected, record = self.run_client(learn=True)
        self.assertEqual([m["lang"] for m in corrected], ["en"])
        record.assert_called_once_with("en", "땡큐", "Thank you", "謝謝", "v1")

    def test_nothing_recorded_when_not_learning(self):
        corrected, record = self.run_client(learn=False)
        self.assertEqual(len(corrected), 1)
        record.assert_not_called()

    def test_what_was_said_is_only_printed_with_debug_text(self):
        for debug_text in (False, True):
            with mock.patch.object(server.learning, "TERMS_IN_PROMPT", True):
                self.run_client(True, ["춘식이"], debug_text)
            self.assertIn("[learning] 1 new ASR terms learned", self.log)
            for said in ("춘식이", "땡큐", "Thank you", "謝謝"):
                self.assertEqual(said in self.log, debug_text, said)


class TestPipeline(unittest.TestCase):
    """Several sentences through handle_client: merging, context, drops.
    With WLT_LANG=auto unless a test says otherwise: then the draft comes
    first and is what the fake correction works with."""

    def run_session(self, heard, pause=1.2, corrected=1, process=None,
                    on_send=None, extra=(), stage=True, seconds=1.0,
                    speakers=None, speaker_delay=0, labels=True,
                    lang="auto", check=None):
        """heard: what the recognizer returns per sentence. Runs until
        `corrected` corrections arrived. stage=False: no correction stage.
        seconds: length of each sentence.
        lang: WLT_LANG. check: stands in for accurate.check_language().
        speakers: who says each segment, "AB" when it is cut in two; heard
        then has the whole segment and both halves.
        labels=False: fewer than two of them have a name so far.
        Returns (sent, process calls, log)."""
        sent = []

        class FakeTracker:
            on = True

            def __init__(self, _embed):
                self.script = iter(speakers)

            def analyze(self, seg):
                time.sleep(speaker_delay)
                who = next(self.script)
                return [(part, name, self.label(name)) for part, name
                        in zip(np.array_split(seg, len(who)), who)]

            def label(self, who):
                return who if labels else ""

        class FakeSocket:
            async def send(self, data):
                sent.append(json.loads(data))
                if on_send:
                    on_send(sent)

            async def __aiter__(self):
                parts = [silence(0.3)]
                for _ in speakers or heard:
                    parts += [tone(seconds), silence(pause)]
                yield (np.concatenate(parts) * 32767).astype(np.int16).tobytes()
                for message in extra:
                    yield json.dumps(message)
                for _ in range(300):
                    if sum(m["type"] == "corrected" for m in sent) >= corrected:
                        break
                    await asyncio.sleep(0.01)

        accurate = mock.Mock(enabled=True, cache_version="v1")
        accurate.process.side_effect = process or (
            lambda seg, lang, draft, context, **_:
            (draft, f"譯:{draft}", 1, 1, lang, False))
        accurate.check_language.side_effect = check
        replies = iter(heard)

        def transcribe(_seg):
            time.sleep(0.03)  # an instant correction finishes meanwhile
            reply = next(replies)
            if isinstance(reply, Exception):
                raise reply
            return reply

        recognizer = mock.Mock(transcribe=transcribe)
        drops.summary("")
        out = io.StringIO()
        with ThreadPoolExecutor(1) as first, ThreadPoolExecutor(1) as second, \
                mock.patch.object(server, "CountingTracker", FakeTracker), \
                mock.patch.dict(os.environ, {"WLT_LANG": lang}), \
                contextlib.redirect_stdout(out):
            asyncio.run(server.handle_client(
                FakeSocket(), recognizer, first, False,
                accurate if stage else None, second, first, speakers))
        return sent, accurate.process.call_args_list, out.getvalue()

    @staticmethod
    def seqs(sent, kind):
        return [m["seq"] for m in sent if m["type"] == kind]

    def test_fragment_is_corrected_alone_and_again_with_the_next(self):
        sent, calls, log = self.run_session(
            [("ko", "제가 어제 했으니까."), ("ko", "괜찮아요.")],
            pause=0.8, corrected=2)
        self.assertEqual([c.args[2] for c in calls],
                         ["제가 어제 했으니까.", "제가 어제 했으니까 괜찮아요."])
        self.assertGreater(len(calls[1].args[0]), 1.5 * len(calls[0].args[0]))
        # The first part is in the sentence itself, not also in its context.
        self.assertEqual(calls[1].args[3], [])
        self.assertEqual(self.seqs(sent, "transcript"), [1, 2])
        self.assertEqual(self.seqs(sent, "corrected"), [1, 2])
        self.assertIn("[merge] seq 1+2", log)

    def test_no_merge_after_a_long_pause_or_a_finished_sentence(self):
        for first, pause in (("제가 어제 했으니까.", 1.2), ("안녕하세요.", 0.8)):
            _, calls, _ = self.run_session(
                [("ko", first), ("ko", "괜찮아요.")], pause=pause, corrected=2)
            self.assertEqual(calls[1].args[2], "괜찮아요.")
            self.assertEqual(calls[1].args[3], [("ko", first, f"譯:{first}")])

    def test_context_is_three_sentences_and_cleared_on_language_change(self):
        heard = [("ko", f"문장 {c}이에요.") for c in "가나다라마"]
        heard += [("en", "Hello there."), ("ko", "다시 왔어요.")]
        _, calls, _ = self.run_session(heard, corrected=7)
        contexts = [[entry[1] for entry in c.args[3]] for c in calls]
        self.assertEqual(contexts[4], [h[1] for h in heard[1:4]])
        self.assertEqual(len(contexts[5]), 3)   # trim_context() skips these
        self.assertEqual(contexts[6], ["Hello there."])

    def test_context_has_the_last_two_sentences_of_anybody(self):
        heard = [("ko", f"문장 {c}이에요.") for c in "가나다라"]
        sent, calls, _ = self.run_session(heard, corrected=4,
                                          speakers=["A", "B", "A", "?"])
        said = [("ko", text, f"譯:{text}") for _lang, text in heard]
        self.assertEqual([c.args[3] for c in calls],
                         [[], said[:1], said[:2], said[1:3]])
        for kind in ("transcript", "corrected"):
            self.assertEqual([m["speaker"] for m in sent if m["type"] == kind],
                             ["A", "B", "A", "?"])

    def test_one_named_speaker_keeps_the_context_of_doubtful_sentences(self):
        heard = [("ko", f"문장 {c}이에요.") for c in "가나다라마"]
        sent, calls, _ = self.run_session(
            heard, corrected=5, speakers=list("A?A??"), labels=False)
        said = [("ko", text, f"譯:{text}") for _lang, text in heard]
        self.assertEqual([c.args[3] for c in calls],
                         [[], said[:1], said[:2], said[:3], said[1:4]])
        self.assertEqual([m for m in sent if "speaker" in m], [])

    def test_context_for_a_doubtful_voice(self):
        history = [(1, "A", "ko", "가", "甲"), (2, server.UNSURE, "ko", "나", "乙")]
        for who in ("A", server.UNSURE):
            self.assertEqual(server.context_for(history, who, alone=True),
                             [("ko", "가", "甲"), ("ko", "나", "乙")])
            self.assertEqual(server.context_for([], who, alone=True), [])
            self.assertEqual(server.context_for(history, who),
                             [("ko", "가", "甲"), ("ko", "나", "乙")])
        # Older ones only from the same speaker, and only one of them.
        history = [(i, who, "ko", str(i), "")
                   for i, who in enumerate("ABABBC", 1)]
        for who, want in (("A", "356"), ("B", "456"), ("C", "56"),
                          (server.UNSURE, "56"), (server.MANY, "56")):
            self.assertEqual("".join(entry[1] for entry in
                                     server.context_for(history, who)), want)

    def test_without_speaker_labels_the_messages_are_as_before(self):
        sent, _, _ = self.run_session([("ko", "안녕하세요.")])
        self.assertEqual([m["type"] for m in sent if "speaker" in m], [])

    def test_two_speakers_are_never_merged_into_one_sentence(self):
        heard = [("ko", "제가 어제 했으니까."), ("ko", "괜찮아요.")]
        for who, merged in (("AB", False), ("A+", False), ("AA", True),
                            ("A?", True)):
            _, calls, log = self.run_session(
                heard, pause=0.8, corrected=2, speakers=list(who))
            self.assertEqual("[merge]" in log, merged, who)
            self.assertEqual(calls[1].args[2] == "괜찮아요.", not merged, who)

    def test_segment_with_two_speakers_becomes_two_sentences(self):
        sent, calls, log = self.run_session(
            [("ko", "섞인 문장이에요."), ("ko", "제가 어제 했으니까."),
             ("ko", "괜찮아요.")], seconds=2.5, corrected=2, speakers=["AB"])
        self.assertEqual(
            [(m["seq"], m["speaker"], m["text"]) for m in sent
             if m["type"] == "transcript"],
            [(1, "A", "제가 어제 했으니까."), (2, "B", "괜찮아요.")])
        self.assertEqual([c.args[2] for c in calls],
                         ["제가 어제 했으니까.", "괜찮아요."])
        self.assertEqual(calls[1].args[3], [
            ("ko", "제가 어제 했으니까.", "譯:제가 어제 했으니까.")])
        self.assertIn("corrected 2/2 segments", log)

    def test_draft_does_not_wait_long_for_the_speaker(self):
        with mock.patch.object(server, "SPEAKER_WAIT_S", 0.01):
            sent, _, log = self.run_session(
                [("ko", "안녕하세요.")], speakers=["A"], speaker_delay=0.3)
        self.assertEqual({m["speaker"] for m in sent}, {"?"})
        self.assertIn("speaker_late 1", log)

    def test_several_people_at_once_are_translated_but_not_learned(self):
        with mock.patch.object(server.learning, "record",
                               return_value=[]) as record:
            sent, _, _ = self.run_session(
                [("ko", "문장 가이에요."), ("ko", "문장 나이에요.")],
                corrected=2, speakers=["+", "A"],
                process=lambda seg, lang, draft, context, **_:
                (draft, "譯", 1, 1, lang, True))
        self.assertEqual(self.seqs(sent, "corrected"), [1, 2])
        self.assertEqual([c.args[1] for c in record.call_args_list],
                         ["문장 나이에요."])

    def slow_first_correction(self, texts, corrected, pause=1.2):
        """The first correction is only done once all drafts are out.
        Returns (sent, process calls, log)."""
        release = threading.Event()

        def slow(seg, lang, draft, context, **_):
            release.wait(5)
            return draft, "譯", 1, 1, lang, False

        def on_send(sent):
            if len(self.seqs(sent, "transcript")) == len(texts):
                release.set()

        sent, calls, log = self.run_session(
            [("ko", text) for text in texts], process=slow, on_send=on_send,
            corrected=corrected, pause=pause)
        self.assertEqual(self.seqs(sent, "transcript"),
                         list(range(1, len(texts) + 1)))
        self.assertIn("[summary end of session]", log)
        return sent, calls, log

    FIVE = ["하나예요.", "둘이에요.", "셋이에요.", "넷이에요.", "다섯이에요."]

    def test_three_sentences_can_wait_for_their_correction(self):
        sent, _, log = self.slow_first_correction(self.FIVE[:4], corrected=4)
        self.assertEqual(self.seqs(sent, "corrected"), [1, 2, 3, 4])
        self.assertNotIn("correction_queue_full", log)
        self.assertNotIn("correction_stale", log)

    def test_the_oldest_waiting_one_goes_when_there_are_more(self):
        sent, _, log = self.slow_first_correction(self.FIVE, corrected=4)
        self.assertEqual(self.seqs(sent, "corrected"), [1, 3, 4, 5])
        self.assertIn("reason=correction_queue_full (seq 2", log)

    def test_too_late_is_dropped_except_for_the_newest_sentence(self):
        with mock.patch.object(server, "CORRECTION_STALE_MS", -1):
            sent, calls, log = self.slow_first_correction(
                self.FIVE, corrected=1)
        self.assertEqual(self.seqs(sent, "corrected"), [5])
        self.assertIn("reason=correction_stale (seq 1", log)
        # Those that got too late while waiting did not cost GPU time.
        self.assertEqual([c.args[2] for c in calls],
                         [self.FIVE[0], self.FIVE[4]])

    def test_waiting_fragment_is_only_corrected_with_the_next(self):
        sent, calls, log = self.slow_first_correction(
            ["안녕하세요.", "제가 어제 했으니까.", "괜찮아요."], corrected=2,
            pause=0.8)
        self.assertEqual([c.args[2] for c in calls],
                         ["안녕하세요.", "제가 어제 했으니까 괜찮아요."])
        self.assertEqual([(m["seq"], m.get("covers")) for m in sent
                          if m["type"] == "corrected"], [(1, None), (3, 2)])
        self.assertIn("merged_skipped 1", log)
        self.assertNotIn("[drop]", log)

    def test_drafts_are_only_translated_on_request_or_without_correction(self):
        for on, stage, want in ((False, True, False), (True, True, None),
                                (False, False, None)):
            with mock.patch.object(server, "DRAFT_TRANSLATE", on):
                sent, _, log = self.run_session(
                    [("ko", "안녕하세요.")], stage=stage, corrected=int(stage))
            self.assertEqual([m.get("translate") for m in sent
                              if m["type"] == "transcript"], [want])
            self.assertEqual("drafts_source_only 1" in log, want is False)
            self.assertIn("draft translation "
                          + ("off" if want is False else "on"), log)

    def test_every_lost_draft_is_logged_without_its_text(self):
        sent, _, log = self.run_session(
            [("ko", "。"), ("zh", "拿击击击击击击"), RuntimeError("bad audio"),
             ("zh", "我们开始了")],
            extra=[{"type": "drop", "reason": "ui_never_shown"}])
        # The session survives all of them, and Chinese is Traditional. It
        # is only shown once the correction has confirmed it.
        self.assertEqual([(m["type"], m["text"]) for m in sent],
                         [("corrected", "我們開始了")])
        for reason in ("draft_no_text", "draft_repeat", "draft_error",
                       "draft_suspect", "ui_never_shown"):
            self.assertIn(f"[drop] reason={reason}", log)
        self.assertNotIn("击", log)
        self.assertNotIn("我們", log)

    def test_suspect_draft_waits_for_its_correction(self):
        for lang, text in (("zh", "去christma今有"), ("yue", "啊原嚟咩"),
                           ("en", "Elfader, der elfader"),
                           ("ko", "자료 아려 야 맞아")):
            sent, calls, log = self.run_session(
                [(lang, text), ("ko", "안녕하세요.")], corrected=2)
            self.assertEqual(self.seqs(sent, "transcript"), [2], text)
            self.assertEqual(self.seqs(sent, "corrected"), [1, 2], text)
            self.assertEqual(calls[0].args[2], text)
            self.assertIn("reason=draft_suspect", log)
            self.assertNotIn(text, log)

    def test_interjection_is_sent_right_away(self):
        sent, _, log = self.run_session([("yue", "啊")])
        self.assertEqual(self.seqs(sent, "transcript"), [1])
        self.assertNotIn("draft_suspect", log)

    def test_unclear_sentence_stays_out_of_the_context(self):
        def process(seg, lang, draft, context, **_):
            if lang == "yue":
                return "", server.UNCLEAR, 1, 0, lang, False
            return draft, "譯", 1, 1, lang, False

        sent, calls, _ = self.run_session(
            [("ko", "안녕하세요."), ("yue", "啊原嚟咩"), ("ko", "괜찮아요.")],
            corrected=3, process=process)
        self.assertEqual(calls[2].args[3], [("ko", "안녕하세요.", "譯")])
        unclear = [m for m in sent if m["seq"] == 2]
        self.assertEqual([(m["type"], m["text"], m["translated"],
                           m["translation_failed"]) for m in unclear],
                         [("corrected", "", "［聽不清］", False)])

    def test_suspect_draft_pushed_out_of_the_queue_is_logged_as_lost(self):
        release = threading.Event()

        def slow(seg, lang, draft, context, **_):
            release.wait(5)
            return draft, "譯", 1, 1, lang, False

        def on_send(sent):
            if len(self.seqs(sent, "transcript")) == 4:
                release.set()

        heard = [("ko", text) for text in self.FIVE]
        heard[1] = ("zh", "去christma今有")
        _, _, log = self.run_session(heard, process=slow, on_send=on_send)
        self.assertIn("reason=suspect_lost (seq 2", log)
        self.assertNotIn("correction_queue_full", log)

    def test_without_correction_only_hopeless_drafts_are_dropped(self):
        sent, _, log = self.run_session(
            [("yue", "啊原嚟咩"), ("zh", "我们开始了")], corrected=0, stage=False)
        self.assertEqual([(m["type"], m["text"]) for m in sent],
                         [("transcript", "我們開始了")])
        self.assertIn("reason=draft_suspect (cantonese, no correction", log)

    @staticmethod
    def short_process(seg, lang, draft, context, **_):
        """Everything is fine except for garbled Cantonese."""
        if lang == "yue":
            return "", server.UNCLEAR, 1, 1, lang, False
        return draft, "譯", 1, 1, lang, False

    def test_short_answer_is_shown_once_corrected_and_garbled_never(self):
        sent, _, log = self.run_session(
            [("yue", "啊原嚟咩"), ("ko", "네")], seconds=0.2,
            process=self.short_process)
        self.assertEqual([(m["type"], m["text"]) for m in sent],
                         [("corrected", "네")])
        self.assertIn("reason=short_unclear (seq 1)", log)
        self.assertIn("missed at most 1/2 (50%)", log)

    def test_short_answer_without_correction_stage_is_shown(self):
        sent, _, _ = self.run_session([("ko", "네")], corrected=0,
                                      stage=False, seconds=0.2)
        self.assertEqual(self.seqs(sent, "transcript"), [1])

    def test_short_answer_does_not_push_out_a_waiting_sentence(self):
        def slow(*args, **_):
            time.sleep(0.3)
            return self.short_process(*args)

        sent, _, log = self.run_session(
            [("ko", text) for text in ("네", "응", "어", "네", "응")],
            seconds=0.2, process=slow, corrected=4)
        self.assertEqual(self.seqs(sent, "corrected"), [1, 2, 3, 4])
        self.assertIn("reason=suspect_lost (seq 5, short", log)

    def test_estimates_in_the_last_summary(self):
        drops.summary("", total=True)
        _, _, log = self.run_session([("ko", "안녕하세요."), ("ko", "。")])
        last = log.splitlines()[-1]
        self.assertIn("first draft median", last)
        for part in ("estimate", "whole session"):
            self.assertIn(f"{part}: corrected 1/2 segments, "
                          "missed at most 1/2 (50%)", last)

    def test_no_partial_drafts_by_default(self):
        class FakeSocket:
            send = mock.AsyncMock()

            async def __aiter__(self):
                yield (tone(2.0) * 32767).astype(np.int16).tobytes()
                await asyncio.sleep(0.1)

        for on in (False, True):
            recognizer = mock.Mock()
            recognizer.transcribe.return_value = ("ko", "안녕하세요")
            with ThreadPoolExecutor(1) as executor, \
                    mock.patch.object(server, "PARTIALS", on), \
                    contextlib.redirect_stdout(io.StringIO()) as log:
                asyncio.run(server.handle_client(
                    FakeSocket(), recognizer, executor, False))
            self.assertEqual(recognizer.transcribe.called, on)
            self.assertEqual("partials_sent 1" in log.getvalue(), on)

    @mock.patch.object(server, "PARTIALS", True)
    def test_empty_partial_is_tried_again_soon(self):
        """No text at 0.7 s of speech, a draft well before 1.7 s."""
        sent = []

        class FakeSocket:
            async def send(self, data):
                sent.append(json.loads(data))

            async def __aiter__(self):
                yield (tone(0.7) * 32767).astype(np.int16).tobytes()
                for _ in range(8):
                    await asyncio.sleep(0.1)
                    yield (tone(0.1) * 32767).astype(np.int16).tobytes()
                await asyncio.sleep(0.05)

        recognizer = mock.Mock()
        recognizer.transcribe.side_effect = [("ko", "。")] + [
            ("ko", "안녕하세요")] * 3
        with ThreadPoolExecutor(1) as executor, \
                contextlib.redirect_stdout(io.StringIO()):
            asyncio.run(server.handle_client(
                FakeSocket(), recognizer, executor, False))
        self.assertIn("partial", [m["type"] for m in sent])

    @mock.patch.object(server, "PARTIALS", True)
    def test_suspect_partial_is_not_shown(self):
        sent = []

        class FakeSocket:
            async def send(self, data):
                sent.append(json.loads(data))

            async def __aiter__(self):
                audio = np.concatenate([silence(0.2), tone(2.0)])
                yield (audio * 32767).astype(np.int16).tobytes()
                await asyncio.sleep(0.1)

        for heard, count in ((("yue", "啊原嚟咩"), 0), (("ko", "안녕하세요"), 1)):
            sent.clear()
            recognizer = mock.Mock()
            recognizer.transcribe.return_value = heard
            with ThreadPoolExecutor(1) as executor, \
                    contextlib.redirect_stdout(io.StringIO()):
                asyncio.run(server.handle_client(
                    FakeSocket(), recognizer, executor, False))
            recognizer.transcribe.assert_called()
            self.assertEqual(sum(m["type"] == "partial" for m in sent), count)

    def japanese_after_korean(self, answer, corrected):
        """The 8th of 9 sentences has a Japanese draft, the rest is Korean.
        answer: (text, translated, lang) of its correction."""
        def process(seg, lang, draft, context, session, **_):
            if lang == "ja":
                text, translated, lang = answer
                return text, translated, 1, 1, lang, False
            session.add(lang)
            return draft, "譯", 1, 1, lang, False

        heard = [("ko", f"문장 {c}이에요.") for c in "가나다라마바사"]
        heard += [("ja", "オンジン・カズハ・ウンチェ"), ("ko", "괜찮아요.")]
        sent, _, log = self.run_session(heard, process=process,
                                        corrected=corrected)
        self.assertNotIn(8, self.seqs(sent, "transcript"))
        self.assertIn("ja_drafts 1", log)
        self.assertIn("ja_held 1", log)
        return [m["text"] for m in sent if m["seq"] == 8], log

    def test_japanese_draft_in_a_korean_broadcast_waits(self):
        shown, log = self.japanese_after_korean(
            ("윤진 카즈하 은채", "譯", "ko"), corrected=9)
        self.assertEqual(shown, ["윤진 카즈하 은채"])
        self.assertNotIn("suspect_lost", log)

    def test_hidden_japanese_draft_leaves_no_subtitle(self):
        shown, log = self.japanese_after_korean(
            ("", server.UNCLEAR, "ja"), corrected=8)
        self.assertEqual(shown, [])
        self.assertIn("reason=suspect_lost (seq 8", log)

    def test_japanese_draft_is_shown_when_korean_is_not_usual(self):
        sent, calls, log = self.run_session([("ja", "楽しかったです。")])
        self.assertEqual(self.seqs(sent, "transcript"), [1])
        self.assertIn("ja_drafts 1", log)
        self.assertNotIn("ja_held", log)
        self.assertEqual(calls[0].kwargs["spoken_ms"], 1000)

    def test_merged_sentence_has_the_speech_of_both_parts(self):
        _, calls, _ = self.run_session(
            [("ko", "제가 어제 했으니까."), ("ko", "괜찮아요.")],
            pause=0.8, corrected=2)
        self.assertEqual([c.kwargs["spoken_ms"] for c in calls], [1000, 2000])

    # --- locked language: Whisper decides, nothing waits for the draft ---
    @staticmethod
    def whisper_says(text, translated="譯"):
        return lambda seg, lang, draft, context, **_: (
            text, translated, 1, 1, lang, False)

    def test_whisper_does_not_wait_for_the_draft(self):
        drafts = []

        def process(seg, lang, draft, context, late_draft, **_):
            drafts.append((lang, draft, late_draft()))
            return "안녕하세요", "你好", 1, 1, lang, False

        sent, _, _ = self.run_session([("ko", "안녕하새요.")], process=process,
                                      lang="")
        # Queued without it, though it can be asked for when Whisper fails.
        self.assertEqual(drafts, [("ko", "", "안녕하새요.")])
        self.assertEqual({(m["type"], m["seq"], m["text"]) for m in sent},
                         {("transcript", 1, "안녕하새요."),
                          ("corrected", 1, "안녕하세요")})
        self.assertEqual([m["translate"] for m in sent
                          if m["type"] == "transcript"], [False])

    def test_japanese_drafts_do_not_change_the_locked_language(self):
        sent, calls, log = self.run_session(
            [("ja", "楽しかったです。")] * 4, corrected=4, seconds=2.0,
            process=self.whisper_says("즐거웠어요"), lang="",
            check=lambda seg, session: session.checked("ko"))
        self.assertEqual([c.args[1] for c in calls], ["ko"] * 4)
        self.assertEqual([(m["type"], m["text"]) for m in sent],
                         [("corrected", "즐거웠어요")] * 4)
        self.assertIn("lang_locked ko, lang_switches 0", log)

    def test_two_long_japanese_sentences_change_the_next_one(self):
        _, calls, log = self.run_session(
            [("ja", "楽しかったです。")] * 3, corrected=3, seconds=2.0,
            process=self.whisper_says("즐거웠어요"), lang="",
            check=lambda seg, session: session.checked("ja"))
        self.assertEqual([c.args[1] for c in calls], ["ko", "ko", "ja"])
        self.assertIn("lang_locked ja, lang_switches 1", log)

    def test_a_language_set_by_hand_is_never_checked(self):
        for lang in ("ko", "ja", "en"):
            check = mock.Mock()
            _, calls, log = self.run_session(
                [("ko", "안녕하세요.")] * 2, corrected=2, seconds=2.0,
                process=self.whisper_says("x"), lang=lang, check=check)
            self.assertEqual([c.args[1] for c in calls], [lang] * 2)
            check.assert_not_called()
            self.assertIn(f"lang_locked {lang}, lang_switches 0", log)

    def test_short_sentences_are_merged(self):
        sent, calls, log = self.run_session(
            [("ko", "네."), ("ko", "맞아요.")], pause=0.8, seconds=0.6,
            corrected=2, process=self.whisper_says("네 맞아요"), lang="")
        self.assertEqual([(m["seq"], m.get("covers")) for m in sent
                          if m["type"] == "corrected"], [(1, None), (2, 1)])
        self.assertEqual([c.kwargs["spoken_ms"] for c in calls], [600, 1200])
        self.assertIn("[merge] seq 1+2", log)

    def test_what_can_be_merged(self):
        def merge(gap_ms=800, first=4000, second=4000, ms=(5000, 5000),
                  text="안녕하세요.", lang="ko"):
            head = {"lang": "ko", "who": "", "end": 100, "ms": ms[0],
                    "spoken_ms": first, "text": text}
            start = 100 + gap_ms // 20
            return server.can_merge(head, lang, (start, start + 50, 50),
                                    ms[1], second)

        self.assertFalse(merge())  # two complete sentences
        self.assertTrue(merge(second=400))  # a short one joins the one before
        self.assertTrue(merge(first=400))   # or the one after
        self.assertTrue(merge(text="제가 어제 했으니까"))
        self.assertFalse(merge(second=400, gap_ms=1200))
        self.assertFalse(merge(second=400, ms=(11000, 1500)))
        self.assertFalse(merge(second=400, lang="ja"))

    def test_short_sentence_is_shown_whatever_the_draft_says(self):
        for draft in (("ko", "그"), ("yue", "啊原嚟咩"), ("ko", "。"),
                      RuntimeError("bad audio")):
            sent, _, log = self.run_session(
                [draft], seconds=0.2, process=self.whisper_says("네", "是"),
                lang="")
            self.assertEqual([(m["type"], m["text"], m["translated"])
                              for m in sent], [("corrected", "네", "是")])
            self.assertNotIn("[drop]", log)

    def test_short_sentence_is_hidden_only_when_garbled(self):
        for text, shown in (("去christma今有", False), ("", False),
                            ("오마로", True)):
            replies = iter([(text, server.UNCLEAR), ("네", "是")])
            sent, _, log = self.run_session(
                [("ko", "그"), ("ko", "네")], seconds=0.2, lang="",
                corrected=1 + shown,
                process=lambda seg, lang, draft, context, replies=replies, **_:
                (*next(replies), 1, 1, lang, False))
            self.assertEqual([m["text"] for m in sent],
                             [text] * shown + ["네"], text)
            self.assertEqual("reason=short_unclear (seq 1)" in log, not shown,
                             text)

    def test_nothing_heard_is_no_subtitle(self):
        replies = iter([("", ""), ("안녕하세요", "你好")])
        sent, _, log = self.run_session(
            [("ko", "그건.")] * 2, lang="",
            process=lambda seg, lang, draft, context, **_:
            (*next(replies), 1, 1, lang, False))
        self.assertEqual(self.seqs(sent, "corrected"), [2])
        self.assertIn("reason=suspect_lost (seq 1, no words heard", log)

    def test_made_up_url_is_counted_and_still_sent(self):
        """How it is, not how it should be. With the real correction stage,
        so a guard in accurate.py or in server.py is noticed. Then change
        the scenario url-hallucination in tools/replay and the README, too."""
        for heard, answer, shown in (
                # Untranslated, so an echo: the browser shows the source.
                ("www.example.com", "www.example.com", ""),
                ("자세한 내용은 www.example.com", "詳情請見 www.example.com",
                 "詳情請見 www.example.com")):
            stage = AccurateStage.__new__(AccurateStage)  # loads no models
            stage.qwen, stage._slow_corrections = None, 0
            stage.whisper = mock.Mock(_proc=None)
            stage.whisper.transcribe.return_value = heard
            stage.translator = mock.Mock(
                _proc=None, model_name="fake.gguf", tokens_per_second=None)
            stage.translator.translate.return_value = answer
            with mock.patch.object(server.learning, "lookup_phrase",
                                   return_value=None), \
                    mock.patch.object(server.learning, "record") as record:
                sent, _, log = self.run_session(
                    [("ko", "그건.")], lang="", process=stage.process)
            self.assertEqual(
                [(m["text"], m["translated"], m["translation_failed"])
                 for m in sent if m["type"] == "corrected"],
                [(heard, shown, not shown)])
            self.assertIn("whisper_url 1", log)
            self.assertNotIn("suspect_lost", log)
            record.assert_not_called()

    def test_summary_has_the_segment_length(self):
        _, _, log = self.run_session([("ko", "안녕하세요.")])
        # 1 s of speech, 0.28 s before it and 0.66 s after it.
        self.assertRegex(log.splitlines()[-1],
                         r"segments average 1\.9 s \(whole session\) \| "
                         "lang_locked auto, lang_switches 0$")

    def test_failed_translation_is_marked(self):
        sent, _, _ = self.run_session(
            [("ja", "ケーキです。")],
            process=lambda seg, lang, draft, context, **_:
            (draft, "", 1, 1, lang, False))
        message = sent[-1]
        self.assertEqual((message["type"], message["text"], message["translated"],
                          message["translation_failed"]),
                         ("corrected", "ケーキです。", "", True))


class TestSpeculative(unittest.TestCase):
    """Whisper starts in the pause, before the sentence is known to be over.
    The audio comes in pieces, so that there is a pause to start in."""

    EARLY = "먼저 들은 문장이에요"
    USUAL = "보통 들은 문장이에요"
    # One sentence up to 0.4 s of silence, and the silence that ends it.
    START = np.concatenate([silence(0.3), tone(1.0), silence(0.4)])
    END = silence(0.4)

    def run_session(self, *script, corrected=1, early=None, process=None,
                    lang=""):
        """script: audio, seconds to wait, or a condition (accurate, sent) to
        wait for. early: side effect of the early attempts. Returns
        (corrected messages, accurate, log)."""
        sent = []
        accurate = mock.Mock(enabled=True, cache_version="v1")
        accurate.transcribe_early.side_effect = early or (
            lambda _audio, _lang: self.EARLY)
        accurate.process.side_effect = process or self.usual
        accurate.check_language.side_effect = None

        async def wait_for(condition):
            for _ in range(500):
                if condition(accurate, sent):
                    return
                await asyncio.sleep(0.01)

        class FakeSocket:
            async def send(self, data):
                sent.append(json.loads(data))

            async def __aiter__(self):
                for step in script:
                    if callable(step):
                        await wait_for(step)
                    elif isinstance(step, float):
                        await asyncio.sleep(step)
                    else:
                        yield (step * 32767).astype(np.int16).tobytes()
                await wait_for(TestSpeculative.shown(corrected))

        recognizer = mock.Mock()
        recognizer.transcribe.return_value = ("ko", "초안이에요.")
        drops.summary("", total=True)
        out = io.StringIO()
        with ThreadPoolExecutor(1) as first, ThreadPoolExecutor(1) as second, \
                mock.patch.dict(os.environ, {"WLT_LANG": lang}), \
                contextlib.redirect_stdout(out):
            asyncio.run(server.handle_client(
                FakeSocket(), recognizer, first, False, accurate, second,
                first))
        return ([m for m in sent if m["type"] == "corrected"], accurate,
                out.getvalue())

    @classmethod
    def usual(cls, seg, lang, draft, context, early, **_):
        return early or cls.USUAL, "譯", 1, 1, lang, False

    @staticmethod
    def shown(count):
        return lambda _accurate, sent: sum(
            m["type"] == "corrected" for m in sent) >= count

    def counts(self, log, started, adopted, discarded):
        last = log.splitlines()[-1]
        for name, count in (("started", started), ("adopted", adopted),
                            ("discarded", discarded)):
            if count:
                self.assertIn(f"speculative_{name} {count}", last)
            else:
                self.assertNotIn(f"speculative_{name}", last)

    def test_early_answer_is_adopted(self):
        sent, accurate, log = self.run_session(self.START, self.END)
        self.assertEqual([(m["seq"], m["text"]) for m in sent],
                         [(1, self.EARLY)])
        audio, lang = accurate.transcribe_early.call_args.args
        self.assertEqual(lang, "ko")
        self.assertEqual(len(audio), len(accurate.process.call_args.args[0]))
        self.counts(log, 1, 1, 0)
        self.assertIn("speculative adopted 1/1 (100%)", log)
        self.assertRegex(log, r"\[corrected ko\] .* \(speculative\)")

    def test_sentence_waits_for_an_attempt_still_running(self):
        def slow(_audio, _lang):
            time.sleep(0.3)
            return self.EARLY

        sent, accurate, _ = self.run_session(self.START, self.END, early=slow)
        self.assertEqual([m["text"] for m in sent], [self.EARLY])
        accurate.process.assert_called_once()

    def test_speaking_again_discards_the_early_answer(self):
        # A soft last word is no speech for the VAD, but Whisper has to hear it.
        for more in (tone(1.0), tone(0.2, TestSegmenter.SOFT)):
            sent, accurate, log = self.run_session(
                self.START, np.concatenate([more, silence(0.8)]))
            self.assertEqual([(m["seq"], m["text"]) for m in sent],
                             [(1, self.USUAL)])
            self.assertGreater(len(accurate.process.call_args.args[0]),
                               len(self.START))
            self.counts(log, 1, 0, 1)

    def test_next_pause_gets_a_new_attempt(self):
        sent, accurate, log = self.run_session(
            self.START, 0.2, np.concatenate([tone(1.0), silence(0.4)]),
            self.END, early=["앞부분만 들은", self.EARLY])
        self.assertEqual([m["text"] for m in sent], [self.EARLY])
        self.assertEqual(accurate.transcribe_early.call_count, 2)
        self.counts(log, 2, 1, 1)

    def test_merged_sentence_is_heard_as_usual(self):
        short = np.concatenate([tone(0.6), silence(0.4)])
        sent, accurate, log = self.run_session(
            silence(0.3), short, self.END, self.shown(1), 0.2, short, self.END,
            corrected=2)
        self.assertEqual([(m["seq"], m.get("covers"), m["text"])
                          for m in sent],
                         [(1, None, self.EARLY), (2, 1, self.USUAL)])
        self.assertIsNone(accurate.process.call_args.kwargs["early"])
        self.counts(log, 2, 1, 1)

    def test_no_attempt_while_a_correction_is_running(self):
        release = threading.Event()

        def slow(*args, **options):
            release.wait(5)
            return self.usual(*args, **options)

        sent, accurate, log = self.run_session(
            np.concatenate([silence(0.3), tone(1.0), silence(0.8)]),
            lambda accurate, _sent: accurate.process.called,
            self.START, 0.1,
            lambda *_: release.set() or True,
            self.END, process=slow, corrected=2)
        accurate.transcribe_early.assert_not_called()
        self.assertEqual([(m["seq"], m["text"]) for m in sent],
                         [(1, self.USUAL), (2, self.USUAL)])
        self.counts(log, 0, 0, 0)

    def busy_until_the_pause(self, gap, seconds):
        """The first correction ends while the second sentence is in its
        pause; 40 ms of silence later that pause goes on to its end."""
        release = threading.Event()

        def slow(*args, **options):
            release.wait(5)
            return self.usual(*args, **options)

        return self.run_session(
            np.concatenate([silence(0.3), tone(1.0), silence(0.8)]),
            lambda accurate, _sent: accurate.process.called,
            np.concatenate([silence(gap - 0.8), tone(seconds), silence(0.4)]),
            0.1, lambda *_: release.set() or True, self.shown(1),
            silence(0.04), 0.1, self.END, process=slow, corrected=2)

    def test_attempt_is_made_up_for_when_the_gpu_gets_free(self):
        sent, accurate, log = self.busy_until_the_pause(gap=1.2, seconds=1.0)
        accurate.transcribe_early.assert_called_once()
        self.assertEqual([(m["seq"], m["text"]) for m in sent],
                         [(1, self.USUAL), (2, self.EARLY)])
        # The same audio as without an attempt, so nothing is missing.
        self.assertEqual(len(accurate.transcribe_early.call_args.args[0]),
                         len(accurate.process.call_args.args[0]))
        self.counts(log, 1, 1, 0)
        self.assertIn("speculative_postponed 1", log.splitlines()[-1])

    def test_late_attempt_never_holds_up_a_merged_sentence(self):
        sent, accurate, log = self.busy_until_the_pause(gap=0.9, seconds=0.6)
        accurate.transcribe_early.assert_not_called()
        self.assertEqual([(m["seq"], m.get("covers"), m["text"])
                          for m in sent],
                         [(1, None, self.USUAL), (2, 1, self.USUAL)])
        self.counts(log, 0, 0, 0)

    def test_failed_attempt_loses_nothing(self):
        for answer in (None, "", ".", RuntimeError("crashed")):
            sent, accurate, log = self.run_session(
                self.START, self.END, early=[answer])
            self.assertEqual([(m["seq"], m["text"]) for m in sent],
                             [(1, self.USUAL)], answer)
            self.assertIsNone(accurate.process.call_args.kwargs["early"])
            self.counts(log, 1, 0, 1)

    def test_two_failures_in_a_row_end_it(self):
        script = []
        for count in (1, 2, 3):
            script += [self.START, self.END, self.shown(count), 0.1]
        sent, accurate, log = self.run_session(
            *script, corrected=3, early=[None] * 3)
        self.assertEqual([m["seq"] for m in sent], [1, 2, 3])
        self.assertEqual(accurate.transcribe_early.call_count, 2)
        self.assertEqual(log.count("no more early starts"), 1)

    def test_switched_off(self):
        for value, off in (("off", True), (" OFF ", True), ("", False),
                           ("on", False)):
            with mock.patch.dict(os.environ, {"WLT_SPECULATIVE": value}):
                self.assertEqual(server.switched_off("WLT_SPECULATIVE"), off)
        with mock.patch.object(server, "SPECULATIVE", False):
            sent, accurate, log = self.run_session(self.START, self.END)
        accurate.transcribe_early.assert_not_called()
        self.assertEqual([m["text"] for m in sent], [self.USUAL])
        self.assertIn("speculative Whisper off", log)
        self.counts(log, 0, 0, 0)

    def test_not_used_when_the_draft_decides_the_language(self):
        sent, accurate, _ = self.run_session(self.START, self.END, lang="auto")
        accurate.transcribe_early.assert_not_called()
        self.assertEqual([m["text"] for m in sent], [self.USUAL])


if __name__ == "__main__":
    unittest.main()
