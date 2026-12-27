"""Unit tests for the accuracy stage (no models or GPU needed)."""
import contextlib
import io
import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
os.environ.setdefault("WLT_LEARNING_LOG",
                      str(Path(tempfile.mkdtemp()) / "learning.jsonl"))

import accurate  # noqa: E402
import drops  # noqa: E402
import learning  # noqa: E402
from accurate import (AccurateStage, HyTranslator, WhisperRecognizer,  # noqa: E402
                      build_plain_prompt, build_prompt, check_translation,
                      correction_problem, count_problems, guard_numbers,
                      heard_language, hy_model_candidates, is_echo, is_too_long,
                      strip_prompt_leak, strip_stray_number, trim_context,
                      whisper_device_info, whisper_prompt)
from glossary import (POST_REPLACE, PRE_REPLACE, apply_replacements,  # noqa: E402
                      glossary_terms)
from langguard import UNCLEAR  # noqa: E402

THREE_SECONDS = np.zeros(48000, dtype=np.float32)


class FakeWhisper:
    def __init__(self, *replies, delay=0):
        self.replies = list(replies)
        self.delay = delay
        self.closed = False
        self.asked = []  # (language, with prompt) of every call

    def transcribe(self, samples, lang_hint="", timeout=60, retries=True,
                   use_prompt=True):
        self.asked.append((lang_hint, use_prompt))
        time.sleep(self.delay)
        reply = self.replies.pop(0) if self.replies else ""
        if isinstance(reply, Exception):
            raise reply
        return reply

    def close(self):
        self.closed = True


class FakeTranslator:
    model_name = "fake.gguf"
    tokens_per_second = None

    def __init__(self, *replies, delay=0):
        self.replies = list(replies)
        self.delay = delay
        self.calls = 0
        self.asked = []  # (context, plain) of every call

    def translate(self, text, lang="", context=(), plain=False):
        self.calls += 1
        self.asked.append((list(context), plain))
        time.sleep(self.delay)
        reply = self.replies.pop(0) if self.replies else "譯文"
        if isinstance(reply, Exception):
            raise reply
        return reply


def make_stage(whisper=None, translator=None):
    stage = AccurateStage.__new__(AccurateStage)  # skip loading models
    stage.whisper, stage.qwen, stage.translator = whisper, None, translator
    stage._slow_corrections = 0
    return stage


def session_of(*langs):
    session = accurate.SessionLanguages()
    for lang in langs:
        session.add(lang)
    return session


class TestPrompt(unittest.TestCase):
    def test_prompt_without_context(self):
        p = build_prompt("안녕하세요")
        self.assertIn("台灣繁體中文", p)
        self.assertEqual(p, accurate.INSTRUCTION + "\n안녕하세요")

    def test_prompt_with_context_and_terms(self):
        p = build_prompt("그래서요", [("첫 문장", "第一句"), ("둘째 문장", "第二句")],
                         [("Chaewon", "采源")])
        self.assertEqual(
            p, "參考下面的翻譯：\nChaewon 翻譯成 采源\n\n첫 문장\n둘째 문장\n"
            + accurate.CONTEXT_INSTRUCTION + "\n그래서요")

    def test_nothing_in_the_prompt_invites_a_leak(self):
        context, terms = [("다", "丙丙")], [("Sakura", "Sakura")]
        for p in (build_prompt("가"), build_prompt("가", context),
                  build_prompt("가", (), terms),
                  build_prompt("가", context, terms),
                  build_plain_prompt("가", "ko")):
            # <source> makes HY-MT answer with <target>...</target>.
            self.assertNotRegex(p, "[<>＝]")
            self.assertNotRegex(p, "原文|譯文")
            self.assertNotIn("丙", p)  # could be copied unnoticed
            self.assertTrue(p.endswith("\n가"))
            self.assertLess(len(p), 120)

    def test_retry_really_asks_something_else(self):
        # At temperature 0 the same prompt would give the same answer.
        self.assertNotEqual(build_prompt("가"), build_plain_prompt("가", "ko"))

    def test_plain_prompt_names_the_language(self):
        p = build_plain_prompt("ケーキ", "ja")
        self.assertIn("日文", p)
        self.assertTrue(p.endswith("ケーキ"))

    def test_only_terms_in_the_sentence(self):
        prepared = apply_replacements("채원이랑 붐팔라 응원봉", PRE_REPLACE)
        self.assertEqual(sorted(glossary_terms(prepared)),
                         [("BOOMPALA", "BOOMPALA"), ("Chaewon", "采源")])
        self.assertEqual(glossary_terms("오늘 날씨 좋네요"), [])

    def test_context_same_language_and_budget(self):
        entries = [("ja", "前", "前"), ("ko", "가", "甲"), ("ko", "나", "乙")]
        self.assertEqual(trim_context(entries, "ko"),
                         [("가", "甲"), ("나", "乙")])
        self.assertEqual(trim_context(entries, "ja"), [])
        # The translations are not in the prompt, so they use no budget.
        for length, count in ((199, 2), (200, 1)):
            long = [("ko", "가" * length, "甲" * 500), ("ko", "나", "乙")]
            self.assertEqual(len(trim_context(long, "ko")), count)

    def test_glossary_roundtrip(self):
        prepared = apply_replacements("윤진이 퍼젝켓 보고 손민수 해요", PRE_REPLACE)
        self.assertIn("Yunjin", prepared)
        self.assertIn("毛毛外套", prepared)
        self.assertIn("bought the same item", prepared)
        self.assertEqual(
            apply_replacements("Yunjin穿了毛毛外套", POST_REPLACE), "允真穿了毛毛外套")

    def test_whisper_prompts(self):
        self.assertIn("붐팔라", whisper_prompt("ko"))
        self.assertIn("BOOMPALA", whisper_prompt("ja"))
        self.assertIn("BOOMPALA", whisper_prompt("en"))
        for lang, last in (("ko", "홍은채"), ("ja", "ウンチェ"), ("en", "Eunchae")):
            self.assertTrue(whisper_prompt(lang).endswith(last))
            self.assertLessEqual(
                accurate._estimate_tokens(whisper_prompt(lang)),
                accurate.PROMPT_MAX_TOKENS)
        for lang in ("zh", "yue", "auto", ""):
            self.assertEqual(whisper_prompt(lang), "")


class TestModelChoice(unittest.TestCase):
    def setUp(self):
        folder = Path(tempfile.mkdtemp())
        self.models = {"1.8b": folder / "small.gguf", "7b": folder / "big.gguf"}
        patcher = mock.patch.object(accurate, "HY_MODELS", self.models)
        patcher.start()
        self.addCleanup(patcher.stop)

    def names(self, choice):
        with mock.patch.dict(os.environ, {"WLT_HY_MODEL": choice}):
            return [p.name for p in hy_model_candidates()]

    def test_order(self):
        for path in self.models.values():
            path.touch()
        self.assertEqual(self.names(""), ["small.gguf", "big.gguf"])
        self.assertEqual(self.names("7b"), ["big.gguf", "small.gguf"])
        self.assertEqual(self.names("7B-force"), ["big.gguf", "small.gguf"])

    def test_only_existing_files(self):
        self.models["7b"].touch()
        self.assertEqual(self.names(""), ["big.gguf"])

    def test_falls_back_when_loading_fails(self):
        for path in self.models.values():
            path.touch()
        folder = Path(tempfile.mkdtemp())
        exe = "llama-server.exe" if os.name == "nt" else "llama-server"
        (folder / exe).touch()
        tried = []

        def start(_self, _exe, _args, model):
            tried.append(model.name)
            if model.name == "small.gguf":
                raise RuntimeError("truncated file")

        with mock.patch.object(accurate, "LLAMA_DIR", folder), \
                mock.patch.object(accurate.subprocess, "run",
                                  side_effect=OSError), \
                mock.patch.object(HyTranslator, "_start", start), \
                mock.patch.dict(os.environ, {"WLT_HY_MODEL": ""}):
            translator = HyTranslator()
        self.assertEqual(tried, ["small.gguf", "big.gguf"])
        self.assertEqual(translator.model_name, "big.gguf")

    def test_7b_launcher(self):
        root = Path(__file__).resolve().parent.parent
        lines = (root / "start-backend-7b.bat").read_text(
            encoding="ascii").splitlines()
        # A 7b-force set by the user must survive.
        self.assertIn('if /i not "%WLT_HY_MODEL%"=="7b-force" '
                      'set "WLT_HY_MODEL=7b"', lines)
        self.assertEqual(lines[-1], 'call "%~dp0%WLT_START%"')
        for name in ("start-backend.bat", "start-backend-fim.bat"):
            self.assertTrue((root / name).exists())
            self.assertTrue(any(f'"WLT_START={name}"' in x for x in lines))
            # Neither of them may switch back to the default model.
            self.assertNotIn("WLT_HY_MODEL", (root / name).read_text(
                encoding="utf-8"))

    def test_other_launchers(self):
        """Only the text: batch files do not run here."""
        root = Path(__file__).resolve().parent.parent
        text = (root / "start-backend.bat").read_text(encoding="utf-8")
        # Inside ( ) it has the value from before the block was entered.
        self.assertNotIn("%errorlevel%", text)
        # Marked as installed only after pip succeeded.
        self.assertLess(text.index("[ERROR] Package installation failed"),
                        text.index("copy /y backend\\requirements.txt"))
        fim = (root / "start-backend-fim.bat").read_text(encoding="utf-8")
        self.assertIn('if not exist "%WLT_WHISPER_MODEL%" '
                      'set "WLT_WHISPER_MODEL="', fim)


class TestTranslateRequest(unittest.TestCase):
    def translate(self, text, reply):
        """Runs HyTranslator.translate against a canned server reply."""
        sent = {}

        def urlopen(req, timeout=None):
            sent.update(json.loads(req.data))
            return io.BytesIO(json.dumps({
                "choices": [{"message": {"content": reply}}],
                "timings": {"predicted_n": 7, "predicted_per_second": 91.5},
            }).encode())

        translator = HyTranslator.__new__(HyTranslator)
        with mock.patch.object(accurate.urllib.request, "urlopen", urlopen), \
                mock.patch("builtins.print") as printed:
            out = translator.translate(text)
        return out, sent, " ".join(str(c.args[0]) for c in printed.mock_calls)

    def test_max_tokens_scale_with_input(self):
        self.assertEqual(self.translate("네", "是")[1]["max_tokens"], 64)
        self.assertEqual(self.translate("가" * 40, "是")[1]["max_tokens"], 132)
        self.assertEqual(self.translate("가" * 500, "是")[1]["max_tokens"], 256)

    def translate_budgets(self, text, *replies):
        """replies: (text, finish_reason, predicted_n). Returns
        (translation, max_tokens of every request, log)."""
        budgets, left = [], list(replies)

        def urlopen(req, timeout=None):
            budgets.append(json.loads(req.data)["max_tokens"])
            content, finish, count = left.pop(0)
            return io.BytesIO(json.dumps({
                "choices": [{"message": {"content": content},
                             "finish_reason": finish}],
                "timings": {"predicted_n": count},
            }).encode())

        translator = HyTranslator.__new__(HyTranslator)
        drops.summary("")
        log = io.StringIO()
        with mock.patch.object(accurate.urllib.request, "urlopen", urlopen), \
                contextlib.redirect_stdout(log):
            out = translator.translate(text)
        return out, budgets, log.getvalue()

    def test_cut_off_answer_retried_once_with_a_larger_budget(self):
        text = "가" * 40
        for finish in ("length", None):  # None: only predicted_n tells
            out, budgets, log = self.translate_budgets(
                text, ("今天大家都", finish, 132), ("今天大家都來了。", "stop", 140))
            self.assertEqual((out, budgets), ("今天大家都來了。", [132, 264]))
            self.assertIn("reason=mt_truncated (hit max_tokens 132)", log)
        _, budgets, _ = self.translate_budgets(
            "가" * 200, ("今天", "length", 256), ("今天", "length", 384))
        self.assertEqual(budgets, [256, 384])

    def test_runaway_answer_gets_no_larger_budget(self):
        _, budgets, log = self.translate_budgets(
            "네", ("是的沒錯就是這樣大家都知道", "length", 64))
        self.assertEqual(budgets, [64])
        self.assertIn("runaway output", log)

    def test_stuck_server_is_given_up_after_5_seconds(self):
        waited = []

        def urlopen(req, timeout=None):
            waited.append(timeout)
            raise TimeoutError("timed out")

        translator = HyTranslator.__new__(HyTranslator)
        with mock.patch.object(accurate.urllib.request, "urlopen", urlopen), \
                self.assertRaises(TimeoutError):
            translator.translate("네")
        self.assertEqual(waited, [5])

    def test_complete_answer_is_not_retried(self):
        _, budgets, log = self.translate_budgets("네", ("是", "stop", 64))
        self.assertEqual(budgets, [64])
        self.assertNotIn("mt_truncated", log)

    def test_timings_logged(self):
        log = self.translate("네", "是")[2]
        self.assertIn("predicted_n 7", log)
        self.assertIn("91.5", log)

    def test_simplified_output_becomes_traditional(self):
        out, sent, _ = self.translate("윤진이 봤어요", "Yunjin看见这个了")
        self.assertEqual(out, "允真看見這個了")
        self.assertIn("參考下面的翻譯：\nYunjin 翻譯成 允真\n",
                      sent["messages"][0]["content"])

    def test_simplified_label_becomes_one_the_guard_knows(self):
        out, _, _ = self.translate("케이크 받았어요", "上一句译文：他很优秀")
        self.assertEqual(strip_prompt_leak(out), "")

    def test_real_number_kept(self):
        out, _, _ = self.translate("저는 올해 스물다섯이에요", "我今年25")
        self.assertEqual(out, "我今年25")


class TestLoadInfo(unittest.TestCase):
    LOG = ["print_info: file size   = 4.30 GiB (4.92 BPW) ",
           "load_tensors: offloading 32 repeating layers to GPU",
           "load_tensors: offloaded 33/33 layers to GPU",
           "load_tensors:   CPU_Mapped model buffer size =    80.00 MiB",
           "load_tensors:      Vulkan0 model buffer size =  4300.50 MiB",
           "llama_kv_cache:    Vulkan0 KV buffer size =   128.00 MiB",
           "sched_reserve:    Vulkan0 compute buffer size =   100.00 MiB"]

    def test_summary(self):
        self.assertEqual(
            accurate.llama_load_info(self.LOG),
            "offloaded 33/33 layers to GPU, model 4.30 GiB, "
            "buffers CPU_Mapped 80 MiB, Vulkan0 4528 MiB")

    def test_unknown_format_shows_the_raw_lines(self):
        info = accurate.llama_load_info(
            ["hello", "ggml_vulkan: Device memory allocation failed"])
        self.assertIn("ggml_vulkan: Device memory allocation failed", info)
        self.assertNotIn("hello", info)
        self.assertIn("nothing about it", accurate.llama_load_info([]))

    def test_only_startup_lines_are_kept(self):
        loading, lines, left = threading.Event(), [], []
        loading.set()

        class Stream(io.BytesIO):
            def __next__(self):
                line = super().__next__()
                if b"ready" in line:
                    loading.clear()
                return line

            def close(self):
                left.append(self.read())
                super().close()

        accurate.keep_startup_log(
            Stream(b"loading \xff\nready\nwhat was said\n"), lines, loading)
        self.assertEqual(lines, ["loading \ufffd"])
        self.assertEqual(left[0], b"")  # but everything was read

    def test_gpu_memory(self):
        reply = mock.Mock(stdout="RTX 3060 Ti, 7900 MiB, 8192 MiB\n")
        with mock.patch.object(accurate.subprocess, "run",
                               side_effect=[reply, FileNotFoundError()]):
            self.assertEqual(accurate.gpu_memory(),
                             "RTX 3060 Ti, 7900 MiB, 8192 MiB")
            self.assertIn("unknown", accurate.gpu_memory())


class TestSlowTranslation(unittest.TestCase):
    """Speeds are made up and llama-server never starts."""

    def setUp(self):
        folder = Path(tempfile.mkdtemp())
        self.models = {"1.8b": folder / "small.gguf", "7b": folder / "big.gguf"}
        for path in self.models.values():
            path.touch()
        self.started, self.broken = [], []

        def start(_self, _exe, _args, model):
            self.started.append(model.name)
            if model.name in self.broken:
                raise RuntimeError("broken file")

        for patcher in (
                mock.patch.object(accurate, "HY_MODELS", self.models),
                mock.patch.object(accurate, "gpu_memory", lambda: "7900 MiB"),
                mock.patch.object(HyTranslator, "_start", start)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def make_translator(self, running="7b"):
        translator = HyTranslator.__new__(HyTranslator)
        translator._command = ("llama-server", [])
        translator._model = self.models[running]
        translator.model_name = translator._model.name
        return translator

    def watch(self, stage, *sentences, choice="7b"):
        """sentences: (mt_ms, tokens per second). Returns the log."""
        log = io.StringIO()
        with mock.patch.dict(os.environ, {"WLT_HY_MODEL": choice}), \
                contextlib.redirect_stdout(log):
            for mt_ms, speed in sentences:
                stage.translator.tokens_per_second = speed
                stage._watch_translator(mt_ms)
            for thread in threading.enumerate():
                if thread.name == "hy-mt-switch":
                    thread.join(5)
        return log.getvalue()

    def test_three_slow_sentences_switch_once(self):
        stage = make_stage(None, self.make_translator())
        self.assertNotIn("[slow]", self.watch(stage, (1809, 7.3), (2500, 6.6)))
        log = self.watch(stage, (3375, 6.9))
        self.assertEqual(self.started, ["small.gguf"])
        self.assertEqual(stage.translator.model_name, "small.gguf")
        self.assertFalse(stage._switching)
        for part in ("3375 ms, 6.9 tokens/s", "WLT_HY_MODEL=7b-force",
                     "HY-MT switched to 1.8B"):
            self.assertIn(part, log)
        self.watch(stage, *[(3000, 5)] * 4)
        self.assertEqual(self.started, ["small.gguf"])

    def test_low_speed_or_a_timeout_is_enough(self):
        for sentence in ((900, 7), (8000, None)):
            self.started.clear()
            self.watch(make_stage(None, self.make_translator()), *[sentence] * 3)
            self.assertEqual(self.started, ["small.gguf"])

    def test_only_a_measured_fast_sentence_resets(self):
        stage = make_stage(None, self.make_translator())
        self.watch(stage, (3000, 7), (3000, 7), (400, 50), (3000, 7),
                   (3000, 7), (300, None))
        self.assertEqual(self.started, [])
        self.watch(stage, (3000, 7))
        self.assertEqual(self.started, ["small.gguf"])

    def test_7b_stays(self):
        slow = [(3000, 7)] * 4
        stage = make_stage(None, self.make_translator())
        log = self.watch(stage, *slow, choice="7b-force")
        self.assertEqual(log.count("because of WLT_HY_MODEL=7b-force"), 1)
        self.watch(make_stage(None, self.make_translator("1.8b")), *slow)
        self.models["1.8b"].unlink()
        log = self.watch(make_stage(None, self.make_translator()), *slow)
        self.assertEqual(log.count("not downloaded"), 1)
        self.assertEqual(self.started, [])

    def test_failed_switch_brings_7b_back_and_is_not_repeated(self):
        self.broken = ["small.gguf"]
        stage = make_stage(None, self.make_translator())
        log = self.watch(stage, *[(3000, 7)] * 3)
        self.assertIn("7B is running again", log)
        self.assertEqual(stage.translator.model_name, "big.gguf")
        self.watch(stage, *[(3000, 7)] * 3)
        self.assertEqual(self.started, ["small.gguf", "big.gguf"])

    def test_chrome_takes_over_when_nothing_starts(self):
        self.broken = ["small.gguf", "big.gguf"]
        stage = make_stage(None, self.make_translator())
        log = self.watch(stage, *[(3000, 7)] * 3)
        self.assertIn("Chrome translates from now on", log)
        self.assertIsNone(stage.translator)
        self.assertEqual(
            stage.process(THREE_SECONDS, "ko", "오늘 즐거웠어")[1], "")

    def test_nothing_waits_for_the_restart(self):
        translator = FakeTranslator()
        stage = make_stage(None, translator)
        stage._switching = True
        text, translated, *_ = stage.process(THREE_SECONDS, "ko", "오늘 즐거웠어")
        self.assertEqual((text, translated), ("오늘 즐거웠어", ""))
        self.assertEqual(translator.calls, 0)

    def test_every_translated_sentence_is_watched(self):
        stage = make_stage(None, FakeTranslator("今天很開心"))
        with mock.patch.object(stage, "_watch_translator") as watch:
            mt_ms = stage.process(THREE_SECONDS, "ko", "오늘 즐거웠어")[3]
        watch.assert_called_once_with(mt_ms)

    def warning(self, running, speed, count=20):
        """(log, summary) of one answer with these timings."""
        reply = json.dumps({
            "choices": [{"message": {"content": "是"}, "finish_reason": "stop"}],
            "timings": {"predicted_n": count, "predicted_per_second": speed},
        }).encode()
        log = io.StringIO()
        drops.summary("")
        with mock.patch.object(accurate.urllib.request, "urlopen",
                               lambda req, timeout=None: io.BytesIO(reply)), \
                contextlib.redirect_stdout(log):
            self.make_translator(running).translate("네")
        return log.getvalue(), drops.summary("60 s")

    def test_slow_answers_are_reported_and_counted(self):
        for running, speed in (("7b", 6.9), ("1.8b", 39)):
            log, summary = self.warning(running, speed)
            self.assertIn("[slow]", log)
            self.assertIn("hy_mt_slow 1", summary)
        for running, speed, count in (
                ("7b", 40, 20), ("1.8b", 100, 20), ("7b", 6.9, 2)):
            log, summary = self.warning(running, speed, count)
            self.assertNotIn("[slow]", log)
            self.assertEqual(summary, "")


class TestClosingWhileLoading(unittest.TestCase):
    def test_server_does_not_outlive_the_backend(self):
        translator = HyTranslator.__new__(HyTranslator)
        translator._command = ("llama-server", [])
        translator._model = Path("big.gguf")
        translator.close()
        procs = []

        def popen(*_args, **_kwargs):
            procs.append(mock.Mock(stdout=io.BytesIO(b"")))
            procs[-1].poll.return_value = None
            return procs[-1]

        with mock.patch.object(accurate.subprocess, "Popen", popen), \
                contextlib.redirect_stdout(io.StringIO()), \
                self.assertRaises(RuntimeError):
            translator.switch_model(Path("small.gguf"))
        self.assertTrue(procs)
        for proc in procs:
            proc.terminate.assert_called_once_with()


class TestServerPort(unittest.TestCase):
    def test_busy_port_is_avoided(self):
        with socket.socket() as leftover, \
                contextlib.redirect_stdout(io.StringIO()) as log:
            leftover.bind(("127.0.0.1", 0))
            leftover.listen()
            busy = leftover.getsockname()[1]
            chosen = accurate.pick_port(busy)
        self.assertNotIn(chosen, (0, busy))
        self.assertIn(f"Port {busy} is busy, using {chosen}", log.getvalue())

    def test_llama_server_gets_port_and_key_and_so_do_requests(self):
        translator = HyTranslator.__new__(HyTranslator)
        asked = []

        def urlopen(req, timeout=None):
            asked.append(req)
            return mock.MagicMock(**{
                "__enter__.return_value.status": 200})

        with mock.patch.object(accurate, "pick_port", lambda _port: 50123), \
                mock.patch.object(accurate, "gpu_memory", lambda: "?"), \
                mock.patch.object(accurate.urllib.request, "urlopen", urlopen), \
                mock.patch.object(accurate.subprocess, "Popen") as popen, \
                contextlib.redirect_stdout(io.StringIO()) as log:
            popen.return_value.stdout = io.BytesIO(b"")
            popen.return_value.poll.return_value = None
            translator._start("llama-server", [], Path("small.gguf"))
        command, options = popen.call_args
        key = accurate.LLAMA_API_KEY
        self.assertIn("50123", command[0])
        self.assertEqual(options["env"]["LLAMA_API_KEY"], key)
        self.assertNotIn(key, " ".join(command[0]) + log.getvalue())
        self.assertEqual(asked[0].full_url, "http://127.0.0.1:50123/health")
        self.assertEqual(asked[0].get_header("Authorization"), f"Bearer {key}")

    @contextlib.contextmanager
    def fake_whisper_server(self, help_reply):
        """Popen of a whisper-server that starts, but does nothing."""
        folder = Path(tempfile.mkdtemp())
        exe = "whisper-server.exe" if os.name == "nt" else "whisper-server"
        (folder / exe).touch()
        with mock.patch.object(accurate, "WHISPER_MODEL", folder / exe), \
                mock.patch.object(accurate, "WHISPER_DIR", folder), \
                mock.patch.object(accurate, "WHISPER_LOG", folder / "w.log"), \
                mock.patch.object(accurate, "pick_port", lambda _port: 50124), \
                mock.patch.object(accurate.socket, "create_connection"), \
                mock.patch.object(accurate.subprocess, "run",
                                  side_effect=[help_reply]), \
                mock.patch.object(accurate.subprocess, "Popen") as popen:
            popen.return_value.poll.return_value = None
            yield popen

    def test_whisper_server_gets_a_secret_path_if_it_can(self):
        path = accurate.WHISPER_SECRET_PATH
        self.assertRegex(path, "^/[0-9a-f]{32}$")
        usage = b"  --request-path PATH,  [       ] Request path\n"
        for reply, want in (
                (mock.Mock(stdout=b"", stderr=usage), path),
                (mock.Mock(stdout=usage, stderr=b""), path),
                (mock.Mock(stdout=b"", stderr=b"  --port PORT\n"), ""),
                (OSError("cannot run"), "")):
            asked = []

            def urlopen(req, timeout=None):
                asked.append(req.full_url)
                return io.BytesIO(b'{"text": "ok"}')

            with self.fake_whisper_server(reply) as popen, \
                    mock.patch.object(accurate.urllib.request, "urlopen",
                                      urlopen), \
                    contextlib.redirect_stdout(io.StringIO()) as log:
                WhisperRecognizer().transcribe(THREE_SECONDS, "ko")
            command = popen.call_args.args[0]
            self.assertEqual(command[-2:] == ["--request-path", path],
                             bool(want))
            self.assertEqual("--request-path" in command, bool(want))
            self.assertEqual(asked, [f"http://127.0.0.1:50124{want}/inference"])
            self.assertEqual("without protection" in log.getvalue(), not want)
            self.assertNotIn(path, log.getvalue())

    def test_whisper_server_is_ended_when_the_start_is_interrupted(self):
        for error in (OSError("log is locked"), KeyboardInterrupt()):
            with self.fake_whisper_server(OSError()) as popen, \
                    mock.patch.object(accurate, "whisper_device_info",
                                      side_effect=error), \
                    contextlib.redirect_stdout(io.StringIO()), \
                    self.assertRaises(type(error)):
                WhisperRecognizer()
            popen.return_value.terminate.assert_called_once_with()

    def test_servers_are_ended_when_the_stage_cannot_be_built(self):
        whisper, translator = FakeWhisper(), mock.Mock(model_name="x.gguf")
        with mock.patch.object(accurate, "WhisperRecognizer",
                               return_value=whisper), \
                mock.patch.object(accurate, "HyTranslator",
                                  return_value=translator), \
                mock.patch.object(learning, "ENABLED", True), \
                mock.patch.object(learning, "stats",
                                  side_effect=RuntimeError("bad log")), \
                contextlib.redirect_stdout(io.StringIO()), \
                self.assertRaises(RuntimeError):
            AccurateStage()
        self.assertTrue(whisper.closed)
        translator.close.assert_called_once_with()


class TestCrashedServer(unittest.TestCase):
    """The child processes are fakes that already ended."""

    @staticmethod
    def process(stage):
        """(translated, log) once a restart in the background is over."""
        with contextlib.redirect_stdout(io.StringIO()) as log:
            translated = stage.process(THREE_SECONDS, "ko", "오늘 즐거웠어")[1]
            for thread in threading.enumerate():
                if thread.name in ("whisper-restart", "hy-mt-restart"):
                    thread.join(5)
        return translated, log.getvalue()

    @staticmethod
    def crash(server):
        server._proc = mock.Mock()
        server._proc.poll.return_value = 1
        server.replies = [ConnectionRefusedError()]
        return server

    def test_whisper_is_restarted_once(self):
        first, second = self.crash(FakeWhisper()), FakeWhisper()
        stage = make_stage(first, FakeTranslator("今天很開心", "今天很開心"))
        with mock.patch.object(accurate, "WhisperRecognizer",
                               side_effect=[second]) as start:
            translated, log = self.process(stage)
            self.assertEqual(translated, "今天很開心")
            self.assertTrue(first.closed)
            self.assertIs(stage.whisper, second)
            self.assertIn("Whisper correction is back", log)
            self.crash(second)
            self.assertEqual(self.process(stage)[0], "今天很開心")
        self.assertIsNone(stage.whisper)
        start.assert_called_once_with()

    def test_whisper_that_only_failed_once_stays(self):
        whisper = self.crash(FakeWhisper())
        whisper._proc.poll.return_value = None
        stage = make_stage(whisper, FakeTranslator("今天很開心"))
        self.process(stage)
        self.assertIs(stage.whisper, whisper)

    def test_restarted_whisper_does_not_outlive_the_backend(self):
        stage, whisper = make_stage(), FakeWhisper()
        stage.close()
        with mock.patch.object(accurate, "WhisperRecognizer",
                               return_value=whisper):
            stage._restart_whisper()
        self.assertTrue(whisper.closed)

    def test_translator_is_restarted_once(self):
        translator = self.crash(FakeTranslator())
        translator.restart = mock.Mock()
        stage = make_stage(None, translator)
        translated, log = self.process(stage)
        self.assertEqual(translated, "")  # Chrome translates this one
        self.assertIn("HY-MT is back", log)
        self.assertIs(stage.translator, translator)
        self.assertFalse(stage._switching)
        self.crash(translator)
        self.process(stage)
        self.assertIsNone(stage.translator)
        translator.restart.assert_called_once_with()

    def test_chrome_takes_over_when_the_restart_fails(self):
        translator = self.crash(FakeTranslator())
        translator.restart = mock.Mock(side_effect=RuntimeError("no memory"))
        stage = make_stage(None, translator)
        self.assertIn("did not come back", self.process(stage)[1])
        self.assertIsNone(stage.translator)
        self.assertFalse(stage._switching)


class TestStrayNumber(unittest.TestCase):
    def test_kept_when_source_has_a_number(self):
        for source in ("올해 25살이에요", "저는 올해 스물다섯이에요", "이십오 살이에요",
                       "세 시에 만나요", "二十五歳です", "I'm twenty five"):
            self.assertEqual(strip_stray_number(source, "我今年25"), "我今年25")

    def test_removed_when_source_has_none(self):
        self.assertEqual(
            strip_stray_number("오늘 날씨 좋네요", "今天天氣真好 25"), "今天天氣真好")
        self.assertEqual(
            strip_stray_number("ありがとう", "謝謝，12"), "謝謝")

    def test_end_of_a_name_or_a_spoken_number_kept(self):
        for source, out in (
            ("투애니원 좋아해요", "我喜歡2NE1"), ("정답은 칠이에요", "答案是7"),
            ("원, 투, 쓰리", "1、2、3"), ("빌보드 핫 백", "Billboard Hot 100"),
            ("start from zero", "從0"),
        ):
            self.assertEqual(strip_stray_number(source, out), out)


class TestNumberGuard(unittest.TestCase):
    CASE_4 = "많이 열심히 했으니까 원래 435"

    def check(self, source, translated, want, missing=False, lang="ko"):
        with mock.patch("builtins.print"):
            self.assertEqual(guard_numbers(source, translated, lang),
                             (want, missing))

    def test_reported_case_keeps_435_without_a_unit(self):
        self.check(self.CASE_4, "因為努力了很多，所以原本的數量是 435。",
                   "因為努力了很多，所以原本 435。")
        self.check(self.CASE_4, "因為很努力，原本435個。", "因為很努力，原本435。")
        self.check(self.CASE_4, "因為很努力，原本四百三十五。",
                   "因為很努力，原本435。")

    def test_real_units_stay(self):
        self.check("올해 25살이에요", "我今年25歲。", "我今年25歲。")
        self.check("수량은 435", "數量是435", "數量是435")
        self.check("See you at 5", "5點", "5點", lang="en")

    def test_changed_number_is_put_back(self):
        self.check("원래 435 했어요", "原本做了453", "原本做了435")

    def test_missing_number_is_reported(self):
        self.check("원래 435 했어요", "原本做了", "原本做了", missing=True)

    def test_legitimate_conversions(self):
        self.check("3명이에요", "三個人", "三個人")
        self.check("오후 3시에 만나요", "15點見面", "15點見面")
        self.check("3만 명 왔어요", "來了30,000人", "來了30,000人")
        self.check("스물다섯이에요", "25歲", "25歲")
        self.check("1,000원", "1000元", "1000元")

    def test_invented_currency_and_counters_removed(self):
        self.check("케이크 3개 다 받았어요? 네? 480",
                   "3個蛋糕都收到了嗎？對吧？480元。", "3個蛋糕都收到了嗎？對吧？480。")
        self.check("480 선물 받았어요", "收到480元的禮物", "收到480的禮物")
        self.check("480, 맞아요", "480個，對", "480，對")
        self.check("원래 435 했어요", "原本做了435個。", "原本做了435。")

    def test_units_in_the_source_stay(self):
        self.check("480원이에요", "是480元。", "是480元。")
        self.check("이거 480 달러예요", "這個480美元", "這個480美元")
        self.check("480円です", "是480日圓。", "是480日圓。", lang="ja")
        self.check("It's 480 dollars", "480美元", "480美元", lang="en")
        self.check("3 개 샀어요", "買了3個。", "買了3個。")
        self.check("케이크 3 주세요", "請給我3個蛋糕", "請給我3個蛋糕")
        self.check("3 사람 왔어요", "來了3個人。", "來了3個人。")
        self.check("100달라예요", "是100美元。", "是100美元。")

    def test_same_number_written_differently_is_left_alone(self):
        for source, out in (
            ("06년생이에요", "我是2006年出生的"), ("98년생이에요", "我是1998年出生的"),
            ("10000명 왔어요", "來了1萬人"), ("1000명 왔어요", "來了1千人"),
            ("15000원이에요", "是一萬五千韓元"),
            ("3시 30분에 봐요", "3點半見"), ("2, 3개 있어요", "有兩三個"),
            ("100% 확실해요", "百分之百確定"),
        ):
            self.check(source, out, out)
        self.check("15時に会おう", "下午3點見", "下午3點見", lang="ja")

    def test_converted_unit_is_not_overwritten(self):
        # Asked again, but never turned into "1分鐘後見".
        self.check("1시간 뒤에 봐요", "60分鐘後見", "60分鐘後見", missing=True)


class TestCheckTranslation(unittest.TestCase):
    def test_repeated_source_may_have_a_repeated_translation(self):
        for source, out, want in (
            ("그거 그거 그거 그거", "那個那個那個那個", "那個"),
            ("감사합니다 감사합니다 감사합니다", "謝謝，謝謝，謝謝", "謝謝，謝謝，謝謝"),
        ):
            self.assertEqual(check_translation(source, out, "ko"), (want, ""))

    def test_nonsense_is_still_refused(self):
        self.assertEqual(
            check_translation("치는 거 들고 있어요", "拿擊擊擊擊擊擊", "ko"),
            ("", "mt_repeat"))
        # Folding must not hide that it was only spelled out by sound.
        self.assertEqual(
            check_translation("오마로 오마로 오마로 오마로",
                              "歐馬羅歐馬羅歐馬羅歐馬羅", "ko"),
            ("", "mt_translit_repeat"))


class TestPromptLeak(unittest.TestCase):
    def test_reported_cases(self):
        self.assertEqual(strip_prompt_leak("上一句原文：- 他非常優秀。"), "")
        self.assertEqual(
            strip_prompt_leak("最近大家都哭得很厲害呢。需要翻譯的內"),
            "最近大家都哭得很厲害呢。")

    def test_only_the_current_sentence_is_kept(self):
        for leaked in (
            "上一句原文：他很好。\n上一句譯文：他很優秀。\n需要翻譯的內容：蛋糕\n譯文：收到蛋糕了嗎？",
            "前文譯文：他很優秀。\n收到蛋糕了嗎？",
            "收到蛋糕了嗎？\n前文原文：他很優秀。",
            "譯文：- 收到蛋糕了嗎？", "以下是翻譯結果：\n收到蛋糕了嗎？",
            "<target>收到蛋糕了嗎？</target>", "<source>收到蛋糕了嗎？</source>",
            "<source>케이크 받았어요?</source>\n收到蛋糕了嗎？",
            "<context>\n그는＝他很優秀\n</context>\n收到蛋糕了嗎？",
            "收到蛋糕了嗎？</sour", "只輸出譯文，不要附加任何說明。收到蛋糕了嗎？",
        ):
            self.assertEqual(strip_prompt_leak(leaked), "收到蛋糕了嗎？", leaked)

    def test_own_instructions_are_recognized(self):
        for sentence in (accurate.INSTRUCTION, accurate.CONTEXT_INSTRUCTION,
                         accurate.TERMS_HEADER, "采源 翻譯成 采源"):
            self.assertEqual(strip_prompt_leak(sentence), "", sentence)
            self.assertEqual(strip_prompt_leak(f"{sentence}\n收到蛋糕了嗎？"),
                             "收到蛋糕了嗎？")
        self.assertEqual(strip_prompt_leak(build_plain_prompt("", "ko")), "")

    def test_ordinary_subtitles_untouched(self):
        for text in ("需要翻譯的內容很多。", "上一句是什麼？", "這是原文嗎？", "譯文",
                     "現在是3：30", "I <3 FEARNOT", "第一行\n第二行", "-5度好冷"):
            self.assertEqual(strip_prompt_leak(text), text)


class TestTooLong(unittest.TestCase):
    def test_too_long(self):
        self.assertTrue(is_too_long(
            "케이크 3개 다 받았어요? 네? 480",
            "哦，這個顏色……送了禮物嗎？3個蛋糕都收到了嗎？對吧？480"))
        self.assertTrue(is_too_long("네", "是的，這個顏色很漂亮吧"))

    def test_normal_lengths(self):
        for source, out in (
            ("케이크 3개 다 받았어요? 네? 480", "3個蛋糕都收到了嗎？對吧？480"),
            ("네", "是的，沒錯"), ("乾杯", "大家一起乾杯吧"),
            ("피어나 최고", "FEARNOT最棒了"), ("Unbelievable!", "真是令人難以置信！"),
            ("I'm going to the store", "我現在要去一下那間商店"),
            # Two merged fragments: the first half belongs there.
            ("제가 어제 했으니까 괜찮아요.", "因為我昨天已經做了，所以沒關係。"),
        ):
            self.assertFalse(is_too_long(source, out), out)


class TestEcho(unittest.TestCase):
    def test_echo(self):
        for source, out, lang in (
            ("アップでね、公開する、ケーキ", "アップでね、公開する、ケーキ", "ja"),
            ("アップでね、公開する、ケーキ", "アップでね，公開する，蛋糕", "ja"),
            ("이거 봐", "이거 봐.", "ko"), ("이거 봐", "Look at this", "ko"),
            ("Thank you", "Thank you!", "en"),
            ("말都 되잖아", "말都 되잖아", "ko"),
            ("스마스을 보내나요?", "스마스을 寄嗎？俺が512", "ko"),
        ):
            self.assertTrue(is_echo(source, out, lang), out)

    def test_not_echo(self):
        for source, out, lang in (
            ("アップでね、公開する、ケーキ", "用特寫，公開，蛋糕", "ja"),
            ("乾杯", "乾杯", "ja"), ("사쿠라!", "Sakura!", "ko"),
            ("BOOMPALA!", "BOOMPALA!", "en"), ("OK", "OK", "en"),
            ("엠비티아이", "MBTI", "ko"), ("435", "435", "ko"),
            ("오빠가 뭐예요", "「오빠」是什麼意思", "ko"), ("你好", "你好", "zh"),
            ("붐팔라 피어나", "BOOMPALA FEARNOT", "ko"),
            ("웃겨 ㅋㅋㅋ", "好好笑ㅋㅋㅋ", "ko"),
        ):
            self.assertFalse(is_echo(source, out, lang), out)


class TestCorrectionProblem(unittest.TestCase):
    """What is counted as made up by Whisper. It is shown all the same."""

    def ok(self, text, lang="ko"):
        return not correction_problem(text, whisper_prompt(lang))

    def test_real_speech_passes(self):
        for text in ("안녕하세요 피어나 여러분", "이거 진짜 좋아요!",
                     "채원이랑 사쿠라랑 카즈하는 어디 갔어요", "Congratulations!"):
            self.assertTrue(self.ok(text), text)

    def test_hallucinations_recognized(self):
        for text in ("", ".", "。。。", "www.example.com",
                     "구독과 좋아요 부탁드립니다", "시청해 주셔서 감사합니다.",
                     "ご視聴ありがとうございました", "Thank you for watching!"):
            self.assertFalse(self.ok(text), text)

    def test_prompt_echo_recognized(self):
        self.assertFalse(self.ok("르세라핌, 피어나, 김채원, 사쿠라"))
        self.assertFalse(self.ok("ANTIFRAGILE, UNFORGIVEN, FEARLESS", lang="en"))
        self.assertTrue(self.ok("사쿠라! 사쿠라! 사쿠라!"))

    def test_problems_are_counted_and_the_text_stays(self):
        for heard, text, problem in (
                ("구독과 좋아요 부탁드립니다", "구독과 좋아요 부탁드립니다", "credits"),
                ("학교 학교 학교 학교 학교 학교", "학교", "repeat"),
                ("안녕하세요", "안녕하세요", ""), ("", "", "empty"),
                (".", "", "empty")):
            drops.summary("")
            self.assertEqual(count_problems(heard), (text, problem))
            self.assertEqual(f"whisper_{problem} 1" in drops.summary(""),
                             bool(problem), heard)


class TestLockedLanguage(unittest.TestCase):
    """No SenseVoice draft in here: it has no say in the language."""

    JAPANESE = "今日はとても楽しかったです"
    KOREAN = "오늘은 정말 즐거웠어요"

    def test_setting(self):
        for value, locked in (("", "ko"), ("ko", "ko"), (" JA ", "ja"),
                              ("en", "en"), ("auto", ""), ("fr", "ko")):
            with mock.patch.dict(os.environ, {"WLT_LANG": value}), \
                    contextlib.redirect_stdout(io.StringIO()) as log:
                session = accurate.SessionLanguages(accurate.lang_setting())
            self.assertEqual(session.locked, locked, value)
            self.assertEqual("ignoring it" in log.getvalue(), value == "fr")

    def test_what_counts_as_evidence(self):
        for text, lang in (
                (self.JAPANESE, "ja"), (self.KOREAN, "ko"),
                ("Thank you so much everyone", "en"),
                ("はい", ""), ("Oh yeah", ""), ("", ""), ("435", ""),
                ("オンジン・カズハ・ウンチェ", ""),  # Korean names
                ("ご視聴ありがとうございました", ""), ("我們今天開始了", ""),
                ("Thank you for watching", "")):
            self.assertEqual(heard_language(text), lang, text)

    def heard(self, session, *langs):
        """Languages found in long sentences. Returns session.locked."""
        for lang in langs:
            session.checked(lang)
        return session.locked

    def test_one_sentence_never_switches(self):
        session = accurate.SessionLanguages("")
        self.assertEqual(self.heard(session, "ja"), "ko")
        self.assertEqual(self.heard(session, "ko", "ja", "ko", "ja"), "ko")
        self.assertEqual(self.heard(session, "en"), "ko")  # not the same one
        self.assertEqual(session.switches, 0)

    def test_two_in_a_row_switch_and_back(self):
        session = accurate.SessionLanguages("")
        self.assertEqual(self.heard(session, "ja", "", "ja"), "ja")
        self.assertEqual(self.heard(session, "en"), "ja")
        self.assertEqual(self.heard(session, "en"), "en")
        self.assertEqual(self.heard(session, "ko", "ko"), "ko")
        self.assertEqual(session.switches, 3)

    def test_which_sentences_are_checked(self):
        session = accurate.SessionLanguages("")
        self.assertFalse(session.wants_check(1499))
        for _ in range(2):
            self.assertTrue(session.wants_check(1500))
            session.checked("ko")
        # Settled: every third one, until something looks odd.
        self.assertEqual([session.wants_check(2000) for _ in range(3)],
                         [False, False, True])
        session.checked("ko")
        session.doubt()
        self.assertTrue(session.wants_check(2000))
        for setting in ("ko", "ja", "en", "auto"):
            self.assertFalse(
                accurate.SessionLanguages(setting).wants_check(5000))

    def test_long_japanese_changes_the_language_whisper_is_told(self):
        whisper = FakeWhisper(self.KOREAN, self.JAPANESE, self.KOREAN,
                              self.JAPANESE, self.JAPANESE)
        stage = make_stage(whisper, FakeTranslator())
        session = accurate.SessionLanguages("")
        with contextlib.redirect_stdout(io.StringIO()) as log:
            for _ in range(2):
                stage.process(THREE_SECONDS, session.locked, "",
                              session=session)
                stage.check_language(THREE_SECONDS, session)
            text, _, _, _, lang, _ = stage.process(
                THREE_SECONDS, session.locked, "", session=session)
        self.assertEqual([hint for hint, _ in whisper.asked],
                         ["ko", "auto", "ko", "auto", "ja"])
        self.assertEqual((text, lang), (self.JAPANESE, "ja"))
        self.assertIn("[lang] ko -> ja", log.getvalue())

    def test_failed_check_changes_nothing(self):
        stage = make_stage(FakeWhisper(TimeoutError()))
        session = accurate.SessionLanguages("")
        stage.check_language(THREE_SECONDS, session)
        make_stage(None).check_language(THREE_SECONDS, session)
        self.assertEqual((session.locked, session.switches), ("ko", 0))

    def process(self, whisper, late="초안이에요", setting="ko"):
        """(text, translated, learn) without a draft at first."""
        with contextlib.redirect_stdout(io.StringIO()):
            text, translated, _, _, _, learn = make_stage(
                whisper, FakeTranslator("譯文")).process(
                    THREE_SECONDS, setting, "",
                    session=accurate.SessionLanguages(setting),
                    late_draft=lambda: late)
        return text, translated, learn

    def test_whisper_alone_decides(self):
        for heard, want in (
                (self.KOREAN, (self.KOREAN, "譯文", True)),
                ("네", ("네", "譯文", True)),
                # Counted only, but nothing to learn from.
                ("시청해 주셔서 감사합니다", ("시청해 주셔서 감사합니다", "譯文", False)),
                ("", ("", "", False)), (".", ("", "", False))):
            whisper = FakeWhisper(heard)
            self.assertEqual(self.process(whisper), want, heard)
            self.assertEqual(whisper.asked, [("ko", True)])

    def test_draft_stands_in_only_when_whisper_breaks_down(self):
        self.assertEqual(self.process(FakeWhisper(TimeoutError())),
                         ("초안이에요", "譯文", False))
        self.assertEqual(self.process(FakeWhisper(TimeoutError()),
                                      late=self.JAPANESE), ("", "", False))
        self.assertEqual(self.process(None), ("초안이에요", "譯文", False))

    def test_early_answer_is_used_like_a_normal_one(self):
        for early, learn in ((self.KOREAN, True),
                             ("시청해 주셔서 감사합니다", False)):
            whisper = FakeWhisper("다른 문장이에요")
            with contextlib.redirect_stdout(io.StringIO()):
                result = make_stage(whisper, FakeTranslator("譯文")).process(
                    THREE_SECONDS, "ko", "", early=early,
                    session=accurate.SessionLanguages(""))
            self.assertEqual((result[0], result[1], result[4], result[5]),
                             (early, "譯文", "ko", learn))
            self.assertEqual(whisper.asked, [])

    def test_early_attempt(self):
        whisper = mock.Mock()
        whisper.transcribe.side_effect = [self.KOREAN, TimeoutError()]
        stage = make_stage(whisper)
        stage._slow_corrections = 2
        self.assertEqual(stage.transcribe_early(THREE_SECONDS, "ko"),
                         self.KOREAN)
        whisper.transcribe.assert_called_with(
            THREE_SECONDS, "ko", timeout=accurate.EARLY_TIMEOUT_S)
        self.assertEqual(stage._slow_corrections, 0)
        # A failure turns nothing off: the sentence is heard again anyway.
        self.assertIsNone(stage.transcribe_early(THREE_SECONDS, "ko"))
        self.assertIs(stage.whisper, whisper)
        self.assertIsNone(make_stage(None).transcribe_early(
            THREE_SECONDS, "ko"))


class TestProcess(unittest.TestCase):
    def test_corrected_language_is_returned(self):
        stage = make_stage(FakeWhisper("Thank you so much everyone"),
                           FakeTranslator("謝謝大家"))
        text, translated, _, _, lang, learn = stage.process(
            THREE_SECONDS, "ko", "땡큐 소 머치")
        self.assertEqual((text, translated, lang, learn),
                         ("Thank you so much everyone", "謝謝大家", "en", True))

    def test_made_up_correction_is_shown_but_not_learned(self):
        stage = make_stage(FakeWhisper("구독과 좋아요 부탁드립니다"),
                           FakeTranslator("請訂閱按讚"))
        text, translated, _, _, lang, learn = stage.process(
            THREE_SECONDS, "ko", "오늘 즐거웠어")
        self.assertEqual((text, translated, lang, learn),
                         ("구독과 좋아요 부탁드립니다", "請訂閱按讚", "ko", False))

    def test_no_whisper_translates_draft_without_learning(self):
        stage = make_stage(None, FakeTranslator("今天很開心"))
        text, translated, _, _, _, learn = stage.process(
            THREE_SECONDS, "ko", "오늘 즐거웠어")
        self.assertEqual((text, translated, learn),
                         ("오늘 즐거웠어", "今天很開心", False))

    def test_echo_retry_counts_in_mt_ms(self):
        stage = make_stage(None, FakeTranslator("이거 봐", "看這個", delay=0.05))
        _, translated, _, mt_ms, _, _ = stage.process(
            THREE_SECONDS, "ko", "이거 봐")
        self.assertEqual(translated, "看這個")
        self.assertGreaterEqual(mt_ms, 90)

    def run_quiet(self, stage, lang, draft, context=(), **options):
        """(text, translated, log)"""
        drops.summary("")  # repeated reasons stop being printed
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            text, translated, *_ = stage.process(
                THREE_SECONDS, lang, draft, context, **options)
        return text, translated, out.getvalue()

    def test_reported_case_1_gets_context(self):
        # The words were misheard, which no translation can repair; what
        # can be checked here is that the previous sentences go along.
        translator = FakeTranslator("昨天認真學習的學校")
        context = [("ko", "학교 얘기예요", "在說學校的事"),
                   ("ko", "댄스 학교 다녔어요", "以前上過舞蹈學校")]
        self.run_quiet(make_stage(None, translator), "ko",
                       "어제 열심히 배우는 학교", context)
        self.assertEqual(translator.asked,
                         [([c[1:] for c in context], False)])

    def test_reported_case_2_repeat_never_shown(self):
        translator = FakeTranslator("拿擊擊擊擊擊擊", "拿著打擊棒")
        _, translated, log = self.run_quiet(
            make_stage(None, translator), "ko", "치는 거 들고 있어요")
        self.assertEqual(translated, "拿著打擊棒")
        self.assertIn("reason=mt_repeat", log)

    def test_reported_case_3_echo_retried_then_failed(self):
        source = "アップでね、公開する、ケーキ"
        translator = FakeTranslator(source, source)
        text, translated, log = self.run_quiet(
            make_stage(None, translator), "ja", source,
            [("ja", "前の文", "前一句")])
        self.assertEqual((text, translated), (source, ""))
        self.assertEqual(translator.asked,
                         [([("前の文", "前一句")], False), ([], True)])
        self.assertIn("reason=translation_failed", log)
        self.assertNotIn(source, log)  # no transcript in the log

    def test_reported_case_4_number_without_unit(self):
        stage = make_stage(None, FakeTranslator(
            "因為努力了很多，所以原本的數量是 435。"))
        _, translated, _ = self.run_quiet(
            stage, "ko", "많이 열심히 했으니까 원래 435")
        self.assertIn("435", translated)
        self.assertNotIn("數量", translated)

    CONTEXT = [("ko", "그는 아주 훌륭해요", "他非常優秀。")]

    def test_prompt_leak_retried_without_context_then_chrome(self):
        leak = "上一句原文：- 他非常優秀。"
        for second, want in (("收到蛋糕了嗎？", "收到蛋糕了嗎？"), (leak, "")):
            translator = FakeTranslator(leak, second)
            _, translated, log = self.run_quiet(
                make_stage(None, translator), "ko", "케이크 받았어요?",
                self.CONTEXT)
            self.assertEqual(translated, want)
            self.assertEqual(translator.asked,
                             [([self.CONTEXT[0][1:]], False), ([], True)])
            self.assertIn("reason=mt_prompt_leak", log)
            self.assertEqual("reason=translation_failed" in log, not want)

    def test_partly_leaked_translation_is_used_without_retry(self):
        translator = FakeTranslator("最近大家都哭得很厲害呢。需要翻譯的內")
        _, translated, _ = self.run_quiet(
            make_stage(None, translator), "ko", "요즘 다들 너무 많이 울더라고요",
            self.CONTEXT)
        self.assertEqual((translated, translator.calls),
                         ("最近大家都哭得很厲害呢。", 1))

    def test_too_long_translation_is_counted_but_not_retried(self):
        translator = FakeTranslator("是的這個顏色很漂亮呢", "是的")
        _, translated, log = self.run_quiet(
            make_stage(None, translator), "ko", "네", self.CONTEXT)
        self.assertEqual((translated, translator.calls),
                         ("是的這個顏色很漂亮呢", 1))
        self.assertNotIn("[drop]", log)
        summary = drops.summary("")
        for part in ("mt_too_long 1", "mt_calls 1", "context_sentences 1"):
            self.assertIn(part, summary)

    def test_mixed_script_source_is_cleaned_and_not_learned(self):
        for heard, want in (("말都 되잖아", "말 되잖아"),
                            ("스마스을 보내나요? 俺が512", "스마스을 보내나요? 512")):
            stage = make_stage(FakeWhisper(heard), FakeTranslator("這樣說得通嗎512"))
            with contextlib.redirect_stdout(io.StringIO()):
                text, _, _, _, lang, learn = stage.process(
                    THREE_SECONDS, "ko", "초안")
            self.assertEqual((text, lang, learn), (want, "ko", False))

    def test_missing_number_is_counted_but_not_retried(self):
        translator = FakeTranslator("原本做了", "原本做了435")
        _, translated, log = self.run_quiet(
            make_stage(None, translator), "ko", "원래 435 했어요")
        self.assertEqual((translated, translator.calls), ("原本做了", 1))
        self.assertNotIn("[drop]", log)
        self.assertIn("number_missing 1", drops.summary(""))

    def test_doubtful_translation_is_shown_but_not_learned(self):
        source = "원래 435 했어요"
        for reply, want in (("原本做了", False), ("原本做了435", True)):
            stage = make_stage(FakeWhisper(source), FakeTranslator(reply))
            with contextlib.redirect_stdout(io.StringIO()):
                _, translated, _, _, _, learn = stage.process(
                    THREE_SECONDS, "ko", source)
            self.assertTrue(translated)
            self.assertEqual(learn, want)

    def test_translator_error_keeps_the_corrected_text(self):
        for error, reason in ((TimeoutError(), "mt_timeout"),
                              (OSError("refused"), "mt_error")):
            translator = FakeTranslator(error)
            stage = make_stage(FakeWhisper("오늘 즐거웠어요"), translator)
            text, translated, log = self.run_quiet(stage, "ko", "오늘 줄거워")
            self.assertEqual((text, translated), ("오늘 즐거웠어요", ""))
            self.assertEqual(translator.calls, 1)
            self.assertIn(f"reason={reason}", log)

    def test_whisper_repeat_is_folded_and_counted(self):
        stage = make_stage(FakeWhisper("학교 학교 학교 학교 학교 학교"),
                           FakeTranslator("學校"))
        text, translated, log = self.run_quiet(stage, "ko", "학교에 가요")
        self.assertEqual((text, translated), ("학교", "學校"))
        self.assertNotIn("[drop]", log)
        self.assertIn("whisper_repeat 1", drops.summary(""))

    def test_laughter_and_chinese_need_no_model(self):
        translator = FakeTranslator()
        stage = make_stage(None, translator)
        self.assertEqual(self.run_quiet(stage, "ko", "ㅋㅋㅋㅋㅋ")[1], "哈哈哈")
        self.assertEqual(self.run_quiet(stage, "zh", "我们开始了")[:2],
                         ("我們開始了", "我們開始了"))
        self.assertEqual(translator.calls, 0)

    def process_short(self, whisper, draft, *replies):
        """(text, translated, calls of the translator) of 0.2 s of speech"""
        translator = FakeTranslator(*replies)
        with contextlib.redirect_stdout(io.StringIO()):
            text, translated, *_ = make_stage(whisper, translator).process(
                THREE_SECONDS, "ko", draft, spoken_ms=200)
        return text, translated, translator.calls

    def test_short_answer_needs_no_second_opinion(self):
        # The draft heard something else, and that decides nothing.
        for heard, want in (("네.", "是"), ("응", "嗯"), ("맞아요", "沒錯"),
                            ("정말 감사합니다", "真的謝謝")):
            for draft in ("네", "그"):
                self.assertEqual(
                    self.process_short(FakeWhisper(heard), draft, want),
                    (heard, want, 1))

    def test_short_draft_is_used_when_whisper_cannot_answer(self):
        for whisper in (None, FakeWhisper(TimeoutError())):
            self.assertEqual(self.process_short(whisper, "네", "是"),
                             ("네", "是", 1))

    GARBLED_DRAFTS = (("zh", "去christma今有"), ("yue", "啊原嚟咩"),
                      ("yue", "我你有做啲期啊"), ("en", "Elfader, der elfader"))

    def test_garbled_draft_is_heard_again_without_its_language(self):
        for lang, draft in self.GARBLED_DRAFTS:
            whisper = FakeWhisper("크리스마스 지금 있어")
            text, translated, _ = self.run_quiet(
                make_stage(whisper, FakeTranslator("現在是聖誕節")), lang, draft)
            self.assertEqual((text, translated),
                             ("크리스마스 지금 있어", "現在是聖誕節"))
            self.assertEqual(whisper.asked, [("auto", True)])

    def test_second_try_uses_the_usual_language_of_the_broadcast(self):
        # The previous sentence alone (Japanese here) decides nothing.
        context = [("ja", "はい", "是")]
        for langs, hint, answer in (
                ([], "ko", "아버지 오셨어요"),
                (["ko", "ko", "ja"], "ko", "아버지 오셨어요"),
                (["ko", "ja", "ja"], "ja", "お父さんが来た")):
            whisper = FakeWhisper("Elfader, der Elfader", answer)
            text, _, log = self.run_quiet(
                make_stage(whisper, FakeTranslator("爸爸來了")), "en",
                "Elfader, der elfader", context, session=session_of(*langs))
            self.assertEqual(text, answer)
            self.assertEqual(whisper.asked, [("auto", True), (hint, False)])
            self.assertIn("reason=whisper_suspect (foreign, trying again)", log)

    def test_still_garbled_is_marked_and_never_translated(self):
        for lang, draft in self.GARBLED_DRAFTS:
            for whisper in (FakeWhisper(draft, draft), None):
                translator = FakeTranslator()
                text, translated, log = self.run_quiet(
                    make_stage(whisper, translator), lang, draft)
                self.assertEqual(translated, UNCLEAR)
                # Invented Cantonese is not even shown as the original.
                self.assertEqual(text, "" if lang == "yue" else draft)
                self.assertEqual(translator.calls, 0)
                self.assertIn("reason=asr_garbled", log)
                self.assertNotIn(draft, log)

    def test_whisper_timeout_is_not_waited_for_twice(self):
        whisper = FakeWhisper(TimeoutError(), "안녕하세요")
        self.run_quiet(make_stage(whisper, FakeTranslator()), "yue", "啊原嚟咩")
        self.assertEqual(len(whisper.asked), 1)

    def test_korean_word_salad(self):
        draft = "자료 아려 야 맞아"
        whisper = FakeWhisper("재료를 알려 줘야 맞아")
        text, translated, _ = self.run_quiet(
            make_stage(whisper, FakeTranslator("要告訴我材料才對")), "ko", draft)
        self.assertEqual((text, translated),
                         ("재료를 알려 줘야 맞아", "要告訴我材料才對"))
        self.assertEqual(whisper.asked, [("ko", True)])
        text, translated, _ = self.run_quiet(
            make_stage(FakeWhisper(draft, draft), FakeTranslator()), "ko", draft)
        self.assertEqual((text, translated), (draft, UNCLEAR))

    def test_foreign_correction_does_not_replace_a_good_draft(self):
        for heard in ("Elfader, der elfader", "沒關係", "啊原嚟咩"):
            text, translated, log = self.run_quiet(
                make_stage(FakeWhisper(heard), FakeTranslator("沒錯")),
                "ko", "맞아 말아라")
            self.assertEqual((text, translated), ("맞아 말아라", "沒錯"))
            self.assertIn("reason=whisper_suspect", log)

    def test_chinese_shown_untranslated_only_when_both_heard_it(self):
        translator = FakeTranslator()
        self.assertEqual(self.run_quiet(
            make_stage(FakeWhisper("我们开始啦"), translator), "zh",
            "我們開始了")[:2], ("我們開始啦", "我們開始啦"))
        text, translated, log = self.run_quiet(
            make_stage(FakeWhisper("谢谢观看", "没有"), translator), "zh",
            "我們開始了")
        self.assertEqual((text, translated), ("", UNCLEAR))
        self.assertIn("reason=asr_garbled (han)", log)
        self.assertEqual(translator.calls, 0)

    def test_all_kanji_japanese_is_still_translated(self):
        translator = FakeTranslator("沒事")
        text, translated, _ = self.run_quiet(
            make_stage(FakeWhisper("大丈夫"), translator), "ja", "大丈夫")
        self.assertEqual((text, translated), ("大丈夫", "沒事"))

    KATAKANA = "オンジン・カズハ・ウンチェ"  # reported: Korean names

    def run_ja(self, draft, *heard, langs=(), spoken_ms=2000):
        """(text, translated, what Whisper was asked, summary)"""
        whisper = FakeWhisper(*heard)
        self.session = session_of(*langs)
        text, translated, _ = self.run_quiet(
            make_stage(whisper, FakeTranslator("譯文")), "ja", draft,
            session=self.session, spoken_ms=spoken_ms)
        return text, translated, whisper.asked, drops.summary("")

    def test_japanese_draft_heard_as_korean_becomes_korean(self):
        for spoken_ms in (600, 2000):
            text, translated, asked, summary = self.run_ja(
                self.KATAKANA, "윤진 카즈하 은채", spoken_ms=spoken_ms)
            self.assertEqual((text, translated), ("윤진 카즈하 은채", "譯文"))
            # "auto" has no prompt, see test_whisper_prompts.
            self.assertEqual(asked, [("auto", True)])
            self.assertIn("ja_to_ko 1", summary)

    def test_long_real_japanese_is_kept(self):
        for langs in ((), ["ko"] * 10):
            text, translated, asked, summary = self.run_ja(
                "今日はとても楽しかた", "今日はとても楽しかった", langs=langs)
            self.assertEqual((text, translated),
                             ("今日はとても楽しかった", "譯文"))
            self.assertEqual(asked, [("auto", True)])
            self.assertNotIn("ja_", summary)

    def test_short_japanese_needs_more_japanese_around_it(self):
        for langs, want, kept in (
                (["ko"] * 5, "楽しいね", True),
                (["ko", "ko", "ko", "ko", "ja"], "楽しいね", True),
                (["ko", "ko", "ko", "ja", "ja"], "楽しいよね", False),
                (["ja", "ja"] + ["ko"] * 5, "楽しいね", True)):  # long ago
            text, translated, asked, summary = self.run_ja(
                "楽しいね", "楽しいよね", langs=langs, spoken_ms=600)
            self.assertEqual((text, translated), (want, "譯文"))
            self.assertEqual(asked, [("auto", True)])
            self.assertEqual("ja_unconfirmed 1" in summary, kept)

    def test_unconfirmed_japanese_does_not_confirm_the_next_one(self):
        stage, session = make_stage(FakeWhisper(*["楽しいよね"] * 3),
                                    FakeTranslator()), session_of()
        for _ in range(3):
            self.assertEqual(self.run_quiet(
                stage, "ja", "楽しいね", session=session, spoken_ms=600)[0],
                "楽しいね")
        self.assertFalse(session.japanese_lately())

    def test_kanji_only_japanese_is_not_taken_for_chinese(self):
        for draft, spoken_ms in (("かんぱい", 2000), ("乾杯", 2000),
                                 ("乾杯", 600)):
            text, translated, asked, summary = self.run_ja(
                draft, "乾杯", spoken_ms=spoken_ms)
            self.assertEqual((text, translated), ("乾杯", "譯文"))
            self.assertEqual(asked, [("auto", True)])
            self.assertNotIn("whisper_suspect", summary)

    def test_katakana_in_a_korean_broadcast_is_heard_again_as_korean(self):
        text, translated, asked, summary = self.run_ja(
            self.KATAKANA, self.KATAKANA, "윤진 카즈하 은채", langs=["ko"] * 10)
        self.assertEqual((text, translated), ("윤진 카즈하 은채", "譯文"))
        self.assertEqual(asked, [("auto", True), ("ko", False)])
        self.assertIn("ja_ko_rerun 1", summary)
        # Whisper was told Korean, so that says nothing about the broadcast.
        self.assertEqual(len(self.session._recent), 10)

    def test_katakana_that_stays_is_hidden(self):
        for second in (self.KATAKANA, "", TimeoutError()):
            text, translated, asked, summary = self.run_ja(
                self.KATAKANA, self.KATAKANA, second, langs=["ko"] * 10)
            self.assertEqual((text, translated), ("", UNCLEAR))
            self.assertEqual(len(asked), 2)
            self.assertIn("ja_hidden 1", summary)

    def test_katakana_elsewhere_is_left_alone(self):
        for langs in ((), ["ko"] * 4, ["ko"] * 6 + ["ja"] * 4):
            text, _, asked, _ = self.run_ja(
                self.KATAKANA, self.KATAKANA, langs=langs)
            self.assertEqual((text, len(asked)), (self.KATAKANA, 1))

    def test_whisper_error_keeps_a_japanese_draft(self):
        text, _, asked, _ = self.run_ja(
            self.KATAKANA, TimeoutError(), langs=["ko"] * 10)
        self.assertEqual((text, len(asked)), (self.KATAKANA, 1))

    def test_usual_language(self):
        for langs, main, korean in (
                ([], "ko", False), (["ko"] * 4, "ko", False),
                (["ko"] * 5, "ko", True),
                (["ko"] * 7 + ["ja"] * 3, "ko", True),
                (["ko"] * 6 + ["ja"] * 4, "ko", False),
                (["ko"] * 20 + ["ja"] * 11, "ja", False)):  # the last 20
            session = session_of(*langs)
            self.assertEqual((session.main(), session.mostly_korean()),
                             (main, korean), langs)

    def test_repeated_unknown_word_is_not_spelled_out(self):
        chant = "おー!オマロ?オマロ?オマロ?"
        translator = FakeTranslator("歐馬羅歐馬羅歐馬羅", "歐馬羅！歐馬羅！歐馬羅！")
        whisper = FakeWhisper(chant, "오마로 오마로 오마로")
        text, translated, log = self.run_quiet(
            make_stage(whisper, translator), "ja", chant)
        self.assertEqual((text, translated), ("오마로 오마로 오마로", UNCLEAR))
        self.assertEqual(translator.calls, 2)
        self.assertIn("reason=mt_translit_repeat", log)
        self.assertNotIn("translation_failed", log)  # Chrome is not asked

    def test_real_cheer_survives(self):
        cheer = "アンコール!アンコール!アンコール!"
        text, translated, _ = self.run_quiet(
            make_stage(FakeWhisper(cheer, cheer),
                       FakeTranslator("安可！安可！安可！")), "ja", cheer)
        self.assertEqual((text, translated), (cheer, "安可！安可！安可！"))

    def test_reported_good_cases_untouched(self):
        for lang, source, want in (
            ("ko", "죄송합니다", "對不起"), ("ko", "맞아 말아라", "沒錯"),
            ("en", "Ah, no, Nightmare Before", "惡夢開端"), ("yue", "啊", "啊"),
            ("ko", "내가 좋아하는 느낌? 그거 그거 그거 그거",
             "我所喜歡的感覺是什麼？就是那個那個那個"),
            ("ko", "네", "是"), ("ja", "はい", "是"), ("en", "ok", "OK"),
        ):
            for whisper in (FakeWhisper(source), None):
                text, translated, log = self.run_quiet(
                    make_stage(whisper, FakeTranslator(want)), lang, source)
                self.assertEqual((text, translated), (source, want))
                self.assertNotIn("[drop]", log)

    def test_cache_hit_skips_translation_and_learning(self):
        translator = FakeTranslator()
        stage = make_stage(FakeWhisper("다음에 또 만나요"), translator)
        for _ in range(2):
            learning.record("ko", "다음에 또 만나요", "다음에 또 만나요", "下次再見",
                            stage.cache_version)
        _, translated, _, _, _, learn = stage.process(
            THREE_SECONDS, "ko", "다음에 또 만나요")
        self.assertEqual((translated, learn, translator.calls),
                         ("下次再見", False, 0))


class TestWhisperGuard(unittest.TestCase):
    def test_slow_warm_up_disables(self):
        whisper = FakeWhisper(delay=0.02)
        stage = make_stage(whisper)
        with mock.patch.object(accurate, "WHISPER_WARMUP_MAX_MS", 5):
            stage._warm_up_whisper()
        self.assertIsNone(stage.whisper)
        self.assertTrue(whisper.closed)

    def test_failed_warm_up_disables(self):
        whisper = FakeWhisper(TimeoutError("timed out"))
        stage = make_stage(whisper)
        stage._warm_up_whisper()
        self.assertIsNone(stage.whisper)
        self.assertTrue(whisper.closed)

    def test_only_second_clip_counts(self):
        stage = make_stage(FakeWhisper())
        clock = iter([0.0, 5.0, 5.0, 5.4])  # first 5 s, second 400 ms
        with mock.patch.object(accurate.time, "perf_counter",
                               lambda: next(clock)):
            stage._warm_up_whisper()
        self.assertIsNotNone(stage.whisper)

    def test_three_slow_corrections_in_a_row_disable(self):
        whisper = FakeWhisper(delay=0.02)
        stage = make_stage(whisper, FakeTranslator())
        with mock.patch.object(accurate, "WHISPER_SLOW_MS", 5):
            stage.process(THREE_SECONDS, "ko", "하나")
            stage.process(THREE_SECONDS, "ko", "둘")
            whisper.delay = 0
            with mock.patch.object(accurate, "WHISPER_SLOW_MS", 5000):
                stage.process(THREE_SECONDS, "ko", "빠른 문장")  # resets
            whisper.delay = 0.02
            for _ in range(2):
                stage.process(THREE_SECONDS, "ko", "느린 문장")
            self.assertIsNotNone(stage.whisper)
            stage.process(THREE_SECONDS, "ko", "느린 문장")
        self.assertIsNone(stage.whisper)
        self.assertTrue(whisper.closed)
        _, translated, *_ = stage.process(THREE_SECONDS, "ko", "계속 번역돼요")
        self.assertEqual(translated, "譯文")

    def test_whisper_error_still_translates_the_draft(self):
        stage = make_stage(FakeWhisper(OSError("connection refused")),
                           FakeTranslator("今天很開心"))
        text, translated, *_ = stage.process(THREE_SECONDS, "ko", "오늘 즐거웠어")
        self.assertEqual((text, translated), ("오늘 즐거웠어", "今天很開心"))

    def test_device_info(self):
        log = ("ggml_cuda_init: found 1 CUDA devices:\n"
               "  Device 0: NVIDIA GeForce RTX 3060 Ti, compute capability 8.6\n"
               "whisper_backend_init_gpu: using CUDA0 backend\n")
        self.assertIn("RTX 3060 Ti", whisper_device_info(log))
        self.assertIn("no GPU found",
                      whisper_device_info("whisper_backend_init_gpu: no GPU found"))
        self.assertIn("unknown", whisper_device_info(""))

    def test_language_and_prompt_fields(self):
        sent = []

        def urlopen(req, timeout=None):
            sent.append(req.data.decode("utf-8", errors="replace"))
            return io.BytesIO(b'{"text": "ok"}')

        whisper = WhisperRecognizer.__new__(WhisperRecognizer)
        with mock.patch.object(accurate.urllib.request, "urlopen", urlopen):
            whisper.transcribe(THREE_SECONDS, "ko")
            whisper.transcribe(THREE_SECONDS, "zh")
            whisper.transcribe(THREE_SECONDS, "ko", use_prompt=False)
        self.assertIn('name="language"\r\n\r\nko\r\n', sent[0])
        self.assertIn("홍은채", sent[0])
        self.assertIn('name="language"\r\n\r\nauto\r\n', sent[1])
        self.assertIn('name="prompt"\r\n\r\n\r\n', sent[1])
        self.assertIn('name="language"\r\n\r\nko\r\n', sent[2])
        self.assertIn('name="prompt"\r\n\r\n\r\n', sent[2])


if __name__ == "__main__":
    unittest.main()
