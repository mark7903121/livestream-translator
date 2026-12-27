"""Download integrity tests with a fake server (nothing is downloaded)."""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

import download_accurate as dl  # noqa: E402
import download_model  # noqa: E402

BODY = b"x" * 1_500_000


class FakeResponse(io.BytesIO):
    def __init__(self, body, length):
        super().__init__(body)
        self.headers = {"Content-Length": str(length)}


class TestDownload(unittest.TestCase):
    def setUp(self):
        self.dest = Path(tempfile.mkdtemp()) / "model.gguf"
        self.part = self.dest.with_suffix(".gguf.part")
        self.requests = []

    def ensure(self, reply, **kwargs):
        def urlopen(req, timeout=None):
            self.requests.append((req.full_url, timeout))
            if isinstance(reply, Exception):
                raise reply
            return reply

        out = io.StringIO()
        with mock.patch.object(dl.urllib.request, "urlopen", urlopen), \
                contextlib.redirect_stdout(out):
            dl.ensure("https://example.invalid/model", self.dest, None, None,
                      **kwargs)
        return out.getvalue()

    def test_complete_download(self):
        out = self.ensure(FakeResponse(BODY, len(BODY)))
        self.assertEqual(self.dest.stat().st_size, len(BODY))
        self.assertFalse(self.part.exists())
        self.assertEqual(self.requests[0][1], 30)
        self.assertNotIn("verified", out)  # no hash, so no such claim

    def test_truncated_download_is_deleted(self):
        with self.assertRaises(SystemExit) as caught:
            self.ensure(FakeResponse(BODY, len(BODY) + 1))
        self.assertIn("incomplete", str(caught.exception))
        self.assertFalse(self.dest.exists())
        self.assertFalse(self.part.exists())

    def test_timeout_is_reported(self):
        with self.assertRaises(SystemExit):
            self.ensure(TimeoutError("timed out"))
        self.assertFalse(self.part.exists())

    def test_existing_small_file_is_not_trusted(self):
        self.dest.write_bytes(b"y" * 1_200_000)
        out = self.ensure(FakeResponse(BODY, len(BODY)), min_size=1_400_000)
        self.assertEqual(len(self.requests), 1)
        self.assertIn("damaged or incomplete", out)
        self.assertEqual(self.dest.read_bytes(), BODY)

    def test_existing_plausible_file_is_kept(self):
        self.dest.write_bytes(BODY)
        out = self.ensure(AssertionError("must not download"),
                          min_size=1_400_000)
        self.assertEqual(self.requests, [])
        self.assertNotIn("verified", out)

    def test_model_choice(self):
        for choice, expected in (("", "1.8B"), ("7b", "7B"),
                                 ("7b-force", "7B")):
            with mock.patch.object(dl, "ensure") as ensure, \
                    mock.patch.object(dl.sys, "platform", "linux"), \
                    mock.patch.dict(os.environ, {"WLT_HY_MODEL": choice}), \
                    contextlib.redirect_stdout(io.StringIO()):
                dl.main()
            urls = [call.args[0] for call in ensure.call_args_list]
            self.assertEqual(sum("HY-MT" in url for url in urls), 1)
            self.assertIn(f"tencent/HY-MT1.5-{expected}-GGUF/", urls[-1])

    def test_speech_model_with_the_wrong_content_is_deleted(self):
        timeouts = []

        def urlopen(req, timeout=None):
            timeouts.append(timeout)
            return FakeResponse(BODY, len(BODY))

        with mock.patch.object(download_model, "MODEL_DIR", self.dest.parent), \
                mock.patch.object(download_model.urllib.request, "urlopen",
                                  urlopen), \
                contextlib.redirect_stdout(io.StringIO()), \
                self.assertRaises(SystemExit) as caught:
            download_model.ensure(self.dest.name, len(BODY), "0" * 64)
        self.assertIn("SHA-256", str(caught.exception))
        self.assertFalse(self.dest.exists())
        self.assertEqual(timeouts, [30])


if __name__ == "__main__":
    unittest.main()
