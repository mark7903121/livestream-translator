"""Tests for the subtitle comparison (no models, no network). The sentences
are made up; the real subtitles are only used when they are on this computer."""
import contextlib
import io
import json
import random
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import compare_subtitles as compare  # noqa: E402
import learning_report as report  # noqa: E402

REAL = ROOT.parent / "claude-control" / "eval-video"
REAL_FILES = [REAL / "video.ko-KR.vtt", REAL / "video.zh-TW.vtt"]

SENTENCES = (
    ("오늘 공연 정말 재미있었어요", "今天的演出真的很有趣"),
    ("다음 주에 일본으로 출발합니다", "下週要出發去日本"),
    ("채원 언니랑 떡볶이를 먹었어요", "和采源姐姐吃了辣炒年糕"),
    ("사진을 30장 정도 찍었어요", "拍了大約30張照片"),
    ("여러분 조심히 들어가세요", "大家回家路上小心"),
    ("머리 색깔을 바꿨는데 어때요", "我換了髮色，好看嗎"),
    ("배고프니까 빨리 끝내자", "肚子餓了，快點結束吧"),
    ("창문 밖에 눈이 내리고 있어", "窗外正在下雪"),
)
KO = [(i * 3.0, i * 3 + 2.0, ko) for i, (ko, _zh) in enumerate(SENTENCES)]
ZH = [(i * 3.0, i * 3 + 2.0, zh) for i, (_ko, zh) in enumerate(SENTENCES)]


def as_output(ko, zh):
    """The subtitles as if the tool had produced them."""
    chinese = {cue[0]: cue[2] for cue in zh}
    return [{"start": start, "end": end, "source": words,
             "translated": chinese.get(start, ""), "speaker": "",
             "latency_ms": None} for start, end, words in ko]


def scrambled(rows):
    """The same sentences, each at the time of another one."""
    times = [(row["start"], row["end"]) for row in rows]
    random.Random(1).shuffle(times)
    return sorted(({**row, "start": start, "end": end}
                   for row, (start, end) in zip(rows, times)),
                  key=lambda row: row["start"])


class ScoreTest(unittest.TestCase):
    def test_subtitles_against_themselves(self):
        result = compare.measure(as_output(KO, ZH), KO, ZH)
        self.assertEqual(result["cer"], 0)
        self.assertEqual(result["similarity"], 1)
        self.assertLess(result["chance"], 0.4)
        self.assertEqual((result["missed"], result["different"]), ([], []))
        self.assertEqual((result["numbers"], result["names"]),
                         ((1, 1), (1, 1)))

    def test_scrambled_times_score_low(self):
        # Every sentence one place further: none is where it belongs.
        rows = as_output(KO, ZH)
        moved = [{**row, "start": KO[(i + 1) % len(KO)][0],
                  "end": KO[(i + 1) % len(KO)][1]}
                 for i, row in enumerate(rows)]
        result = compare.measure(
            sorted(moved, key=lambda row: row["start"]), KO, ZH)
        self.assertGreater(result["cer"], 0.7)
        self.assertLess(result["similarity"], 0.4)
        self.assertGreater(len(result["different"]), len(KO) / 2)

    @unittest.skipUnless(all(path.is_file() for path in REAL_FILES),
                         "the real subtitles are not on this computer")
    def test_real_subtitles(self):
        ko, zh = (report.parse_cues(path.read_text(encoding="utf-8-sig"))
                  for path in REAL_FILES)
        rows = as_output(ko, zh)
        good = compare.measure(rows, ko, zh)
        bad = compare.measure(scrambled(rows), ko, zh)
        self.assertEqual(good["cer"], 0)
        self.assertGreater(good["similarity"], 0.95)
        self.assertLess(len(good["missed"]), 0.02 * good["long"])
        self.assertGreater(bad["cer"], 0.7)
        self.assertLess(bad["similarity"], 0.4)
        # Not tested: names. These subtitles do not use the glossary forms.

    def test_missing_sentence_number_and_name(self):
        rows = as_output(KO, ZH)
        del rows[2]                          # 采源 is gone
        rows[2]["translated"] = "拍了照片"   # and so is 30
        result = compare.measure(rows, KO, ZH)
        self.assertEqual([cue[2] for cue in result["missed"]], [KO[2][2]])
        self.assertEqual((result["numbers"], result["names"]),
                         ((0, 1), (0, 1)))
        self.assertEqual(result["own_names"], (0, 0))  # never heard

    def test_one_row_for_two_cues(self):
        first, second, *rest = as_output(KO, ZH)
        both = {**first, "end": second["end"],
                "source": first["source"] + " " + second["source"],
                "translated": first["translated"] + second["translated"]}
        result = compare.measure([both, *rest], KO, ZH)
        self.assertEqual((result["cer"], result["similarity"]), (0, 1))

    def test_only_the_chosen_range_counts(self):
        rows = as_output(KO, ZH)[:4]
        self.assertEqual(compare.measure(rows, KO, ZH)["missed"], [])
        self.assertEqual(
            len(compare.measure(rows, KO, ZH, 0, 100)["missed"]), 4)
        with self.assertRaises(ValueError):
            compare.measure(rows, KO, ZH, 500, 600)

    def test_taiwanese_spellings_are_the_same(self):
        self.assertEqual(
            compare.similarity([("爲什麼在這裏", "為什麼在這裡")]), 1)

    def test_edits(self):
        for want, got, expected in (("", "ab", 2), ("abc", "", 3),
                                    ("abc", "abc", 0), ("abc", "xbcd", 2)):
            with self.subTest(want=want, got=got):
                self.assertEqual(compare.edits(want, got), expected)


class CommandTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        for name, cues in (("ko.vtt", KO), ("zh.vtt", ZH)):
            self.write(name, "WEBVTT\n\n" + "\n".join(
                f"10:{40 + int(start)}.000 --> 10:{40 + int(end)}.000\n"
                f"{words}\n"
                for start, end, words in cues if end < 20))

    def write(self, name, text):
        (self.dir / name).write_text(text, encoding="utf-8")

    def run_tool(self, *options):
        """The report; every socket is forbidden while it is made."""
        with mock.patch.object(socket, "socket",
                               side_effect=AssertionError("network used")), \
                contextlib.redirect_stdout(io.StringIO()):
            compare.main([str(self.dir / "out.jsonl"),
                          "--ko", str(self.dir / "ko.vtt"),
                          "--zh", str(self.dir / "zh.vtt"),
                          "--out-dir", str(self.dir / "out"), *options])
        (path,) = (self.dir / "out").iterdir()
        return path.read_text(encoding="utf-8")

    def test_cut_out_audio(self):
        rows = [{**row, "speaker": "AB"[i % 2], "latency_ms": 100 * (i + 1)}
                for i, row in enumerate(as_output(KO, ZH)) if row["end"] < 20]
        self.write("out.jsonl", "\n".join(
            json.dumps(row, ensure_ascii=False) for row in rows))
        text = self.run_tool("--offset", "10:40", "--start", "10:40",
                             "--end", "11:00")
        self.assertIn("| 原文 CER（越低越好，可能超過 100%） | 0% |", text)
        self.assertIn("| 譯文相似度（字面，越高越好） | 100% |", text)
        self.assertIn("400／500／600 ms（6 句）", text)
        self.assertIn("換人 5 次", text)

    def test_broken_output_is_no_report(self):
        for line in ("not json", '{"start": 1, "end": 2}', "[]",
                     '{"start": 2, "end": 1, "source": "x"}'):
            self.write("out.jsonl", line)
            with self.subTest(line=line), self.assertRaises(SystemExit):
                self.run_tool()
        self.assertFalse((self.dir / "out").exists())


if __name__ == "__main__":
    unittest.main()
