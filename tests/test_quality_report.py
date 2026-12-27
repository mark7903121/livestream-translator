"""Tests for the offline quality report (no models, no network). All
sentences are made up, see examples/eval/."""
import contextlib
import io
import socket
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import learning_report as report  # noqa: E402
import quality_report as quality  # noqa: E402

EXAMPLES = ROOT / "examples" / "eval"
LOG = EXAMPLES / "sample.jsonl"
SUBS = EXAMPLES / "sample.ko.vtt"
WINDOW = EXAMPLES / "sample-window.txt"


def rec(corrected, translated, t=0, lang="ko", v="m"):
    return {"t": t, "lang": lang, "draft": corrected, "corrected": corrected,
            "translated": translated, "v": v}


class TranslationTest(unittest.TestCase):
    def test_numbers(self):
        for source, translated, expected in (
                ("435 나왔어요", "出現了435", ([435], [])),
                ("435 나왔어요", "出現了四百三十五", ([435], [])),
                ("3시에 만나요", "三點見", ([3], [])),
                ("435 나왔어요", "出現了453", ([435], [435])),  # swapped
                ("3만 명이 왔어요", "來了三萬人", ([], []))):
            with self.subTest(source=source, translated=translated):
                self.assertEqual(
                    quality.missing_numbers(source, translated), expected)

    def test_names(self):
        self.assertEqual(quality.missing_names("채원이가 왔어요", "采源來了"),
                         (["采源"], []))
        self.assertEqual(quality.missing_names("채원이가 왔어요", "彩元來了"),
                         (["采源"], ["采源"]))
        self.assertEqual(quality.missing_names("연주하는 사람", "演奏的人"),
                         ([], []))

    def test_good_translations_pass(self):
        for source, translated in (
                ("오늘 정말 즐거웠어요", "今天真的很開心"),
                ("ㅋㅋㅋ 진짜 웃겨요", "哈哈哈，真好笑"),
                ("붐팔라 챌린지 해 주세요", "請跳 BOOMPALA 挑戰")):
            with self.subTest(source=source):
                self.assertEqual(
                    quality.find_problems(rec(source, translated)), [])

    def test_each_problem_is_found(self):
        for source, translated, problem in (
                ("오늘 정말 즐거웠어요", "今天很很很很很很開心", "repeat"),
                ("오늘 정말 즐거웠어요", "譯文：今天很開心", "leak"),
                ("오늘 정말 즐거웠어요", "今天真的很开心", "simplified"),
                ("오늘 정말 즐거웠어요", "오늘 정말 즐거웠어요", "echo"),
                ("맛있어요", "昨天我們一起去了海邊玩，這個很好吃", "long")):
            with self.subTest(problem=problem):
                self.assertEqual(
                    quality.find_problems(rec(source, translated)), [problem])

    def test_translation_of_the_previous_sentence(self):
        first = rec("오늘 날씨가 좋네요", "今天天氣真好", t=100)
        other = "저녁에 떡볶이 먹었어요"
        self.assertEqual(quality.find_problems(
            rec(other, "今天天氣真好", t=105), first), ["same"])
        self.assertEqual(quality.find_problems(
            rec(other, "今天天氣真好", t=500), first), [])
        self.assertEqual(quality.find_problems(
            {**first, "t": 105}, first), [])  # really said twice

    def test_versions_are_counted_apart(self):
        totals, _findings = quality.score([
            rec("좋아요", "很好", v="old"), rec("좋아요", "", v="new"),
            rec("你好", "你好", lang="zh", v="new")])
        self.assertEqual(list(totals), ["old", "new"])
        self.assertEqual(totals["new"]["sentences"], 1)
        self.assertEqual(totals["new"]["empty"], 1)


class ExampleTest(unittest.TestCase):
    def setUp(self):
        self.records = report.load_log(LOG)
        self.cues = report.parse_cues(SUBS.read_text(encoding="utf-8"))

    def test_quality(self):
        totals, findings = quality.score(self.records)
        count = totals["made-up-example"]
        self.assertEqual((count["sentences"], count["translated"]), (10, 9))
        self.assertEqual((count["numbers_kept"], count["numbers_said"]), (2, 3))
        self.assertEqual((count["names_kept"], count["names_said"]), (1, 2))
        self.assertEqual(Counter(name for name, _rec, _detail in findings),
                         Counter(["leak", "number", "simplified", "name",
                                  "repeat", "empty"]))

    def test_coverage(self):
        found, missed, short = quality.coverage(self.records, self.cues)
        self.assertEqual((found, short), (9, 1))
        self.assertEqual([cue[2] for cue, _around in missed],
                         ["내일은 비가 온다고 했어요",  # not in the log
                          "마지막 곡 들려 드릴게요"])  # not translated

    def test_part_that_was_not_played_is_no_miss(self):
        later = [(600.0, 603.0, "여기는 아직 보지 않은 부분이에요")]
        self.assertEqual(quality.coverage(self.records, self.cues + later),
                         quality.coverage(self.records, self.cues))

    def test_jump_in_the_video_is_no_miss(self):
        # The viewer skipped from 0:37 to 0:50 of the video.
        records = [r if r["t"] < 1_700_000_050 else {**r, "t": r["t"] - 13}
                   for r in self.records]
        missed = quality.coverage(records, self.cues)[1]
        self.assertEqual([cue[2] for cue, _around in missed],
                         ["마지막 곡 들려 드릴게요"])

    def test_latency(self):
        stages = quality.latencies(WINDOW.read_text(encoding="utf-8"))
        self.assertEqual(stages["合計"], [383, 535, 800])
        self.assertEqual(stages["HY-MT"], [120, 240])  # not the cache hit


class CommandTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)

    def run_tool(self, *files):
        """The report; every socket is forbidden while it is made."""
        out = self.dir / "out"
        with mock.patch.object(socket, "socket",
                               side_effect=AssertionError("network used")), \
                contextlib.redirect_stdout(io.StringIO()):
            quality.main([*map(str, files), "--out-dir", str(out)])
        (path,) = out.iterdir()
        return path.read_text(encoding="utf-8")

    def test_all_files_in_any_order(self):
        before = [path.read_bytes() for path in (LOG, SUBS, WINDOW)]
        text = self.run_tool(WINDOW, SUBS, LOG)
        self.assertIn("| 數字保留率 | 2/3（67%） |", text)
        self.assertIn("- 漏句率（估計）：2/11（18%）", text)
        self.assertIn("| 合計 | 3 | 535 ms | 535 ms | 800 ms |", text)
        self.assertIn("最多漏 1/4（25%）", text)
        self.assertEqual(
            [path.read_bytes() for path in (LOG, SUBS, WINDOW)], before)

    def test_log_alone_is_enough(self):
        text = self.run_tool(LOG)
        self.assertIn("沒有給字幕檔", text)
        self.assertIn("沒有給視窗文字檔", text)

    def test_unusable_extra_files_are_explained(self):
        subs = self.dir / "other.vtt"
        subs.write_text("WEBVTT\n\n00:01.000 --> 00:02.000\n다른 영상이에요\n",
                        encoding="utf-8")
        window = self.dir / "empty.txt"
        window.write_text("nothing here", encoding="utf-8")
        text = self.run_tool(LOG, subs, window)
        self.assertEqual(text.count("**沒有結果**"), 2)
        self.assertIn("only 0 sentences", text)
        self.assertIn("| 數字保留率 |", text)

    def test_wrong_files_stop_without_a_report(self):
        empty = self.dir / "empty.jsonl"
        empty.write_text("", encoding="utf-8")
        for files in ([empty], [LOG, LOG], [LOG, self.dir / "missing.vtt"],
                      [ROOT / "README.md"]):
            with self.subTest(files=files), self.assertRaises(SystemExit):
                self.run_tool(*files)
        self.assertFalse((self.dir / "out").exists())


if __name__ == "__main__":
    unittest.main()
