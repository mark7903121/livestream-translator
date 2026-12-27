"""Tests for the offline learning reports (no models, no network). All
sentences are made up; no real learning log or subtitle file is used."""
import contextlib
import io
import json
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import learning_report as report  # noqa: E402


def rec(draft, corrected, translated="譯文", t=0, lang="ko", v="m"):
    return {"t": t, "lang": lang, "draft": draft, "corrected": corrected,
            "translated": translated, "v": v}


SAID = ["오늘 공연 정말 재미있었어요", "다음 주에 일본으로 출발합니다",
        "붐팔라 챌린지 같이 해 주세요", "저녁에는 떡볶이를 먹었어요",
        "여러분 조심히 들어가세요", "내년에도 꼭 다시 만나요"]
VTT = "WEBVTT\n\nNOTE made up\n\n" + "\n".join(
    f"{i + 1}\n00:{i:02d}:10.000 --> 00:{i:02d}:14.000\n<v A>{text}</v>\n"
    for i, text in enumerate(SAID))
# Logged 2 s after the end of each cue. One name is misheard by Whisper.
LOG = [rec(text, text.replace("붐팔라", "봄팔라"), t=1_000_016 + 60 * i)
       for i, text in enumerate(SAID)]


class MineTest(unittest.TestCase):
    def test_alias_needs_two_different_sentences(self):
        once = rec("붐팔라는 신나요", "봄팔라는 신나요")
        self.assertEqual(report.mine([once, once])[0], [])
        aliases = report.mine([once, rec("우리 봄팔라 연습했어요",
                                         "우리 봄팔라 연습했어요")])[0]
        self.assertEqual(len(aliases), 1)
        name, examples, confirmed = aliases[0]
        self.assertEqual(name, ("봄팔라", "붐팔라", "BOOMPALA"))
        self.assertEqual((len(examples), confirmed), (2, 1))

    def test_glossary_terms_and_fillers_are_no_candidates(self):
        self.assertEqual(
            report.unknown_words("진짜 채원이가 붐팔라는 Sakura랑 LE SSERAFIM"),
            set())
        self.assertIsNone(report.similar_term("붐팔라"))
        self.assertIsNone(report.similar_term("떡볶이"))

    def test_words_the_draft_missed_come_first(self):
        words = report.mine([
            rec("두쫀쿠 떡볶이 하나", "두쫀쿠 떡볶이 하나"),
            rec("두 좀 떡볶이 둘", "두쫀쿠가 떡볶이 둘"),
            rec("도전 떡볶이 셋", "두쫀쿠 떡볶이 셋"),
        ])[1]
        self.assertEqual([(name, missed) for name, _ex, missed in words],
                         [(("ko", "두쫀쿠"), 2), (("ko", "떡볶이"), 0)])

    def test_conflicts_only_within_one_version(self):
        src = "이거 맛있어요"
        records = [rec(src, src, "這個很好吃", v="a"),
                   rec(src, src, "這很美味", v="b")]
        self.assertEqual(report.mine(records)[2], [])
        records.append(rec(src, src, "好吃耶", v="a"))
        conflicts = report.mine(records)[2]
        self.assertEqual([variants for _src, variants in conflicts],
                         [["這個很好吃", "好吃耶"]])


class SubtitleTest(unittest.TestCase):
    def test_parse_vtt_and_srt(self):
        self.assertEqual(report.parse_cues(VTT)[0], (10.0, 14.0, SAID[0]))
        self.assertEqual(len(report.parse_cues(VTT)), len(SAID))
        srt = ("1\n01:00:01,500 --> 01:00:03,000\n안녕 &amp;\n여러분\n\n"
               "2\n01:00:04,000 --> 01:00:05,000\n[음악]\n")
        self.assertEqual(report.parse_cues(srt),
                         [(3601.5, 3603.0, "안녕 & 여러분")])
        self.assertEqual(report.parse_cues("WEBVTT\n\n01:02.500 --> 01:03.000"
                                           "\n네\n"), [(62.5, 63.0, "네")])

    def test_error_rate_ignores_the_text_around(self):
        self.assertEqual(report.error_rate("가나다라마", "나다라"), 0)
        self.assertEqual(report.error_rate("가나다라마", "나바라"), 1 / 3)
        self.assertEqual(report.error_rate("가나", ""), 1)

    def test_draft_and_correction_are_scored(self):
        result = report.evaluate(LOG, report.parse_cues(VTT))
        self.assertEqual((result["anchors"], result["placed"]), (6, 6))
        self.assertEqual(len(result["rows"]), 6)
        worse = [row[0]["corrected"] for row in result["rows"]
                 if row[3] > row[2]]
        self.assertEqual(worse, [LOG[2]["corrected"]])
        self.assertEqual(result["terms"], {"BOOMPALA": [1, 1, 0]})
        self.assertEqual([m[0] for m in result["missed"]], ["BOOMPALA"])

    def test_other_videos_in_the_log_are_left_out(self):
        other = [rec("전혀 다른 방송 이야기예요", "전혀 다른 방송 이야기예요",
                     t=2_000_000 + i) for i in range(9)]
        result = report.evaluate(LOG + other, report.parse_cues(VTT))
        self.assertEqual((result["records"], result["placed"]), (15, 6))

    def test_stops_with_the_reason_when_nothing_lines_up(self):
        cues = report.parse_cues(VTT)
        for records, subtitles, reason in (
                (LOG, [], "no subtitles"),
                (LOG[:3], cues, "only 3 sentences"),
                ([rec("hi", "hi", t=1, lang="en")], cues, "no 'ko'")):
            with self.assertRaisesRegex(ValueError, reason):
                report.evaluate(records, subtitles)


class CommandTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.log = self.dir / "learning.jsonl"
        self.log.write_text("not json\n[]\n" + "".join(
            json.dumps(r, ensure_ascii=False) + "\n" for r in LOG),
            encoding="utf-8")
        self.subs = self.dir / "replay.ko.vtt"
        self.subs.write_text(VTT, encoding="utf-8")

    def run_tool(self, *args):
        """Runs the command with every socket forbidden."""
        with mock.patch.object(socket, "socket",
                               side_effect=AssertionError("network used")), \
                contextlib.redirect_stdout(io.StringIO()):
            report.main(["--log", str(self.log),
                         "--out-dir", str(self.dir / "out"), *args])

    def test_only_adds_reports(self):
        inputs = [self.log, self.subs, ROOT / "backend" / "glossary.json",
                  ROOT / "extension" / "glossary.js"]
        before = [path.read_bytes() for path in inputs]
        self.run_tool("mine")
        self.run_tool("eval", "--subs", str(self.subs))
        self.assertEqual([path.read_bytes() for path in inputs], before)
        mined, evaluated = sorted((self.dir / "out").iterdir())
        self.assertIn("沒有套用任何東西", mined.read_text(encoding="utf-8"))
        text = evaluated.read_text(encoding="utf-8")
        self.assertIn("| BOOMPALA | 1 | 1 | 0 |", text)
        self.assertIn("不要據此下結論", text)

    def test_no_report_without_data(self):
        with self.assertRaises(SystemExit):
            self.run_tool("eval", "--subs", str(self.dir / "missing.vtt"))
        self.log.write_text("", encoding="utf-8")
        with self.assertRaises(SystemExit):
            self.run_tool("mine")
        self.assertFalse((self.dir / "out").exists())


if __name__ == "__main__":
    unittest.main()
