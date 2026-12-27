"""Repeat, Simplified Chinese, fragment and drop-counter tests (no models)."""
import contextlib
import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

import drops  # noqa: E402
import textguard  # noqa: E402
from textguard import (collapse_repeats, is_laughter, join_fragments,  # noqa: E402
                       looks_unfinished, to_traditional)


class TestRepeats(unittest.TestCase):
    def test_reported_case_is_not_shown(self):
        self.assertEqual(collapse_repeats("拿击击击击击击"), "")
        self.assertEqual(collapse_repeats("拿擊擊擊擊擊擊"), "")

    def test_whole_sentence_repeats_are_not_shown(self):
        for text in ("감사합니다 감사합니다 감사합니다 감사합니다 감사합니다",
                     "學校學校學校學校", "公開、公開、公開、公開、公開"):
            self.assertEqual(collapse_repeats(text), "", text)

    def test_local_repeats_are_folded(self):
        for text, want in (
            ("今天要拿击击击击击击給你們看", "今天要拿击給你們看"),
            ("這個真的真的真的真的非常非常好吃喔", "這個真的非常非常好吃喔"),
            ("오늘 무대 무대 무대 무대 무대 정말 재미있었어요",
             "오늘 무대 정말 재미있었어요"),
        ):
            self.assertEqual(collapse_repeats(text), want)

    def test_laughter_and_interjections_only_capped(self):
        for text, want in (
            ("ㅋㅋㅋ", "ㅋㅋㅋ"), ("哈哈哈", "哈哈哈"), ("www", "www"),
            ("ㅋ" * 30, "ㅋ" * 5), ("哈" * 12, "哈" * 5), ("w" * 9, "w" * 5),
            ("네네네네네네네네", "네네네네네"),
            ("hahahahahaha", "hahaha"),
            ("아니 아니 아니 아니 아니 왜요", "아니 아니 아니 왜요"),
        ):
            self.assertEqual(collapse_repeats(text), want)

    def test_ordinary_text_and_numbers_untouched(self):
        for text in ("사쿠라! 사쿠라! 사쿠라!", "1000000", "조회수 55555 나왔어요",
                     "Mississippi", "很好很好", "안녕하세요 피어나 여러분",
                     "アップでね、公開する、ケーキ", ""):
            self.assertEqual(collapse_repeats(text), text)

    def test_things_people_really_repeat_survive(self):
        for text, want in (
            ("왜 왜 왜 왜 왜", "왜 왜 왜 왜 왜"),
            ("안 돼 안 돼 안 돼 안 돼 안 돼", "안 돼 안 돼 안 돼"),
            ("좋아요 좋아요 좋아요 좋아요 좋아요", "좋아요 좋아요 좋아요"),
            ("そうそうそうそう", "そうそうそう"),
            ("待って待って待って待って", "待って待って待って"),
            ("wait wait wait wait wait", "wait wait wait"),
            ("加油加油加油加油", "加油加油加油"),
            ("ahahahaha", "ahahaha"), ("흐" * 7, "흐" * 5),
            ("라라라라라라", "라라라라라"),
            # Doubled words, not nonsense.
            ("두근두근두근두근", "두근두근두근"),
            ("ドキドキドキドキ", "ドキドキドキ"),
            ("두근두근 두근두근 두근두근", "두근두근 두근두근 두근두근"),
            ("謝謝，謝謝，謝謝", "謝謝，謝謝，謝謝"),
            ("謝謝，謝謝，謝謝大家", "謝謝，謝謝，謝謝大家"),
            # Names are chanted.
            ("사쿠라 사쿠라 사쿠라 사쿠라 사쿠라", "사쿠라 사쿠라 사쿠라"),
        ):
            self.assertEqual(collapse_repeats(text), want)

    def test_loops_are_still_not_shown(self):
        for text in (" ".join(["홍은채"] * 20), "오마로오마로오마로오마로",
                     "Thank you. " * 6, "謝謝觀看謝謝觀看謝謝觀看謝謝觀看"):
            self.assertEqual(collapse_repeats(text), "", text)

    def test_keep_returns_the_folded_text(self):
        self.assertEqual(collapse_repeats("那個那個那個那個"), "")
        self.assertEqual(collapse_repeats("那個那個那個那個", keep=True), "那個")

    def test_is_laughter(self):
        for text in ("ㅋㅋㅋ", "哈哈哈！", "wwww", "ha ha ha", "하하하",
                     "Ahahaha", "아하하하", "크크크크", "hehehe"):
            self.assertTrue(is_laughter(text), text)
        for text in ("하지 마", "はは", "ㅋㅋㅋ 진짜", "哈囉", "", "아 해",
                     "히어로", "hey hey hey"):
            self.assertFalse(is_laughter(text), text)


class TestTraditional(unittest.TestCase):
    def test_table_is_clean(self):
        pairs = textguard._S2T_PAIRS.split()
        self.assertTrue(all(len(p) == 2 and p[0] != p[1] for p in pairs))
        self.assertEqual(len({p[0] for p in pairs}), len(pairs))
        # Converting twice must not change anything.
        self.assertFalse({p[0] for p in pairs} & {p[1] for p in pairs})

    def test_required_characters(self):
        for simple, traditional in (
            ("击", "擊"), ("这个", "這個"), ("我们", "我們"), ("什么", "什麼"),
            ("为", "為"), ("还没", "還沒"), ("说话", "說話"), ("听见", "聽見"),
            ("过时", "過時"), ("现在", "現在"), ("再来", "再來"), ("去", "去"),
            ("对", "對"), ("开关", "開關"), ("让给谁", "讓給誰"),
        ):
            self.assertEqual(to_traditional(simple), traditional)

    def test_context_characters(self):
        for simple, traditional in (
            ("这里", "這裡"), ("在家里", "在家裡"), ("里面", "裡面"),
            ("然后", "然後"), ("三天后", "三天後"), ("后来", "後來"),
            ("发现", "發現"), ("头发", "頭髮"), ("染发", "染髮"),
            ("出发", "出發"), ("干嘛", "幹嘛"), ("干杯", "乾杯"),
            ("饼干", "餅乾"), ("几个", "幾個"), ("准备", "準備"),
            ("没关系", "沒關係"), ("重复", "重複"), ("恢复", "恢復"),
            ("看着", "看著"),
            ("标准", "標準"), ("精准", "精準"), ("梦里", "夢裡"),
            ("属于", "屬於"), ("收获", "收穫"), ("一见钟情", "一見鍾情"),
            ("留长发", "留長髮"), ("称赞同学", "稱讚同學"),
            # 發, although 長, 理 or 金 comes before it.
            ("队长发了照片", "隊長發了照片"), ("经理发的", "經理發的"),
            ("奖金发了", "獎金發了"),
        ):
            self.assertEqual(to_traditional(simple), traditional)

    def test_frequent_characters_that_used_to_slip_through(self):
        for simple, traditional in (
            ("当然", "當然"), ("东西", "東西"), ("专辑", "專輯"), ("这种", "這種"),
            ("毕业", "畢業"), ("介绍", "介紹"), ("圣诞快乐", "聖誕快樂"),
            ("颁奖", "頒獎"), ("原谅", "原諒"), ("娱乐", "娛樂"), ("拥抱", "擁抱"),
            ("骄傲", "驕傲"), ("祝贺", "祝賀"), ("年龄", "年齡"), ("状态", "狀態"),
        ):
            self.assertEqual(to_traditional(simple), traditional)

    def test_traditional_text_untouched(self):
        for text in ("三公里的里程", "鄰里與里長", "皇后和太后", "天后",
                     "不要干涉也不要干擾", "若干部分", "茶几", "批准",
                     "采源和一葉", "姓朴的台灣人只吃麵", "相關系統", "拮据",
                     "強制作業", "什麼時候開始的？", "宿舍不得進入", "影后封后",
                     "窗明几淨", "抑制作用", "編制作業", "放松鼠回去",
                     "獲准時再說", "潛水准許證"):
            self.assertEqual(to_traditional(text), text)


class TestFragments(unittest.TestCase):
    def test_unfinished(self):
        for lang, text in (
            ("ko", "많이 열심히 했으니까 원래 435"),  # reported case 4
            ("ko", "제가 어제 했으니까."), ("ko", "밥을 먹고"),
            ("ja", "行きたいけど"), ("ja", "ケーキを食べて。"),
            ("en", "I was going to"),
        ):
            self.assertTrue(looks_unfinished(text, lang), text)

    def test_finished(self):
        for lang, text in (
            ("ko", "안녕하세요."), ("ko", "진짜 최고"), ("ko", "뭐 했으니까?"),
            # Reported case 1 has no connective ending: not merged.
            ("ko", "어제 열심히 배우는 학교"),
            ("ja", "こんにちは"), ("ja", "ちょっと"),
            ("ja", "アップでね、公開する、ケーキ"),
            ("en", "Thank you."), ("zh", "然後"), ("ko", ""),
        ):
            self.assertFalse(looks_unfinished(text, lang), text)

    def test_join(self):
        self.assertEqual(join_fragments("했으니까.", "괜찮아요.", "ko"),
                         "했으니까 괜찮아요.")
        self.assertEqual(join_fragments("行きたいけど。", "行けない。", "ja"),
                         "行きたいけど行けない。")


class TestDrops(unittest.TestCase):
    def setUp(self):
        drops.summary("", total=True)  # clear what other tests counted

    def capture(self, action):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            action()
        return out.getvalue()

    def test_summary_counts_and_resets(self):
        log = self.capture(lambda: drops.drop("mt_echo", "retrying"))
        self.assertEqual(log, "[drop] reason=mt_echo (retrying)\n")
        drops.note("segments", 3)
        for ms in (500, 600, 700):
            drops.latency(ms)
        line = drops.summary("60 s")
        for part in ("[summary 60 s]", "segments 3", "drops: mt_echo 1",
                     "median 600 ms"):
            self.assertIn(part, line)
        self.assertEqual(drops.summary("60 s"), "")

    def test_repeated_reason_does_not_flood_the_window(self):
        log = self.capture(
            lambda: [drops.drop("vad_too_short") for _ in range(50)])
        self.assertEqual(len(log.splitlines()), drops.MAX_LINES)
        self.assertIn("vad_too_short 50", drops.summary(""))

    def count(self, **counts):
        def add():
            for reason, times in counts.items():
                for _ in range(times):
                    drops.drop(reason)
        self.capture(add)

    def test_reported_summary_with_estimate(self):
        drops.note("segments", 7)
        drops.note("corrected_sent", 7)
        self.count(vad_too_short=4, draft_suspect=1, ui_chrome_echo=1)
        line = drops.summary("60 s")
        # Clicks are listed, but are no missed sentences.
        self.assertIn("estimate: corrected 7/7 segments, "
                      "missed at most 0/7 (0%)", line)
        self.assertIn("| vad_too_short 4 (not in the estimate)", line)
        self.assertIn("drops: draft_suspect 1, ui_chrome_echo 1 |", line)

    def test_never_shown_is_only_counted_when_the_reason_is_unknown(self):
        drops.note("segments", 10)
        self.count(suspect_lost=2, short_unclear=1, ui_never_shown=4)
        line = drops.summary("60 s")
        self.assertIn("ui_never_shown_known 3 |", line)
        self.assertIn("short_unclear 1, suspect_lost 2, ui_never_shown 1 |",
                      line)
        self.assertIn("missed at most 4/10 (40%)", line)

    def test_never_shown_reported_after_the_next_summary(self):
        drops.note("segments", 5)
        self.count(short_unclear=1)
        self.assertIn("missed at most 1/5", drops.summary("60 s"))
        drops.note("segments", 5)
        self.count(ui_never_shown=1)
        line = drops.summary("60 s")
        self.assertIn("ui_never_shown_known 1 | drops: none", line)
        self.assertIn("missed at most 0/5", line)
        # Matched once: another one is a loss of its own.
        drops.note("segments", 5)
        self.count(ui_never_shown=1)
        line = drops.summary("end of session", total=True)
        self.assertIn("drops: ui_never_shown 1", line)
        self.assertIn("whole session: corrected 0/15 segments, "
                      "missed at most 2/15", line)

    def test_estimate_counts_no_sentence_twice(self):
        drops.note("segments", 10)
        self.count(suspect_lost=2, ui_never_shown=2, draft_no_text=1)
        self.assertIn("missed at most 3/10 (30%)", drops.summary("60 s"))

    def test_last_summary_covers_the_whole_session(self):
        for _ in range(2):
            drops.note("segments", 5)
            drops.note("corrected_sent", 5)
            self.assertNotIn("whole session", drops.summary("60 s"))
        self.assertIn("whole session: corrected 10/10 segments, "
                      "missed at most 0/10 (0%)",
                      drops.summary("end of session", total=True))
        self.assertEqual(drops.summary("end of session", total=True), "")

    def test_share_of_early_answers_that_were_used(self):
        for _ in range(2):
            drops.note("segments")
            drops.note("speculative_started", 5)  # one is still running
            drops.note("speculative_adopted", 3)
            drops.note("speculative_discarded")
            line = drops.summary("60 s")
            for part in ("speculative_started 5", "speculative_discarded 1",
                         "| speculative adopted 3/4 (75%) |"):
                self.assertIn(part, line)
        self.assertIn("speculative adopted 6/8 (75%)",
                      drops.summary("end of session", total=True))
        drops.note("segments")
        self.assertNotIn("speculative", drops.summary("60 s"))

    def test_first_draft_latency(self):
        for ms in (900, 1100, 1300):
            drops.draft_latency(ms)
        drops.note("drafts_sent", 3)
        self.assertIn("first draft median 1100 ms after speech starts",
                      drops.summary("60 s"))

    def test_extension_reasons_are_validated(self):
        def report():
            for reason in ("ui_never_shown", "ui_late_draft", "evil\ntext",
                           "ui_" + "x" * 99, None, 5):
                drops.from_extension(reason)
        log = self.capture(report)
        self.assertEqual(log, "[drop] reason=ui_never_shown\n")
        line = drops.summary("")
        self.assertIn("ui_late_draft 1 | drops: ui_never_shown 1", line)


if __name__ == "__main__":
    unittest.main()
