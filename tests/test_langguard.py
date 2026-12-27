"""Misheard-language and gibberish rules (no models)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from glossary import script_lang  # noqa: E402
from langguard import (GARBLED, is_translit_repeat, same_words,  # noqa: E402
                       suspect_reason)


def reason(text, label):
    return suspect_reason(text, script_lang(text, label))


class TestSuspectReason(unittest.TestCase):
    def test_reported_cases(self):
        for text, label, want in (
            ("去christma今有", "zh", "mixed"),
            ("Elfader, der elfader", "en", "foreign"),
            ("자료 아려 야 맞아", "ko", "salad"),
            ("啊原嚟咩", "yue", "cantonese"),
            ("我你有做啲期啊", "yue", "cantonese"),
        ):
            self.assertEqual(reason(text, label), want, text)
            self.assertIn(want, GARBLED)
        for text in ("おー!オマロ?オマロ?オマロ?", "おー!オマロ? おー!オマロ? おー!オマロ?",
                     "オマロオマロオマロ"):
            self.assertEqual(reason(text, "ja"), "chant", text)
        self.assertNotIn("chant", GARBLED)

    def test_reported_good_cases(self):
        for text, label in (
            ("죄송합니다", "ko"), ("맞아 말아라", "ko"),
            ("Ah, no, Nightmare Before", "en"), ("啊", "yue"),
            ("내가 좋아하는 느낌? 그거 그거 그거 그거", "ko"),
        ):
            self.assertEqual(reason(text, label), "", text)

    def test_short_words_and_interjections(self):
        for text in ("啊", "啊！", "嗯嗯", "哈哈哈", "네", "아", "はい", "えっ", "ok",
                     "OK!", "Oh my god", "ㅋㅋㅋ", "ㅠㅠ", "435", "...", ""):
            for label in ("ko", "ja", "en", "zh", "yue", "auto"):
                self.assertEqual(reason(text, label), "", (text, label))

    def test_chinese_characters_only_call_for_a_second_opinion(self):
        for text, label in (("我們開始了", "zh"), ("你好", "yue"), ("沒關係", "ko"),
                            ("大丈夫", "ja"), ("去Starbucks", "zh")):
            self.assertIn(reason(text, label), ("han", ""), text)
        self.assertEqual(reason("我們開始了", "zh"), "han")
        self.assertEqual(reason("沒關係", "ko"), "han")
        self.assertNotIn("han", GARBLED)

    def test_other_scripts(self):
        for text in ("Спасибо большое", "ขอบคุณค่ะ", "شكرا"):
            self.assertEqual(reason(text, "auto"), "other_script", text)

    def test_real_sentences_pass(self):
        for text, label in (
            ("나 이거 왜 안 돼", "ko"), ("야 이거 봐 봐", "ko"),
            ("어제 그 뭐 야 그거", "ko"), ("말都 되잖아", "ko"),
            ("BOOMPALA 챌린지 최고", "ko"), ("사쿠라! 사쿠라! 사쿠라!", "ko"),
            ("カズハ!カズハ!カズハ!", "ja"), ("アップでね、公開する、ケーキ", "ja"),
            ("ケーキ、ケーキ", "ja"), ("LE SSERAFIM in Las Vegas", "en"),
            ("la la la", "en"), ("I love this café", "en"),
            ("So cute 最高", "en"),
            ("He told me ich liebe dich at the end of the show", "en"),
        ):
            self.assertEqual(reason(text, label), "", text)

    def test_edge_cases_that_used_to_be_hidden(self):
        for text, label in (
            # 야 after a name or an ordinary word, or in a longer sentence
            ("은채 야 이거 봐", "ko"), ("내꺼 야 손 대지 마", "ko"),
            ("나 오늘 추워 야 문 좀 닫아", "ko"),
            # one Cantonese character in a Korean or Japanese sentence
            ("今日は唔楽しかった", "ja"), ("오늘 啲 재미있었어", "ko"),
            ("唔...", "yue"), ("明日live", "ja"),
            ("Hermès bag", "en"), ("crème brûlée", "en"), ("Déjà vu", "en"),
        ):
            self.assertEqual(reason(text, label), "", text)
        self.assertEqual(reason("今天live開始", "zh"), "han")

    def test_garbled_text_is_still_found(self):
        for text, label, want in (
            ("唔好意思", "yue", "cantonese"), ("去咗shopping", "yue", "cantonese"),
            ("啊原嚟咩ね", "yue", "cantonese"), ("schön und gut", "en", "foreign"),
            ("去lives今有", "zh", "mixed"),
        ):
            self.assertEqual(reason(text, label), want, text)


class TestSameWords(unittest.TestCase):
    def test_same_words(self):
        self.assertTrue(same_words("我們開始了", "我们开始啦。"))
        self.assertFalse(same_words("我們開始了", "謝謝觀看"))


class TestTranslitRepeat(unittest.TestCase):
    def test_spelled_out_by_sound(self):
        for source, out in (
            ("おー!オマロ?オマロ?オマロ?", "哦！歐馬羅？歐馬羅？歐馬羅？"),
            ("오마로 오마로 오마로", "歐馬羅歐馬羅歐馬羅"),
        ):
            self.assertTrue(is_translit_repeat(source, out), out)

    def test_translated_repeats_stay(self):
        for source, out in (
            ("내가 좋아하는 느낌? 그거 그거 그거 그거",
             "我所喜歡的感覺是什麼？就是那個那個那個"),
            ("アンコール!アンコール!アンコール!", "安可！安可！安可！"),
            ("사쿠라! 사쿠라! 사쿠라!", "Sakura！Sakura！Sakura！"),
            ("카즈하! 카즈하! 카즈하!", "一葉！一葉！一葉！"),
            ("하하하하하", "哈哈哈哈哈"), ("오마로", "歐馬羅"),
            ("티라미수! 티라미수! 티라미수!", "提拉米蘇！提拉米蘇！提拉米蘇！"),
        ):
            self.assertFalse(is_translit_repeat(source, out), out)


if __name__ == "__main__":
    unittest.main()
