"""Glossary parity and Korean word-boundary tests (no models needed)."""
import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from glossary import (POST_REPLACE, PRE_REPLACE, apply_replacements,  # noqa: E402
                      script_lang, strip_stray_script)

SOURCE = json.loads(
    (ROOT / "backend" / "glossary.json").read_text(encoding="utf-8"))


def pre(text):
    return apply_replacements(text, PRE_REPLACE)


class TestParity(unittest.TestCase):
    def test_backend_loads_json(self):
        self.assertEqual(sorted(PRE_REPLACE),
                         sorted(tuple(p) for p in SOURCE["pre"]))
        self.assertEqual(sorted(POST_REPLACE),
                         sorted(tuple(p) for p in SOURCE["post"]))

    def test_extension_copy_matches_json(self):
        # Also covered by test_glossary.mjs; repeated here so a missing
        # Node.js install cannot hide a difference.
        js = (ROOT / "extension" / "glossary.js").read_text(encoding="utf-8")

        def pairs(name):
            body = js.split(f"export const {name} = [", 1)[1].split("\n];", 1)[0]
            return [[json.loads(a), json.loads(b)] for a, b in re.findall(
                r'^\s*\[("(?:[^"\\]|\\.)*"), ("(?:[^"\\]|\\.)*")\],$',
                body, re.M)]

        self.assertEqual(pairs("PRE_REPLACE"),
                         SOURCE["pre"] + SOURCE["pre_extension_only"])
        self.assertEqual(pairs("POST_REPLACE"), SOURCE["post"])
        self.assertIn(f'KO_SUFFIX = "{SOURCE["ko_suffix"]}";', js)
        rules = js.split("export const NOT_BEFORE = {", 1)[1].split("\n};", 1)[0]
        self.assertEqual(json.loads("{" + rules.rstrip().rstrip(",") + "}"),
                         SOURCE["not_before"])

    def test_no_contradictions(self):
        for name in ("pre", "post"):
            terms = [src for src, _dst in SOURCE[name]]
            self.assertEqual(len(terms), len(set(terms)), name)
        known = {src for src, _dst in SOURCE["pre"] + SOURCE["post"]}
        self.assertLessEqual(set(SOURCE["not_before"]), known)


class TestVariants(unittest.TestCase):
    def test_one_subtitle_form_per_name(self):
        for want, variants in (
            ("采源", "김채원 채원 쌈무 キムチェウォン チェウオン Chae-won "
                   "Kim_Chaewon 彩源 蔡源"),
            ("Sakura", "미야와키사쿠라 꾸라 サクラ さくら 宮脇サクラ 宮脇咲良 "
                       "咲良 Miyawaki_Sakura"),
            ("允真", "허윤진 제니퍼 ホ・ユンジン Huh_Yunjin Yun-jin 允珍"),
            ("一葉", "나카무라카즈하 나카무라_가즈하 가즈하 카주하 中村カズハ カズハ "
                   "Nakamura_Kazuha"),
            ("恩採", "홍은채 만채 ウンチェ Hong_Eunchae Eun-chae 恩彩 恩采"),
            ("LE SSERAFIM", "르세라핌 르_세라핌 르쎄라핌 ルセラフィム ル・セラフィム ルセラ "
                            "Le_Sserafim Le_Seraphim"),
            ("FEARNOT", "피어나 ピオナ Fearnot Fearnots"),
            ("ANTIFRAGILE", "안티프레자일 안티_프레자일 アンチフラジャイル"),
            ("UNFORGIVEN", "언포기븐 アンフォーギヴン アンフォーギブン"),
            ("FEARLESS", "피어리스 フィアレス"),
            ("Perfect Night", "퍼펙트_나이트 퍼펙트나이트 パーフェクトナイト"),
            ("BOOMPALA", "붐팔라 Boom_Pala Boom_pala boompala"),
            ("Swan Song", "스완송 스완_송"), ("livestream platform", "위버스 ウィバース"),
        ):
            for variant in variants.split():
                source = variant.replace("_", " ")
                self.assertEqual(
                    apply_replacements(pre(source), POST_REPLACE), want, source)

    def test_official_song_title_with_comma(self):
        self.assertEqual(pre("이브, 프시케 그리고 푸른 수염의 아내"),
                         "Eve Psyche 그리고 Bluebeard's wife")

    def test_chinese_words_are_not_names(self):
        for text in ("色彩源自大自然", "感恩采源", "感恩彩虹"):
            self.assertEqual(apply_replacements(text, POST_REPLACE), text)
        self.assertEqual(apply_replacements("彩源自己來了", POST_REPLACE),
                         "采源自己來了")


class TestBoundary(unittest.TestCase):
    def test_longer_words_untouched(self):
        for text in ("피아노 연주하는 사람", "스포츠 좋아해요", "미꾸라지",
                     "하이브리드 자동차"):
            self.assertEqual(pre(text), text)

    def test_normal_use_still_replaced(self):
        for text, want in (
            ("즈하야 이리 와", "Kazuha 이리 와"),
            ("스포일러 금지", "spoiler 금지"),
            ("스포하면 안 돼", "spoiler하면 안 돼"),
            ("주하는 어디", "Kazuha는 어디"),
            ("꾸라언니한테 물어봐", "Sakura언니한테 물어봐"),
            ("하이브에서", "HYBE에서"),
            ("붐팔라 챌린지", "BOOMPALA 챌린지"),
        ):
            self.assertEqual(pre(text), want)

    def test_particles(self):
        for josa in ("은 는 이 가 을 를 의 와 과 도 야 씨 님 언니 한테 "
                     "에게").split():
            self.assertEqual(pre(f"은채{josa} "), f"Eunchae{josa} ")

    def test_everyday_words_are_not_names(self):
        for text in ("쌈무 먹고 싶어", "쌈무랑 먹어요", "스파게티 맛있다",
                     "さくらんぼ食べたい", "さくらが咲いた", "さくら色の服",
                     "サクランボ食べたい", "サクラが咲いた", "サクラメントに行った",
                     "アニマルセラピー", "꽃이 피어나다", "가즈아", "팬싸움"):
            self.assertEqual(pre(text), text)
        for text, want in (
            ("쌈무 밥 먹었어", "Chaewon 밥 먹었어"),
            ("쌈무는 어디", "Chaewon는 어디"),
            ("스파게티 챌린지", "SPAGHETTI 챌린지"),
            ("さくらもちゃんと来た", "Sakuraもちゃんと来た"),
            ("さくらが散歩してた", "Sakuraが散歩してた"),
            ("さくらの花束", "Sakuraの花束"),
        ):
            self.assertEqual(pre(text), want)

    def test_more_endings(self):
        for text, want in (
            ("채원이지", "Chaewon이지"), ("윤진이밖에 없어", "Yunjin이밖에 없어"),
            ("은채만큼", "Eunchae만큼"), ("은채다!", "Eunchae다!"),
            ("채원이다", "Chaewon이다"), ("사쿠라뿐이야", "Sakura뿐이야"),
            ("윤진이나 은채", "Yunjin이나 Eunchae"),
            ("피어나분들한테는", "FEARNOT분들한테는"),
            # 안무가 is a choreographer, not "choreography" + 가.
            ("안무가님이 왔어요", "choreographer이 왔어요"),
            ("안무가 선생님", "choreographer"), ("안무가 어려워", "choreography가 어려워"),
        ):
            self.assertEqual(pre(text), want)

    def test_non_korean_terms_unchanged(self):
        self.assertEqual(pre("宮脇咲良と一葉"), "SakuraとKazuha")


class TestScriptLang(unittest.TestCase):
    def test_script_lang(self):
        self.assertEqual(script_lang("안녕 everyone", "en"), "ko")
        self.assertEqual(script_lang("ありがとう", "zh"), "ja")
        self.assertEqual(script_lang("Thank you so much!", "ko"), "en")
        self.assertEqual(script_lang("你好", "yue"), "yue")
        self.assertEqual(script_lang("你好你好 OK", "zh"), "zh")
        self.assertEqual(script_lang("...", "ko"), "ko")

    def test_chinese_characters_are_never_korean_or_english(self):
        for text, label, want in (
            ("沒關係", "ko", "zh"), ("你好", "auto", "zh"), ("乾杯", "ja", "ja"),
            ("采源・咲良", "zh", "zh"), ("ㅋㅋㅋ", "zh", "ko"),
        ):
            self.assertEqual(script_lang(text, label), want, text)

    def test_mixed_hangul_and_kana_majority_wins(self):
        self.assertEqual(script_lang("스마스을 보내나요? 俺が512", "ja"), "ko")
        self.assertEqual(script_lang("ケーキ를 食べました", "ko"), "ja")


class TestStrayScript(unittest.TestCase):
    def test_slips_removed(self):
        for lang, text, want in (
            ("ko", "말都 되잖아", "말 되잖아"),
            ("ko", "스마스을 보내나요? 俺が512", "스마스을 보내나요? 512"),
            ("ko", "안녕俺하세요", "안녕하세요"),
            ("ja", "ケーキ를 食べました", "ケーキ 食べました"),
        ):
            self.assertEqual(strip_stray_script(text, lang), want)

    def test_everything_else_untouched(self):
        for lang, text in (
            ("ko", "BOOMPALA 챌린지 FEARNOT 최고"), ("ko", "咲良 언니 안녕하세요"),
            ("ko", "ありがとう라고 했어요"), ("ko", "3個 주세요"),
            ("ko", "都是 네"), ("ko", "채원・사쿠라"), ("ko", "480"),
            ("ja", "BOOMPALA最高です"), ("en", "So cute 最高"), ("zh", "你好"),
            # A word of its own, with or without a particle.
            ("ko", "오늘 最高!"), ("ko", "오늘 最高예요"), ("ko", "はい 그래요"),
            ("ja", "언니 ありがとう"),
        ):
            self.assertEqual(strip_stray_script(text, lang), text)


if __name__ == "__main__":
    unittest.main()
