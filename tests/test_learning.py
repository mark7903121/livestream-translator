"""Unit tests for automatic local learning (no models needed)."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent / "backend"
sys.path.insert(0, str(BACKEND))

_tmp = tempfile.mkdtemp()
os.environ["WLT_LEARNING_LOG"] = str(Path(_tmp) / "learning.jsonl")
os.environ.pop("WLT_LEARN_TERMS", None)  # test the default

import learning  # noqa: E402


def test_phrase_cache_needs_two_agreeing():
    src = "붐팔라 챌린지 시작해요"
    assert learning.lookup_phrase("ko", src) is None
    learning.record("ko", "뿜팔라 챌린지 시작해요", src, "BOOMPALA 挑戰開始了")
    assert learning.lookup_phrase("ko", src) is None  # one sighting is not enough
    learning.record("ko", src, src + ".", "BOOMPALA 挑戰開始了。")
    assert learning.lookup_phrase("ko", src) == "BOOMPALA 挑戰開始了"


def test_sighting_counts_half_when_the_draft_disagrees():
    assert learning.agreement("맞아요", "맞아요.") == 1.0
    assert learning.agreement("", "맞아요") == 0.0
    # English, so that the Korean term statistics of the other tests stay put.
    other = "I am so hungry right now"
    src = "See you at the concert"
    for _ in range(3):
        learning.record("en", other, src, "演唱會見")
        assert learning.lookup_phrase("en", src) is None
    learning.record("en", other, src, "演唱會見")
    assert learning.lookup_phrase("en", src) == "演唱會見"
    src = "Thanks for coming"  # one of each: 1.5 is not enough
    learning.record("en", src, src, "謝謝你們來")
    learning.record("en", other, src, "謝謝你們來")
    assert learning.lookup_phrase("en", src) is None


def test_conflicting_translation_never_cached():
    src = "이거 진짜 맛있어요"
    learning.record("ko", src, src, "這個真的很好吃")
    learning.record("ko", src, src, "這個真的很好吃")
    assert learning.lookup_phrase("ko", src) == "這個真的很好吃"
    learning.record("ko", src, src, "這真的超好吃")  # context-dependent
    assert learning.lookup_phrase("ko", src) is None


def test_term_learned_after_three_agreed():
    for i in range(2):
        newly = learning.record(
            "ko", f"춘식이 인형 {i}번", f"춘식이 인형 {i}번", "春植娃娃")
        assert "춘식이" not in newly
    assert "춘식이" not in learning.learned_terms("ko")
    newly = learning.record("ko", "춘식이 인형 샀어요", "춘식이 인형 샀어요",
                            "買了春植娃娃")
    assert "춘식이" in newly
    assert "춘식이" in learning.learned_terms("ko")
    # Already in the built-in prompt -> excluded there.
    assert "춘식이" not in learning.learned_terms("ko", exclude_text="춘식이, 멤버들")


def test_corrected_only_term_needs_five():
    for i in range(4):
        learning.record("ko", f"전혀 다른 초안 {i}", f"핌둥이 무대 {i}", "舞台")
    assert "핌둥이" not in learning.learned_terms("ko")
    newly = learning.record("ko", "또 다른 초안", "핌둥이 무대 다섯", "舞台")
    assert "핌둥이" in newly


def test_stopwords_and_caps():
    for i in range(6):
        learning.record("ko", f"그리고 그래서 {i}", f"그리고 그래서 {i}", "所以")
    terms = learning.learned_terms("ko")
    assert "그리고" not in terms and "그래서" not in terms
    assert len(terms) <= learning.MAX_LEARNED_TERMS
    assert sum(len(t) + 2 for t in terms) <= learning.MAX_LEARNED_CHARS


def test_common_fillers_never_learned():
    for i in range(6):
        text = f"근데 이제 같아요 {i}"
        learning.record("ko", text, text, "不過")
    terms = learning.learned_terms("ko")
    assert not {"근데", "이제", "같아요"} & set(terms)


def test_question_kept_apart_from_statement():
    for _ in range(2):
        learning.record("ko", "맞아요", "맞아요.", "沒錯")
    assert learning.lookup_phrase("ko", "맞아요") == "沒錯"
    assert learning.lookup_phrase("ko", "맞아요?") is None
    for _ in range(2):
        learning.record("ko", "맞아요", "맞아요?", "對嗎？")
    assert learning.lookup_phrase("ko", "맞아요？") == "對嗎？"
    assert learning.lookup_phrase("ko", "맞아요") == "沒錯"


def test_cache_belongs_to_model_and_glossary():
    src = "오늘 무대 어땠어요"
    for _ in range(2):
        learning.record("ko", src, src, "今天的舞台怎麼樣", "small:aaa")
    assert learning.lookup_phrase("ko", src, "small:aaa") == "今天的舞台怎麼樣"
    assert learning.lookup_phrase("ko", src, "small:bbb") is None  # new glossary
    assert learning.lookup_phrase("ko", src, "big:aaa") is None  # new model
    assert learning.stats("small:aaa")[1] == 1
    assert learning.stats("small:bbb")[1] == 0


def test_whisper_prompt_learned_terms_paused_by_default():
    from accurate import (PROMPT_MAX_TOKENS, WHISPER_PROMPTS,
                          _estimate_tokens, whisper_prompt)
    assert not learning.TERMS_IN_PROMPT
    assert whisper_prompt("ko") == WHISPER_PROMPTS["ko"]
    learning.TERMS_IN_PROMPT = True  # as with WLT_LEARN_TERMS=on
    try:
        prompt = whisper_prompt("ko")
    finally:
        learning.TERMS_IN_PROMPT = False
    assert "핌둥이" in prompt  # learned above, not in the built-in prompt
    assert prompt.endswith(WHISPER_PROMPTS["ko"])  # member names stay last
    assert _estimate_tokens(prompt) <= PROMPT_MAX_TOKENS


def test_persistence_across_restart():
    code = (
        "import learning;"
        "print(learning.lookup_phrase('ko', '붐팔라 챌린지 시작해요'));"
        "print('핌둥이' in learning.learned_terms('ko'));"
        "print(learning.stats())"
    )
    env = dict(os.environ, WLT_LEARNING_LOG=str(learning.LOG))
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=BACKEND, env=env,
        capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    lines = out.stdout.strip().splitlines()
    assert lines[0] == "BOOMPALA 挑戰開始了"
    assert lines[1] == "True"


def test_damaged_log_lines_are_skipped():
    log = Path(tempfile.mkdtemp()) / "learning.jsonl"
    good = '{"lang": "en", "draft": "Hi all", "corrected": "Hi all", ' \
           '"translated": "大家好"}\n'
    log.write_bytes(good.encode() + b'[]\nnull\n{"corrected": 5}\n'
                    + b'{"corrected": "\xec\x95\n' + good.encode())
    out = subprocess.run(
        [sys.executable, "-c",
         "import learning; learning.stats();"
         "print(ascii(learning.lookup_phrase('en', 'Hi all')))"],
        cwd=BACKEND, env=dict(os.environ, WLT_LEARNING_LOG=str(log)),
        capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == ascii("大家好")


if __name__ == "__main__":
    test_phrase_cache_needs_two_agreeing()
    test_sighting_counts_half_when_the_draft_disagrees()
    test_conflicting_translation_never_cached()
    test_term_learned_after_three_agreed()
    test_corrected_only_term_needs_five()
    test_stopwords_and_caps()
    test_common_fillers_never_learned()
    test_question_kept_apart_from_statement()
    test_cache_belongs_to_model_and_glossary()
    test_whisper_prompt_learned_terms_paused_by_default()
    test_persistence_across_restart()
    test_damaged_log_lines_are_skipped()
    print("learning unit tests passed")
