"""Offline reports from learning.jsonl, for a human to read.

  python tools/learning_report.py mine
      Glossary candidates: words that sound like a glossary term, words the
      draft and the correction disagree about, sentences translated in
      different ways.
  python tools/learning_report.py eval --subs replay.ko.vtt
      Compare drafts and corrections with an official subtitle file that is
      already on this computer (.vtt or .srt).

Reads local files only: no network, no models, standard library. Nothing is
applied: the glossary, the log and the subtitles are never written to. Each
run adds one new Markdown file to backend/logs/ (it quotes what was said,
so it is as private as the log itself).
"""
import argparse
import html
import json
import re
import sys
import time
import unicodedata
from bisect import bisect_right
from collections import defaultdict
from difflib import SequenceMatcher, get_close_matches
from functools import lru_cache
from pathlib import Path
from statistics import median

BACKEND = Path(__file__).resolve().parent.parent / "backend"
sys.path.insert(0, str(BACKEND))

import learning  # noqa: E402
from glossary import (_DATA, NAMES, PRE_REPLACE,  # noqa: E402
                      apply_replacements)

norm = learning._normalize

# --- mine ---
ALIAS_MIN_SENTENCES = 2   # different sentences, a repeated one counts once
WORD_MIN_SENTENCES = 3
SIMILAR_MIN = 0.8         # of the letters (jamo), so 봄팔라 is close to 붐팔라
SOUND_MIN_LETTERS = 5     # shorter terms resemble far too many words
MAX_ROWS = 30             # per section

# --- eval ---
ANCHOR_CHARS = 8          # an exact match this long ties the log to the video
ANCHOR_REACH_S = 120      # how far (in log time) an anchor may be used
ANCHOR_SPREAD_S = 5       # two neighbouring anchors must agree this closely
MIN_ANCHORS = 5
WINDOW_BEFORE_S = 10      # a sentence lasts up to 6 s, its cue may be longer
WINDOW_AFTER_S = 4
MIN_CHARS = 4             # shorter sentences match nearly anything
LENGTH_RATIO_MIN = 0.7    # a much shorter text would win just by being short
GOOD_ERROR = 0.2
FEW_ROWS = 30             # fewer than this proves nothing


def load_log(path):
    """Records of learning.jsonl.1 and learning.jsonl, oldest first."""
    records = []
    for part in (path.with_suffix(".jsonl.1"), path):
        try:
            with open(part, encoding="utf-8", errors="replace") as f:
                lines = list(f)
        except OSError:
            continue
        for line in lines:
            try:
                raw = json.loads(line)
                rec = {name: str(raw.get(name) or "") for name in
                       ("lang", "draft", "corrected", "translated", "v")}
                rec["t"] = int(raw.get("t") or 0)
            except (ValueError, TypeError, AttributeError):
                continue
            if norm(rec["corrected"]):
                records.append(rec)
    return records


# --- glossary candidates ---
_KNOWN = sorted([(term, "\0") for term in
                 {src for src, _dst in PRE_REPLACE} | set(NAMES)],
                key=lambda pair: len(pair[0]), reverse=True)
_SUFFIX_RE = re.compile(f"(?:{_DATA['ko_suffix']}){{1,3}}")


def _sound(word):
    """Letters of a word; Hangul syllables are taken apart into jamo."""
    return unicodedata.normalize("NFD", word.lower().replace(" ", ""))


_TERM_SOUNDS = {_sound(src): (src, dst) for src, dst in
                [*((name, name) for name in NAMES), *PRE_REPLACE]
                if len(_sound(src)) >= SOUND_MIN_LETTERS}


def unknown_words(text):
    """Words of a sentence that are neither glossary terms nor fillers."""
    masked = apply_replacements(text, _KNOWN)
    return learning._tokens(re.sub("\0[가-힣]*", " ", masked))


def known_targets(text):
    """What the glossary terms in this text are replaced with."""
    return {dst for src, dst in PRE_REPLACE
            if apply_replacements(text, [(src, "\0")]) != text
            } | {name for name in NAMES if name in text}


def _forms(token):
    """The token itself, then without its particles, longest first."""
    return [token] + [token[:i] for i in range(len(token) - 1, 1, -1)
                      if _SUFFIX_RE.fullmatch(token[i:])]


@lru_cache(maxsize=None)
def similar_term(token):
    """(form, glossary term, its replacement) when the token, with or
    without particles, sounds nearly like a glossary term; else None."""
    best = None
    for form in _forms(token):
        sound = _sound(form)
        for near in get_close_matches(sound, _TERM_SOUNDS, 1, SIMILAR_MIN):
            score = SequenceMatcher(None, near, sound).ratio()
            if near != sound and (best is None or score > best[0]):
                best = (score, (form, *_TERM_SOUNDS[near]))
    return best and best[1]


def mine(records):
    """(aliases, words, conflicts), each sorted with the best evidence
    first. Every candidate carries its sentences, for the reader to judge."""
    vocabulary = {token for rec in records
                  for token in unknown_words(rec["corrected"])}
    # (form, term, target) -> {sentence: the other recognizer heard the term}
    aliases = defaultdict(dict)
    # (lang, word) -> {sentence: the draft heard the word too}
    words = defaultdict(dict)
    translations = defaultdict(dict)  # sentence -> {normalized: as written}
    examples = {}
    for rec in records:
        key = (rec["lang"], learning._source_key(rec["corrected"]))
        examples[key] = rec
        if norm(rec["translated"]) and rec["lang"] not in ("zh", "yue"):
            # Another model or glossary is no contradiction.
            translations[(rec["v"], *key)].setdefault(
                norm(rec["translated"]), rec["translated"])
        heard = {side: unknown_words(rec[side])
                 for side in ("draft", "corrected")}
        for token in heard["draft"] | heard["corrected"]:
            near = similar_term(token)
            if near:
                confirmed = any(near[2] in known_targets(rec[side])
                                for side in heard if token not in heard[side])
                aliases[near][key] = aliases[near].get(key) or confirmed
            elif token in heard["corrected"]:
                forms = _forms(token)
                if learning._STOPWORDS.isdisjoint(forms):
                    word = next((form for form in forms[1:]
                                 if form in vocabulary), token)
                    words[(rec["lang"], word)][key] = (
                        norm(word) in norm(rec["draft"]))

    def ranked(found, minimum, evidence):
        rows = [(name, [examples[key] for key in seen], evidence(seen))
                for name, seen in found.items() if len(seen) >= minimum]
        return sorted(rows, key=lambda row: (row[2], len(row[1])),
                      reverse=True)

    return (
        ranked(aliases, ALIAS_MIN_SENTENCES, lambda seen: sum(seen.values())),
        # What both recognizers hear needs no help: disagreement goes first.
        ranked(words, WORD_MIN_SENTENCES,
               lambda seen: len(seen) - sum(seen.values())),
        [(key[2], list(seen.values())) for key, seen in translations.items()
         if len(seen) > 1],
    )


def _line(text):
    return " ".join(text.split())


def _examples(records):
    return [f"  - 草稿「{_line(rec['draft'])}」／修正「{_line(rec['corrected'])}」"
            f"→「{_line(rec['translated'])}」" for rec in records[:3]]


def mine_report(records):
    aliases, words, conflicts = mine(records)
    lines = [
        "# 詞庫候選（只供人工確認，沒有套用任何東西）", "",
        f"資料：{len(records)} 句學習紀錄。同一句重複出現只算一次。", "",
        "確認後才手動加：`backend/glossary.json` 和 `extension/glossary.js` "
        "要一起改。改完重複句快取會重新累積。", "",
        "## 1. 可能是詞庫詞的誤聽寫法", "",
        "「另一邊聽到」＝同一句裡，另一個辨識器寫的正是詞庫詞，次數越多越可信。"
        "是 0 的只是讀音像。**本身是日常用語的詞不要加**，會誤改正常句子。", ""]
    for (form, term, target), examples, confirmed in aliases[:MAX_ROWS]:
        pair = json.dumps([form, target], ensure_ascii=False)
        lines += [f"- [ ] `{pair}`：像「{term}」，{len(examples)} 句，"
                  f"另一邊聽到 {confirmed} 句", *_examples(examples)]
    lines += ["" if aliases else "（沒有候選）", "",
              "## 2. 詞庫沒有、反覆出現的詞", "",
              "草稿常聽成別的詞排前面。多數會是普通單字，只挑人名、歌名、"
              "暱稱，譯法要自己填。", ""]
    for (lang, word), examples, missed in words[:MAX_ROWS]:
        lines += [f"- [ ] {word}（{lang}）：{len(examples)} 句，"
                  f"草稿沒聽到 {missed} 句", *_examples(examples)]
    lines += ["" if words else "（沒有候選）", "",
              "## 3. 同一句有不同譯文", "",
              "可能只是上下文不同；若是同一個詞翻法不一，再考慮加詞庫。", ""]
    lines += [f"- 「{source}」→ " + "／".join(map(_line, variants))
              for source, variants in conflicts[:MAX_ROWS]]
    if not conflicts:
        lines.append("（沒有）")
    print(f"{len(aliases)} possible aliases, {len(words)} unknown words, "
          f"{len(conflicts)} sentences with different translations")
    return lines


# --- comparison with official subtitles ---
_CUE_RE = re.compile(r"(?:(\d+):)?(\d+):(\d+[.,]\d+)\s*-->\s*"
                     r"(?:(\d+):)?(\d+):(\d+[.,]\d+)")


def parse_cues(text):
    """(start, end, text) in seconds from a WebVTT or SRT file, without
    markup and descriptions like [음악] or (웃음)."""
    cues, cue = [], None
    for line in text.splitlines():
        times = _CUE_RE.match(line.strip())
        if times:
            h1, m1, s1, h2, m2, s2 = (float((part or "0").replace(",", "."))
                                      for part in times.groups())
            cue = [h1 * 3600 + m1 * 60 + s1, h2 * 3600 + m2 * 60 + s2, ""]
            cues.append(cue)
        elif not line.strip():
            cue = None  # a number, NOTE or STYLE may follow
        elif cue:
            cue[2] += " " + html.unescape(re.sub("<[^>]+>", "", line))
    cleaned = [(start, end, _line(re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", words)))
               for start, end, words in cues]
    return sorted(cue for cue in cleaned if norm(cue[2]))


def find_anchors(records, cues):
    """(log time, log time - video time) of sentences that occur word for
    word at exactly one place in the subtitles. One alone may be chance, so
    a second one nearby has to give the same difference."""
    joined, starts = "", []
    for _start, _end, words in cues:
        starts.append(len(joined))
        joined += norm(words)
    anchors = []
    for rec in records:
        for text in (norm(rec["corrected"]), norm(rec["draft"])):
            if len(text) >= ANCHOR_CHARS and joined.count(text) == 1:
                last = joined.find(text) + len(text) - 1
                cue = cues[bisect_right(starts, last) - 1]
                anchors.append((rec["t"], rec["t"] - cue[1]))
                break
    return [a for a in anchors if any(
        b is not a and abs(b[0] - a[0]) <= ANCHOR_REACH_S
        and abs(b[1] - a[1]) <= ANCHOR_SPREAD_S for b in anchors)]


def error_rate(reference, heard):
    """Edits per character needed to find heard somewhere in reference. The
    text around it is free: a cue rarely starts and ends with a sentence."""
    if not heard:
        return 1.0
    previous = [0] * (len(reference) + 1)
    for i, ch in enumerate(heard, 1):
        row = [i]
        for j, want in enumerate(reference, 1):
            row.append(min(previous[j] + 1, row[-1] + 1,
                           previous[j - 1] + (ch != want)))
        previous = row
    return min(previous) / len(heard)


def _near(cue, at):
    return cue[0] - WINDOW_AFTER_S <= at <= cue[1] + WINDOW_BEFORE_S


def line_up(records, cues, lang):
    """(records of this language, anchors, [(record, video time at which it
    was logged)] of those that belong to these subtitles).
    Raises ValueError with the reason when they cannot be lined up."""
    if not cues:
        raise ValueError("no subtitles found in the file")
    records = [rec for rec in records if rec["lang"] == lang and rec["t"]]
    if not records:
        raise ValueError(f"no '{lang}' sentences in the learning log")
    anchors = find_anchors(records, cues)
    if len(anchors) < MIN_ANCHORS:
        raise ValueError(
            f"only {len(anchors)} sentences match the subtitles word for "
            f"word (at least {MIN_ANCHORS} needed): wrong video or language, "
            "or not played at normal speed")
    placed = []
    for rec in records:
        at, offset = min(anchors, key=lambda a: abs(a[0] - rec["t"]))
        if abs(at - rec["t"]) <= ANCHOR_REACH_S:
            placed.append((rec, rec["t"] - offset))
    return records, anchors, placed


def evaluate(records, cues, lang="ko"):
    """Scores of the logged sentences that belong to these subtitles.
    Raises ValueError like line_up()."""
    records, anchors, placed = line_up(records, cues, lang)
    rows = []  # (record, reference, draft error, correction error)
    for rec, at in placed:
        reference = " ".join(cue[2] for cue in cues if _near(cue, at))
        draft, corrected = norm(rec["draft"]), norm(rec["corrected"])
        short, long = sorted((len(draft), len(corrected)))
        if (reference and short >= MIN_CHARS
                and short >= LENGTH_RATIO_MIN * long):
            rows.append((rec, reference, error_rate(norm(reference), draft),
                         error_rate(norm(reference), corrected)))

    terms = defaultdict(lambda: [0, 0, 0])  # said, in a draft, in a correction
    missed = []
    for cue in cues:
        targets = known_targets(cue[2])
        around = [rec for rec, at in placed if _near(cue, at)] if targets \
            else []
        if not around:
            continue  # not watched, or nothing logged there
        for target in sorted(targets):
            hits = [any(target in known_targets(rec[side]) for rec in around)
                    for side in ("draft", "corrected")]
            for i, hit in enumerate((True, *hits)):
                terms[target][i] += hit
            if not hits[1]:
                missed.append((target, cue, around))
    return {"records": len(records), "anchors": len(anchors),
            "placed": len(placed), "rows": rows, "terms": dict(terms),
            "missed": missed}


def eval_report(records, cues, lang):
    result = evaluate(records, cues, lang)
    rows, terms = result["rows"], result["terms"]
    better = sum(corrected < draft for _r, _ref, draft, corrected in rows)
    worse = sum(corrected > draft for _r, _ref, draft, corrected in rows)
    lines = [
        "# 和官方字幕比對（離線，沒有套用任何東西）", "",
        f"`{lang}` 紀錄 {result['records']} 句，對得上這支影片的 "
        f"{result['placed']} 句（逐字相符的定位點 {result['anchors']} 個），"
        f"長度夠、能比較的 {len(rows)} 句。", "",
        "官方字幕會潤飾，不是逐字稿，所以錯誤率只能互相比較，不是真正的錯誤率。"
        "學習紀錄只有「修正被採用」的句子，漏掉或被擋下的句子不在裡面。", ""]
    if len(rows) < FEW_ROWS:
        lines += [f"**能比較的不到 {FEW_ROWS} 句，不要據此下結論。**", ""]
    lines += [
        "## 1. 修正有沒有比草稿準", "",
        f"- 修正較接近官方字幕：{better} 句",
        f"- 草稿較接近：{worse} 句",
        f"- 一樣：{len(rows) - better - worse} 句", "",
        "## 2. 「草稿和修正一致」能不能當可信度", "",
        "一致那列要明顯比較好，快取的加權才有道理。", "",
        f"| 草稿與修正 | 句數 | 修正錯誤率中位數 | 錯誤率 {GOOD_ERROR:.0%} 以下 |",
        "| --- | --- | --- | --- |"]
    for label, wanted in (("一致", True), ("不一致", False)):
        errors = [row[3] for row in rows if wanted == (learning.agreement(
            row[0]["draft"], row[0]["corrected"]) >= learning.AGREE_MIN)]
        lines.append(f"| {label} | {len(errors)} | " + (
            f"{median(errors):.0%} | "
            f"{sum(e <= GOOD_ERROR for e in errors) / len(errors):.0%} |"
            if errors else "— | — |"))
    lines += ["", "## 3. 詞庫詞有沒有聽到", "",
              "| 詞 | 官方字幕 | 草稿 | 修正 |", "| --- | --- | --- | --- |"]
    lines += [f"| {target} | {said} | {draft} | {corrected} |"
              for target, (said, draft, corrected) in sorted(
                  terms.items(), key=lambda item: item[1][2] - item[1][0])]
    lines += ["", "修正沒聽到的地方（附近的修正文字，可能就是誤聽寫法）：", ""]
    for target, cue, around in result["missed"][:MAX_ROWS]:
        lines.append(f"- {target}，{int(cue[0]) // 60}:{int(cue[0]) % 60:02d}"
                     f"「{cue[2]}」← " + "／".join(
                         _line(rec["corrected"]) for rec in around))
    lines += ["", "## 4. 和官方字幕差最多的修正", ""]
    for rec, reference, _draft, corrected in sorted(
            rows, key=lambda row: row[3], reverse=True)[:MAX_ROWS]:
        if corrected > GOOD_ERROR:
            lines += [f"- {corrected:.0%} 修正「{_line(rec['corrected'])}」／"
                      f"草稿「{_line(rec['draft'])}」",
                      f"  - 官方（前後文）：{reference}"]
    print(f"{result['placed']} sentences lined up, {len(rows)} compared: "
          f"correction better {better}, draft better {worse}")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Offline reports from learning.jsonl. Nothing is applied.")
    parser.add_argument("--log", type=Path, default=learning.LOG)
    parser.add_argument("--out-dir", type=Path, default=BACKEND / "logs")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("mine", help="glossary candidates")
    against = commands.add_parser("eval", help="compare with subtitles")
    against.add_argument("--subs", type=Path, required=True,
                         help="local .vtt or .srt in the spoken language")
    against.add_argument("--lang", default="ko", choices=("ko", "ja", "en"))
    args = parser.parse_args(argv)

    records = load_log(args.log)
    if not records:
        sys.exit(f"ERROR: no sentences in {args.log}")
    if args.command == "mine":
        name, lines = "glossary-candidates", mine_report(records)
    else:
        try:
            cues = parse_cues(args.subs.read_text(encoding="utf-8-sig"))
            name, lines = "subtitle-eval", eval_report(
                records, cues, args.lang)
        except (OSError, ValueError) as exc:  # also a file that is not UTF-8
            sys.exit(f"ERROR: {exc}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}.md"
    with open(path, "x", encoding="utf-8") as f:  # never overwrites a report
        f.write("\n".join(lines) + "\n")
    print(f"Report: {path}")


if __name__ == "__main__":
    main()
