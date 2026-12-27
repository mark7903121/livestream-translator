"""Offline quality report: translations, missed sentences and latency.

  python tools/quality_report.py [files...]

The files may come in any order, their ending says what they are:
  .jsonl       learning log (default: backend/learning.jsonl)
  .vtt / .srt  official subtitles in the spoken language, already on this
               computer: adds how many sentences were missed
  .txt         text copied from the backend window: adds the latency

Reads local files only: no network, no models. Translations are judged by
the same rules the backend uses, imported from there and only called. Each
run adds one new Markdown file to backend/logs/ (it quotes what was said).
"""
import argparse
import re
import sys
import time
from collections import Counter
from pathlib import Path

import learning_report as report  # first: it puts backend/ on the path

import accurate
import learning
from glossary import PRE_REPLACE, apply_replacements, glossary_terms
from langguard import SPOKEN_LANGS, repeats_itself
from textguard import collapse_repeats, to_traditional

KINDS = {".jsonl": "log", ".vtt": "subs", ".srt": "subs", ".txt": "window"}
FOUND_ERROR = 0.4      # a cue with at most this error rate was caught
SAME_WITHIN_S = 30     # the previous sentence is still in the context

PROBLEMS = {
    "empty": "沒有譯文",
    "number": "漏數字",
    "name": "專名沒照詞庫",
    "repeat": "重複字",
    "same": "和上一句譯文相同",
    "leak": "提示詞洩漏",
    "simplified": "簡體殘留",
    "echo": "沒翻（殘留原文）",
    "long": "譯文過長",
}


# --- translations ---
def missing_numbers(source, translated):
    """(digits in the source, those the translation lost). Unlike
    guard_numbers() nothing is repaired, so a swapped number counts.
    ([], []) when units like 만 make the two impossible to compare."""
    if (accurate._MAGNITUDE_RE.search(source)
            or accurate._ZH_MAGNITUDE_RE.search(translated)):
        return [], []
    said, shown = accurate._numbers(source), accurate._numbers(translated)

    def kept(n):
        words = accurate._chinese_number_pattern(n)
        return (any(accurate._same_number(n, other) for other in shown)
                or accurate._said_in_words(n, translated)
                or bool(words and re.search(words, translated)))

    return said, [n for n in said if not kept(n)]


def missing_names(source, translated):
    """(subtitle forms of the glossary names said, those not shown)"""
    said = [form for _name, form in
            glossary_terms(apply_replacements(source, PRE_REPLACE))]
    return said, [form for form in said
                  if form.lower() not in translated.lower()]


def find_problems(rec, previous=None):
    """Which rules object to this translation (keys of PROBLEMS), except
    for numbers and names."""
    source, out = rec["corrected"], rec["translated"]
    squash = accurate._squash
    return [name for name, found in (
        ("repeat", not repeats_itself(source)
         and collapse_repeats(out, keep=True) != out),
        ("same", previous is not None
         and 0 <= rec["t"] - previous["t"] <= SAME_WITHIN_S
         and len(squash(out)) >= report.MIN_CHARS
         and squash(out) == squash(previous["translated"])
         and learning.agreement(source, previous["corrected"])
         < learning.AGREE_MIN),
        ("leak", squash(accurate.strip_prompt_leak(out)) != squash(out)),
        ("simplified", to_traditional(out) != out),
        ("echo", accurate.is_echo(source, out, rec["lang"])),
        ("long", accurate.is_too_long(source, out)),
    ) if found]


def score(records):
    """({version: Counter}, [(problem, record, detail)])"""
    totals, findings, previous = {}, [], None
    for rec in records:
        if rec["lang"] not in SPOKEN_LANGS:
            continue  # Chinese is shown as it is, never translated
        count = totals.setdefault(rec["v"], Counter())
        count["sentences"] += 1
        if not report.norm(rec["translated"]):
            found = [("empty", "")]
        else:
            count["translated"] += 1
            found = [(name, "") for name in find_problems(rec, previous)]
            for name, check in (("number", missing_numbers),
                                ("name", missing_names)):
                said, lost = check(rec["corrected"], rec["translated"])
                count[name + "s_said"] += len(said)
                count[name + "s_kept"] += len(said) - len(lost)
                if lost:
                    found.append((name, "、".join(map(str, lost))))
            previous = rec
        for name, detail in found:
            count[name] += 1
            findings.append((name, rec, detail))
    return totals, findings


def _share(part, whole):
    return f"{part}/{whole}（{part / whole:.0%}）" if whole else "—"


def quality_lines(records):
    totals, findings = score(records)
    everything = sum(totals.values(), Counter())
    columns = [everything, *totals.values()]
    names = ["全部", *(f"版本 {i}" for i in range(1, len(totals) + 1))]

    def row(label, cell):
        return f"| {label} | " + " | ".join(map(cell, columns)) + " |"

    lines = ["## 1. 譯文檢查", ""]
    if everything["translated"] < report.FEW_ROWS:
        lines += [f"**有譯文的不到 {report.FEW_ROWS} 句，不要據此下結論。**", ""]
    lines += [
        "| 項目 | " + " | ".join(names) + " |",
        "| --- |" + " --- |" * len(names),
        row("句數", lambda c: str(c["sentences"])),
        row("數字保留率", lambda c: _share(c["numbers_kept"],
                                      c["numbers_said"])),
        row("專名命中率", lambda c: _share(c["names_kept"], c["names_said"])),
        row(PROBLEMS["empty"], lambda c: _share(c["empty"], c["sentences"]))]
    lines += [row(PROBLEMS[name],
                  lambda c, name=name: _share(c[name], c["translated"]))
              for name in PROBLEMS if name not in ("empty", "number", "name")]
    lines += [""] + [f"- 版本 {i}：`{version or '(沒有記錄)'}`"
                     for i, version in enumerate(totals, 1)]
    lines += [
        "", "版本＝翻譯模型:詞庫:提示詞，舊的在前。比較前後版本才有意義，"
        "句數相差很多時不要直接比。", "",
        "- 紀錄裡的譯文已經過後端守衛，嚴重的早就被擋下，所以比實際樂觀。",
        "- 數字只看原文寫成阿拉伯數字的；含「만、억、萬」等單位的句子不判斷。",
        "- 中文可以省略人名，專名命中率不必是 100%。",
        "- 「面、只、台、松」等兩邊都用的字不算簡體。",
        "- 這裡查不出語意翻錯，要人看。", ""]
    for name, label in PROBLEMS.items():
        rows = [(rec, detail) for found, rec, detail in findings
                if found == name]
        if rows:
            lines += [f"### {label}（{len(rows)} 句）", ""]
            lines += [f"- 「{report._line(rec['corrected'])}」→"
                      f"「{report._line(rec['translated'])}」"
                      + (f" 缺：{detail}" if detail else "")
                      for rec, detail in rows[-report.MAX_ROWS:]]
            lines.append("")
    print(f"Translations: {everything['sentences']} sentences, numbers kept "
          f"{everything['numbers_kept']}/{everything['numbers_said']}, names "
          f"{everything['names_kept']}/{everything['names_said']}, "
          f"{len(findings)} findings")
    return lines


# --- missed sentences ---
def coverage(records, cues, lang="ko"):
    """(cues found in the log with a translation, [(missed cue, records
    around it)], cues too short to judge), for the part that was played.
    Raises ValueError like report.line_up()."""
    _records, anchors, placed = report.line_up(records, cues, lang)
    anchors = sorted(anchors)
    # The same time difference at two anchors: played without a pause or a
    # jump in between. Further apart, records between them are not placed.
    played = [(a[0] - a[1], b[0] - b[1]) for a, b in zip(anchors, anchors[1:])
              if abs(a[1] - b[1]) <= report.ANCHOR_SPREAD_S
              and b[0] - a[0] <= 2 * report.ANCHOR_REACH_S]
    found, missed, short = 0, [], 0
    for cue in cues:
        if not any(start - 1 <= cue[1] <= end + 1 for start, end in played):
            continue
        said = report.norm(cue[2])
        if len(said) < report.MIN_CHARS:
            short += 1
            continue
        around = [rec for rec, at in placed if report._near(cue, at)]
        heard = "".join(report.norm(rec["corrected"]) for rec in around
                        if report.norm(rec["translated"]))
        if report.error_rate(heard, said) <= FOUND_ERROR:
            found += 1
        else:
            missed.append((cue, around))
    return found, missed, short


def coverage_lines(records, cues, lang):
    found, missed, short = coverage(records, cues, lang)
    total = found + len(missed)
    print(f"Subtitles: {found}/{total} cues found, {len(missed)} missed, "
          f"{short} too short to judge")
    lines = []
    if total < report.FEW_ROWS:
        lines += [f"**能判斷的不到 {report.FEW_ROWS} 句，不要據此下結論。**", ""]
    lines += [
        f"- 覆蓋率：{_share(found, total)}",
        f"- 漏句率（估計）：{_share(len(missed), total)}",
        f"- 太短不判斷（不到 {report.MIN_CHARS} 字）：{short} 句", "",
        "只算確定連續播放過的範圍。官方字幕的字，有六成以上出現在同一時間的"
        "紀錄裡、而且那句有譯文，才算有翻到。", "",
        "- 會偏高：重複句快取、笑聲、重聽才聽懂的句子畫面上有字幕，"
        "但不寫進學習紀錄；只有草稿或改由 Chrome 翻譯的也算漏。",
        "- 會偏低：整段都沒聽懂的地方無法確認有沒有播放，不在計算範圍內。",
        "- 看的時候中途關掉翻譯幾分鐘，那段可能會算成漏。", ""]
    if missed:
        lines += ["### 可能漏掉的句子", ""]
    for cue, around in missed[:report.MAX_ROWS]:
        lines.append(
            f"- {int(cue[0]) // 60}:{int(cue[0]) % 60:02d}「{cue[2]}」← "
            + ("／".join(report._line(rec["corrected"]) for rec in around)
               or "附近沒有紀錄"))
    return lines


# --- latency ---
_CORRECTED_RE = re.compile(r"\[corrected \w*\] asr (\d+) ms,\s+"
                           r"hy-mt (\d+) ms,\s+queue (\d+) ms")
_SESSION_RE = re.compile(r"whole session:\s+corrected (\d+)/(\d+)\s+segments,"
                         r"\s+missed at most (\d+)/(\d+)")


def latencies(text):
    """{stage: sorted ms} from the "[corrected ko] ..." lines."""
    rows = [tuple(map(int, row)) for row in _CORRECTED_RE.findall(text)]
    return {
        "排隊": sorted(queue for _asr, _mt, queue in rows),
        "Whisper": sorted(asr for asr, _mt, _queue in rows),
        # 0: phrase cache, laughter or no local translation
        "HY-MT": sorted(mt for _asr, mt, _queue in rows if mt),
        "合計": sorted(map(sum, rows))}


def latency_lines(text):
    stages = latencies(text)
    sessions = _SESSION_RE.findall(text)
    total = stages["合計"]
    if not total and not sessions:
        raise ValueError("no '[corrected ...]' or 'whole session' lines in "
                         "the window text")
    lines = ["| 階段 | 句數 | 中位數 | p95 | 最慢 |",
             "| --- | --- | --- | --- | --- |"]
    for stage, times in stages.items():  # same formulas as drops.summary()
        lines.append(f"| {stage} | {len(times)} | " + (
            f"{times[len(times) // 2]} ms | "
            f"{times[int(0.95 * (len(times) - 1))]} ms | {times[-1]} ms |"
            if times else "— | — | — |"))
    lines += ["", "從句子的定稿草稿送出後起算，不含切句、草稿辨識和 Chrome 翻譯。"]
    for sent, segments, missed, heard in sessions:
        lines += ["", f"後端自己的統計（整場）：修正 {sent}/{segments} 句，"
                      f"最多漏 {_share(int(missed), int(heard))}"]
    print(f"Latency: {len(total)} corrections" + (
        f", median {total[len(total) // 2]} ms" if total else ""))
    return lines


def _optional(title, lines_of, hint, path):
    """A section that needs its own file. Without a usable one it says why,
    and the rest of the report stays valid."""
    if path is None:
        return [title, "", hint, ""]
    try:
        return [title, "", *lines_of(path), ""]
    except (OSError, ValueError) as exc:  # also a file that is not UTF-8
        print(f"WARNING: {path.name} not used: {exc}")
        return [title, "", f"**沒有結果**（`{path.name}`）：{exc}", ""]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Offline quality report. Nothing is changed or sent.")
    parser.add_argument("files", nargs="*", type=Path,
                        help=".jsonl log, .vtt/.srt subtitles, .txt window "
                             "text; one of each at most")
    parser.add_argument("--lang", default="ko", choices=SPOKEN_LANGS,
                        help="language of the subtitles")
    parser.add_argument("--out-dir", type=Path,
                        default=report.BACKEND / "logs")
    args = parser.parse_args(argv)

    given = {}
    for path in args.files:
        kind = KINDS.get(path.suffix.lower())
        if kind is None or kind in given or not path.is_file():
            sys.exit(f"ERROR: cannot use {path}: " + (
                "expected .jsonl, .vtt, .srt or .txt" if kind is None else
                "only one file of each kind" if kind in given else
                "file not found"))
        given[kind] = path
    log = given.get("log", learning.LOG)
    records = report.load_log(log)
    if not records:
        sys.exit(f"ERROR: no sentences in {log}")

    lines = ["# 翻譯品質評估（離線，沒有改動任何東西）", "",
             f"學習紀錄：`{log.name}`，{len(records)} 句", ""]
    lines += quality_lines(records)
    lines += _optional(
        "## 2. 漏句（和官方字幕比對）",
        lambda path: coverage_lines(records, report.parse_cues(
            path.read_text(encoding="utf-8-sig")), args.lang),
        "沒有給字幕檔。需要原文語言的 `.vtt` 或 `.srt`。", given.get("subs"))
    lines += _optional(
        "## 3. 修正延遲",
        lambda path: latency_lines(
            path.read_text(encoding="utf-8-sig", errors="replace")),
        "沒有給視窗文字檔。學習紀錄裡沒有延遲，要另外給 `.txt`。",
        given.get("window"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / f"quality-{time.strftime('%Y%m%d-%H%M%S')}.md"
    with open(path, "x", encoding="utf-8") as f:  # never overwrites a report
        f.write("\n".join(lines))
    print(f"Report: {path}")


if __name__ == "__main__":
    main()
