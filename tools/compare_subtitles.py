"""Compare the tool's output with subtitles of the same video, offline.

  python tools/compare_subtitles.py out.jsonl --ko video.ko-KR.vtt
      --zh video.zh-TW.vtt [--offset 10:40] [--start 10:40 --end 15:40]

out.jsonl has one shown sentence per line, times in seconds:
  {"start": 1.2, "end": 3.4, "source": "...", "translated": "...",
   "speaker": "A", "latency_ms": 850}
"speaker" and "latency_ms" may be left out. --offset is added to the times,
for audio that was cut out of the video. (backend/learning.jsonl has no
video times: use quality_report.py for that.)

Reads local files only: no network, no models. Each run adds one new
Markdown file to backend/logs/. The scores are only as good as the
subtitles: many "official" ones are made by a machine.
"""
import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import learning_report as report  # first: it puts backend/ on the path

import quality_report as quality
from textguard import to_traditional

SHARED_MIN = 0.5  # of the shorter one's time, to belong together
# Same character, other Taiwanese spelling: no difference in translation.
_VARIANTS = str.maketrans("裏爲臺纔", "裡為台才")


def load_output(text, offset=0.0):
    """Rows of the tool's output, by start time. A broken line raises
    ValueError: skipping it would count as a missed sentence."""
    rows = []
    for number, line in enumerate(text.split("\n"), 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
            latency = raw.get("latency_ms")
            row = {"start": float(raw["start"]) + offset,
                   "end": float(raw["end"]) + offset,
                   "source": str(raw["source"] or ""),
                   "translated": str(raw.get("translated") or ""),
                   "speaker": str(raw.get("speaker") or ""),
                   "latency_ms": None if latency is None else float(latency)}
            if not row["end"] > row["start"]:
                raise ValueError("end is not after start")
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise ValueError(f"output line {number}: {exc!r}") from None
        rows.append(row)
    return sorted(rows, key=lambda row: row["start"])


def align(cues, rows):
    """[(cues, rows)] that were on screen together. One row may span several
    cues and the other way round; what has no partner stands alone."""
    count = len(cues)
    parent = list(range(count + len(rows)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for r, row in enumerate(rows, count):
        for c, (start, end, _words) in enumerate(cues):
            shared = min(end, row["end"]) - max(start, row["start"])
            shorter = min(end - start, row["end"] - row["start"])
            if shared > 0 and shared >= SHARED_MIN * shorter:
                parent[root(r)] = root(c)
    groups = defaultdict(lambda: ([], []))
    for i, item in enumerate([*cues, *rows]):
        groups[root(i)][i >= count].append(item)
    return list(groups.values())


def edits(want, got):
    """Levenshtein distance. Unlike report.error_rate() text around the
    match is not free: here both sides cover the same time."""
    previous = list(range(len(got) + 1))
    for i, ch in enumerate(want, 1):
        row = [i]
        for j, other in enumerate(got, 1):
            row.append(min(previous[j] + 1, row[-1] + 1,
                           previous[j - 1] + (ch != other)))
        previous = row
    return previous[-1]


def _grams(text):
    text = report.norm(to_traditional(text).translate(_VARIANTS))
    return Counter(text) + Counter(map("".join, zip(text, text[1:])))


def similarity(pairs):
    """0-1: characters and character pairs that both texts share (F1)."""
    same = total = 0
    for want, got in pairs:
        want, got = _grams(want), _grams(got)
        same += sum((want & got).values())
        total += sum(want.values()) + sum(got.values())
    return 2 * same / total if total else 0.0


def _kept(pairs, check):
    """(kept, said) of the numbers or names in (source, translation)."""
    said = lost = 0
    for source, translated in pairs:
        all_said, all_lost = check(source, translated)
        said += len(all_said)
        lost += len(all_lost)
    return said - lost, said


def _join(rows, field):
    return " ".join(row[field] for row in rows)


def measure(rows, ko_cues, zh_cues, start=None, end=None):
    """All scores for start-end (seconds; default: what the rows cover)."""
    if not rows:
        raise ValueError("the output has no sentences")
    start = rows[0]["start"] if start is None else start
    end = max(row["end"] for row in rows) if end is None else end

    def inside(a, b):
        return start <= (a + b) / 2 < end

    rows = [row for row in rows if inside(row["start"], row["end"])]
    ko_cues, zh_cues = ([cue for cue in cues if inside(cue[0], cue[1])]
                        for cues in (ko_cues, zh_cues))
    if not rows or not ko_cues or not zh_cues:
        raise ValueError(f"nothing to compare from {start:.0f} s to {end:.0f} "
                         f"s: {len(rows)} sentences, {len(ko_cues)} source "
                         f"cues, {len(zh_cues)} Chinese cues")

    groups = align(ko_cues, rows)
    errors, missed, different = [], [], []
    letters = wrong = long_cues = short_cues = short_missed = 0
    for cues, shown in groups:
        want = report.norm(" ".join(cue[2] for cue in cues))
        got = report.norm(_join(shown, "source"))
        distance = edits(want, got)
        letters += len(want)
        wrong += distance
        if distance:
            errors.append((distance, cues, shown))
        translated = any(report.norm(row["translated"]) for row in shown)
        for cue in cues:
            said = report.norm(cue[2])
            if len(said) < report.MIN_CHARS:
                short_cues += 1
                short_missed += not translated
                continue
            long_cues += 1
            if not translated:
                missed.append(cue)
            elif report.error_rate(got, said) > quality.FOUND_ERROR:
                different.append(cue)

    pairs = [(" ".join(cue[2] for cue in cues), _join(shown, "translated"))
             for cues, shown in align(zh_cues, rows)]
    shift = len(pairs) // 2
    chance = [(want, pairs[(i + shift) % len(pairs)][1])
              for i, (want, _got) in enumerate(pairs)]
    by_cue = [(" ".join(cue[2] for cue in cues), _join(shown, "translated"))
              for cues, shown in groups if cues]
    by_row = [(row["source"], row["translated"]) for row in rows]
    speakers = [row["speaker"] for row in rows if row["speaker"]]
    return {
        "start": start, "end": end, "rows": len(rows), "cues": len(ko_cues),
        "cer": wrong / letters if letters else 0.0,
        "similarity": similarity(pairs), "chance": similarity(chance),
        "long": long_cues, "missed": missed, "different": different,
        "short": short_cues, "short_missed": short_missed,
        "numbers": _kept(by_cue, quality.missing_numbers),
        "names": _kept(by_cue, quality.missing_names),
        "own_numbers": _kept(by_row, quality.missing_numbers),
        "own_names": _kept(by_row, quality.missing_names),
        "latency": sorted(row["latency_ms"] for row in rows
                          if row["latency_ms"] is not None),
        "speakers": Counter(speakers),
        "turns": sum(a != b for a, b in zip(speakers, speakers[1:])),
        "errors": sorted(errors, key=lambda item: item[0], reverse=True)}


def clock(seconds):
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def report_lines(result):
    share, latency = quality._share, result["latency"]
    lines = [
        "# 和字幕檔比對（離線，沒有改動任何東西）", "",
        f"範圍 {clock(result['start'])}–{clock(result['end'])}，工具 "
        f"{result['rows']} 句，原文字幕 {result['cues']} 句。", "",
        "**字幕若是機器產生的，這些分數只代表「和另一套機器有多像」，不是"
        "正確率。** 只能拿來比較同一片段的前後版本。", "",
        "| 項目 | 結果 |", "| --- | --- |",
        f"| 原文 CER（越低越好，可能超過 100%） | {result['cer']:.0%} |",
        f"| 譯文相似度（字面，越高越好） | {result['similarity']:.0%} |",
        f"| 　隨便配對的相似度（基準線） | {result['chance']:.0%} |",
        f"| 漏句率：同一時間沒有譯文 | "
        f"{share(len(result['missed']), result['long'])} |",
        f"| 有譯文，但原文對不上 | "
        f"{share(len(result['different']), result['long'])} |",
        f"| 短句（不到 {report.MIN_CHARS} 字）沒有譯文 | "
        f"{share(result['short_missed'], result['short'])} |",
        f"| 數字保留率：字幕原文 → 工具譯文 | {share(*result['numbers'])} |",
        f"| 數字保留率：工具原文 → 工具譯文 | "
        f"{share(*result['own_numbers'])} |",
        f"| 專名保留率：字幕原文 → 工具譯文 | {share(*result['names'])} |",
        f"| 專名保留率：工具原文 → 工具譯文 | {share(*result['own_names'])} |",
        "| 延遲 中位數／p95／最慢 | " + (
            f"{latency[len(latency) // 2]:.0f}／"
            f"{latency[int(0.95 * (len(latency) - 1))]:.0f}／"
            f"{latency[-1]:.0f} ms（{len(latency)} 句） |" if latency
            else "沒有 `latency_ms` |"),
        "| 說話者 | " + (
            "、".join(f"{name} {count} 句" for name, count
                      in result["speakers"].most_common())
            + f"，換人 {result['turns']} 次（字幕沒有標說話者，無法評分） |"
            if result["speakers"] else "沒有 `speaker` |"), "",
        "- 相似度要明顯高於基準線才有意義；意譯會讓它偏低。",
        "- 數字只算阿拉伯數字，專名只算詞庫裡有的。", ""]
    for title, cues in (("漏掉的句子", result["missed"]),
                        ("原文對不上的句子", result["different"])):
        if cues:
            lines += [f"## {title}（{len(cues)} 句）", ""]
            lines += [f"- {clock(cue[0])}「{cue[2]}」"
                      for cue in cues[:report.MAX_ROWS]] + [""]
    if result["errors"]:
        lines += ["## 原文差最多的地方", ""]
    for distance, cues, shown in result["errors"][:report.MAX_ROWS]:
        at = cues[0][0] if cues else shown[0]["start"]
        lines.append(f"- {clock(at)} 差 {distance} 字：字幕「"
                     + " ".join(cue[2] for cue in cues) + "」／工具「"
                     + report._line(_join(shown, "source")) + "」")
    return lines


def _seconds(text):
    total = 0.0
    for part in text.split(":"):  # 640, 10:40 or 0:10:40
        total = total * 60 + float(part)
    return total


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare the tool's output with subtitles, offline.")
    parser.add_argument("output", type=Path, help="JSONL, see the top of "
                                                  "this file")
    parser.add_argument("--ko", type=Path, required=True,
                        help=".vtt or .srt in the spoken language")
    parser.add_argument("--zh", type=Path, required=True,
                        help=".vtt or .srt in Traditional Chinese")
    parser.add_argument("--offset", type=_seconds, default=0.0,
                        help="where the audio starts in the video, e.g. 10:40")
    parser.add_argument("--start", type=_seconds, help="video time")
    parser.add_argument("--end", type=_seconds, help="video time")
    parser.add_argument("--out-dir", type=Path,
                        default=report.BACKEND / "logs")
    args = parser.parse_args(argv)
    try:
        texts = [path.read_text(encoding="utf-8-sig")
                 for path in (args.output, args.ko, args.zh)]
        result = measure(load_output(texts[0], args.offset),
                         *map(report.parse_cues, texts[1:]),
                         args.start, args.end)
    except (OSError, ValueError) as exc:  # also a file that is not UTF-8
        sys.exit(f"ERROR: {exc}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / f"compare-{time.strftime('%Y%m%d-%H%M%S')}.md"
    with open(path, "x", encoding="utf-8") as f:  # never overwrites a report
        f.write("\n".join(report_lines(result)) + "\n")
    print(f"CER {result['cer']:.0%}, similarity {result['similarity']:.0%} "
          f"(chance {result['chance']:.0%}), missed {len(result['missed'])}/"
          f"{result['long']}")
    print(f"Report: {path}")


if __name__ == "__main__":
    main()
