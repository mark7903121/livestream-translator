// Runs the real extension/content.js with a stub page and a fake clock.
import assert from "node:assert";
import { readFileSync } from "node:fs";
import vm from "node:vm";

const code = readFileSync(new URL("../extension/content.js", import.meta.url), "utf8");

function load() {
  let now = 1_000_000;
  let nextId = 1;
  const timers = new Map();
  const elements = [];
  const reports = [];
  let onMessage;
  let settingsLoaded;
  const context = {
    window: {},
    Date: { now: () => now },
    setTimeout: (fn, ms) => { timers.set(nextId, { at: now + ms, fn }); return nextId++; },
    clearTimeout: (id) => { timers.delete(id); },
    document: {
      fullscreenElement: null,
      documentElement: { append() {} },
      addEventListener() {},
      createElement() {
        const el = { style: {}, textContent: "", append() {} };
        elements.push(el);
        return el;
      },
    },
    chrome: {
      storage: {
        sync: { get: (_defaults, cb) => { settingsLoaded = cb; } },
        onChanged: { addListener() {} },
      },
      runtime: {
        onMessage: { addListener: (fn) => { onMessage = fn; } },
        sendMessage: (m) => { if (m.type === "drop") reports.push(m.reason); },
      },
    },
  };
  vm.runInNewContext(code, context);
  const [box, zhLine, origLine, draftLine] = elements;
  return {
    zhLine,
    origLine,
    source: (seq, original, partial = false) =>
      onMessage({ type: "wlt-subtitle", seq, translated: "", original, partial, sourceOnly: true }),
    merged: (seq, translated) => onMessage({
      type: "wlt-subtitle", seq, translated, partial: false, corrected: true, covers: seq - 1 }),
    gray: () => (box.style.display === "none" || draftLine.style.display === "none"
      ? "" : draftLine.textContent),
    reports,
    settingsLoaded: (saved) => settingsLoaded(saved),
    status: (extra) => onMessage({ type: "wlt-status", text: "x", ...extra }),
    draft: (seq, translated) => onMessage({ type: "wlt-subtitle", seq, translated, partial: true }),
    final: (seq, translated, speaker) =>
      onMessage({ type: "wlt-subtitle", seq, translated, speaker, partial: false }),
    corrected: (seq, translated, speaker) =>
      onMessage({ type: "wlt-subtitle", seq, translated, speaker, partial: false, corrected: true }),
    advance(ms) {
      const end = now + ms;
      for (;;) {
        const due = [...timers].filter(([, t]) => t.at <= end).sort((a, b) => a[1].at - b[1].at)[0];
        if (!due) break;
        timers.delete(due[0]);
        now = due[1].at;
        due[1].fn();
      }
      now = end;
    },
    shown: () => (box.style.display === "none" ? "" : zhLine.textContent),
    // Sentences moved up when someone cut in, from top to bottom.
    above: () => (box.style.display === "none" ? [] : [elements[6], elements[5]]
      .filter((row) => row.style.display !== "none").map((row) => row.textContent)),
  };
}

// Audit report timing: draft B is queued, then the final arrives first.
{
  const page = load();
  page.draft(1, "草稿A");
  page.advance(1000);
  page.draft(1, "草稿B"); // queued until 1.4 s
  assert.equal(page.shown(), "草稿A");
  page.advance(200);
  page.final(1, "定稿");
  assert.equal(page.shown(), "定稿");
  page.advance(5000);
  assert.equal(page.shown(), "定稿");
}

// A late draft or final never replaces something newer.
{
  const page = load();
  page.corrected(3, "修正3");
  page.advance(2000);
  page.final(3, "定稿3"); // slow Chrome translation
  page.draft(3, "草稿3");
  page.draft(2, "草稿2");
  page.corrected(2, "修正2");
  page.advance(3000);
  assert.equal(page.shown(), "修正3");
}

// A late draft does not push a queued final out of the queue either.
{
  const page = load();
  page.final(1, "定稿1");
  page.advance(300);
  page.final(2, "定稿2"); // queued until 0.9 s
  page.draft(2, "草稿2");
  page.draft(3, "下一句草稿");
  page.advance(700);
  assert.equal(page.shown(), "定稿2");
}

// The final replaces the draft of its own sentence at once, and is then held
// for 900 ms itself.
{
  const page = load();
  page.draft(1, "草稿1");
  page.advance(100);
  page.final(1, "定稿1");
  assert.equal(page.shown(), "定稿1");
  page.advance(800);
  page.final(2, "定稿2");
  page.advance(99);
  assert.equal(page.shown(), "定稿1");
  page.advance(1);
  assert.equal(page.shown(), "定稿2");
}
// ...without holding back a newer sentence that is already queued.
{
  const page = load();
  page.draft(1, "草稿1");
  page.advance(100);
  page.final(2, "定稿2"); // queued until 0.9 s
  page.final(1, "定稿1"); // slow Chrome translation
  assert.equal(page.shown(), "定稿1");
  page.advance(799);
  assert.equal(page.shown(), "定稿1");
  page.advance(1);
  assert.equal(page.shown(), "定稿2");
  assert.deepEqual(page.reports, []);
}
// ...and a queued correction of the previous sentence is reported as lost.
{
  const page = load();
  page.final(1, "定稿1");
  page.advance(2000);
  page.draft(2, "草稿2");
  page.advance(100);
  page.corrected(1, "修正1"); // queued
  page.final(2, "定稿2");
  assert.equal(page.shown(), "定稿2");
  page.advance(2000);
  assert.equal(page.shown(), "定稿2");
  assert.deepEqual(page.reports, ["ui_throttle_corrected"]);
}

// Correction of the sentence on screen: no 900 ms wait.
{
  const page = load();
  page.final(1, "定稿");
  page.advance(100);
  page.corrected(1, "修正");
  assert.equal(page.shown(), "修正");
}

// ...and it does not throw away a newer sentence that is queued.
{
  const page = load();
  page.final(1, "定稿1");
  page.advance(100);
  page.final(2, "定稿2");
  page.corrected(1, "修正1");
  assert.equal(page.shown(), "修正1");
  page.advance(2000);
  assert.equal(page.shown(), "定稿2");
}

// Other sentences keep their gaps: finals 900 ms, and so do drafts once the
// sentence on screen has its correction.
{
  const page = load();
  page.final(1, "定稿1");
  page.advance(100);
  page.corrected(2, "修正2");
  page.advance(799);
  assert.equal(page.shown(), "定稿1");
  page.advance(1);
  assert.equal(page.shown(), "修正2");
  page.draft(3, "草稿3");
  page.advance(899);
  assert.equal(page.shown(), "修正2");
  page.advance(1);
  assert.equal(page.shown(), "草稿3");
}
// Before that a draft waits 1400 ms, which leaves time for the correction.
{
  const page = load();
  page.final(1, "定稿1");
  page.draft(2, "草稿2");
  page.advance(1399);
  assert.equal(page.shown(), "定稿1");
  page.advance(1);
  assert.equal(page.shown(), "草稿2");
  page.draft(2, "草稿2b");
  page.advance(1399);
  assert.equal(page.shown(), "草稿2");
  page.advance(1);
  assert.equal(page.shown(), "草稿2b");
}

// Stop and start clear the queue and the order: seq starts at 1 again.
for (const flag of ["hide", "reset"]) {
  const page = load();
  page.final(9, "舊");
  page.advance(100);
  page.final(10, "舊的排隊");
  page.status({ [flag]: true });
  assert.equal(page.shown(), "");
  page.advance(3000);
  assert.equal(page.shown(), "");
  page.draft(1, "新");
  assert.equal(page.shown(), "新");
}
// Ordinary status messages leave the subtitle alone.
{
  const page = load();
  page.final(1, "定稿");
  page.status({});
  assert.equal(page.shown(), "定稿");
}
console.log("subtitle order tests passed");

// A late correction of the sentence on screen does not restart the 900 ms
// hold for the next sentence, which is already queued.
{
  const page = load();
  page.final(1, "定稿1");
  page.advance(100);
  page.final(2, "定稿2");
  page.advance(700);
  page.corrected(1, "修正1");
  assert.equal(page.shown(), "修正1");
  page.advance(100);
  assert.equal(page.shown(), "定稿2");
  assert.deepEqual(page.reports, []);
}

// Lost subtitles are reported, with the sentence that was never visible.
{
  const page = load();
  page.final(1, "定稿1");
  page.advance(100);
  page.final(2, "定稿2");
  page.final(3, "定稿3"); // pushes 2 out of the queue
  page.advance(2000);
  assert.equal(page.shown(), "定稿3");
  page.corrected(2, "修正2"); // too late
  assert.deepEqual(page.reports,
    ["ui_throttle_final", "ui_never_shown", "ui_late_corrected"]);
}

// Newer versions of the same sentence are no loss.
{
  const page = load();
  page.draft(1, "草稿A");
  page.advance(100);
  page.draft(1, "草稿B");
  page.final(1, "定稿");
  page.corrected(1, "修正");
  page.advance(2000);
  page.final(1, "定稿");
  assert.equal(page.shown(), "修正");
  assert.deepEqual(page.reports, []);
}

// A late correction replaces the live draft of the next sentence, even with
// another draft queued, but never its final version.
{
  const page = load();
  page.final(1, "定稿1");
  page.advance(2000);
  page.draft(2, "草稿2");
  page.advance(100);
  page.draft(2, "草稿2b"); // queued
  page.corrected(1, "修正1");
  assert.equal(page.shown(), "草稿2");
  page.advance(800);
  assert.equal(page.shown(), "修正1");
  page.final(2, "定稿2");
  page.advance(900);
  assert.equal(page.shown(), "定稿2");
  page.corrected(1, "修正1");
  page.advance(2000);
  assert.equal(page.shown(), "定稿2");
  assert.deepEqual(page.reports, ["ui_throttle_draft", "ui_late_corrected"]);
}
// Two sentences back is too far, even if only a draft is on screen.
{
  const page = load();
  page.final(2, "定稿2");
  page.advance(2000);
  page.draft(3, "草稿3");
  page.corrected(1, "修正1");
  page.advance(1000);
  assert.equal(page.shown(), "草稿3");
}
// Without any correction the draft version stays on screen.
{
  const page = load();
  page.final(1, "定稿1");
  page.advance(7900);
  assert.equal(page.shown(), "定稿1");
}
console.log("subtitle loss report tests passed");

// An untranslated draft has a gray line of its own. It neither replaces the
// translation on screen nor keeps a late one of an older sentence away.
{
  const page = load();
  page.source(1, "원문1");
  assert.equal(page.gray(), "원문1");
  assert.equal(page.shown(), "");
  page.advance(1000);
  page.source(2, "원문2");
  page.source(3, "원문3");
  page.corrected(1, "修正1");
  assert.equal(page.shown(), "修正1"); // at once: no gap to keep
  assert.equal(page.gray(), "원문3");
  page.advance(900);
  page.corrected(2, "修正2");
  assert.equal(page.shown(), "修正2");
  assert.equal(page.gray(), "원문3");
  page.advance(900);
  page.corrected(3, "修正3");
  assert.equal(page.shown(), "修正3");
  assert.equal(page.gray(), "");
  page.source(3, "늦은 원문"); // its translation is there already
  assert.equal(page.gray(), "");
  assert.deepEqual(page.reports, []);
}
// The final draft is not replaced by a partial one that arrives late.
{
  const page = load();
  page.source(1, "정식");
  page.source(1, "부분", true);
  assert.equal(page.gray(), "정식");
}
// The translation goes after 12 s, longer than the longest sentence, and the
// gray line after 8 s of its own; the box stays as long as one is left.
{
  const page = load();
  page.corrected(1, "修正1");
  page.advance(5000);
  page.source(2, "원문2");
  page.advance(6999);
  assert.equal(page.shown(), "修正1");
  page.advance(1);
  assert.equal(page.shown(), "");
  assert.equal(page.gray(), "원문2");
  page.advance(5000);
  assert.equal(page.gray(), "");
  page.source(3, "원문3");
  page.status({ reset: true });
  assert.equal(page.gray(), "");
  page.source(1, "새 원문");
  assert.equal(page.gray(), "새 원문");
}
// Without "show original" there is no gray line either.
{
  const page = load();
  page.settingsLoaded({ showOriginal: false });
  page.source(1, "원문1");
  assert.equal(page.gray(), "");
  page.corrected(1, "修正1");
  assert.equal(page.shown(), "修正1");
}
// A sentence without a translation counts as never shown, but not one that is
// part of the next.
for (const [kind, reports] of [["corrected", ["ui_never_shown"]], ["merged", []]]) {
  const page = load();
  page.corrected(1, "修正1");
  page.advance(1000);
  page.source(2, "원문2");
  page[kind](3, "修正3");
  assert.equal(page.shown(), "修正3");
  assert.deepEqual(page.reports, reports);
}
console.log("gray source line tests passed");

// M8: saved settings are applied after they are loaded.
{
  const page = load();
  page.settingsLoaded({ showOriginal: false, fontSize: 40 });
  assert.equal(page.zhLine.style.fontSize, "40px");
  assert.equal(page.origLine.style.display, "none");
}
console.log("subtitle settings tests passed");

// Speaker marks: only where the speaker changes, and a correction keeps the
// mark of its sentence.
{
  const page = load();
  const say = (kind, seq, text, speaker) => {
    page.advance(kind === "corrected" ? 0 : 2000);
    page[kind](seq, text, speaker);
    return page.shown();
  };
  assert.equal(say("final", 1, "甲", "A"), "A：甲");
  const colorOfA = page.zhLine.style.color;
  assert.match(colorOfA, /^#/);
  assert.equal(say("corrected", 1, "甲2", "A"), "A：甲2");
  assert.equal(say("final", 2, "乙", "A"), "乙");
  assert.equal(page.zhLine.style.color, colorOfA);
  assert.equal(say("draft", 3, "草稿"), "草稿"); // nobody knows yet
  assert.equal(page.zhLine.style.color, "");
  assert.equal(say("final", 3, "丙", "B"), "B：丙");
  assert.notEqual(page.zhLine.style.color, colorOfA);
  assert.equal(say("final", 4, "丁", "?"), "？：丁");
  assert.equal(page.zhLine.style.color, "");
  assert.equal(say("final", 5, "戊", "+"), "［多人］戊");
  assert.equal(say("final", 6, "己", "+"), "［多人］己");
  assert.equal(say("final", 7, "庚", "B"), "B：庚");
  page.status({ reset: true });
  assert.equal(say("final", 8, "辛", "B"), "B：辛");
}
for (const [speakerMarks, text, many, colored] of [
  ["prefix", "A：甲", "［多人］乙", false],
  ["color", "甲", "［多人］乙", true],
  ["off", "甲", "乙", false],
]) {
  const page = load();
  page.settingsLoaded({ speakerMarks });
  page.final(1, "甲", "A");
  assert.equal(page.shown(), text);
  assert.equal(page.zhLine.style.color !== "", colored);
  page.advance(2000);
  page.final(2, "乙", "+");
  assert.equal(page.shown(), many);
}
console.log("speaker mark tests passed");

// Another speaker within 2.5 s: the sentence before moves up. Not later.
for (const [gap, above] of [[1000, ["A：甲"]], [2499, ["A：甲"]], [2500, []]]) {
  const page = load();
  page.final(1, "甲", "A");
  assert.deepEqual(page.above(), []);
  page.advance(gap);
  page.final(2, "乙", "B");
  assert.equal(page.shown(), "B：乙");
  assert.deepEqual(page.above(), above);
}
// The same speaker going on stays on one line, without a second letter.
{
  const page = load();
  page.final(1, "甲", "A");
  page.advance(1000);
  page.final(2, "乙", "A");
  assert.equal(page.shown(), "乙");
  assert.deepEqual(page.above(), []);
}
// A, B, B: while A is still above, the second B needs its letter as well.
for (const [speakerMarks, text, above] of [
  ["prefix", "B：丙", ["A：甲"]],
  ["both", "B：丙", ["A：甲"]],
  ["color", "丙", ["甲"]],
  ["off", "丙", []],
]) {
  const page = load();
  page.settingsLoaded({ speakerMarks });
  page.final(1, "甲", "A");
  page.advance(1000);
  page.final(2, "乙", "B");
  page.advance(1000);
  page.final(3, "丙", "B");
  assert.equal(page.shown(), text);
  assert.deepEqual(page.above(), above);
}
// Its correction keeps the letter, whether A is still above or gone. The next
// B has nothing above it, so neither it nor its correction gets one.
for (const [delay, above] of [[100, ["A：甲"]], [1799, ["A：甲"]], [1800, []]]) {
  const page = load();
  page.settingsLoaded({ speakerMarks: "prefix" });
  page.final(1, "甲", "A");
  page.advance(1000);
  page.final(2, "乙", "B"); // A stays above for 2.5 s and fades for 0.3 s
  page.advance(1000);
  page.final(3, "丙", "B");
  page.advance(delay);
  assert.equal(page.shown(), "B：丙");
  assert.deepEqual(page.above(), above);
  page.corrected(3, "丙2", "B");
  assert.equal(page.shown(), "B：丙2");
  assert.deepEqual(page.above(), above);
  page.advance(3000);
  page.final(4, "丁", "B");
  assert.equal(page.shown(), "丁");
  assert.deepEqual(page.above(), []);
  page.advance(100);
  page.corrected(4, "丁2", "B");
  assert.equal(page.shown(), "丁2");
}
// A reset clears the rows above and which sentences had a letter.
{
  const page = load();
  page.final(1, "甲", "A");
  page.advance(1000);
  page.final(2, "乙", "B");
  page.advance(1000);
  page.final(3, "丙", "B");
  page.status({ reset: true });
  assert.deepEqual(page.above(), []);
  page.final(2, "新乙", "B");
  assert.deepEqual(page.above(), []);
  page.advance(1000);
  page.final(3, "新丙", "B");
  assert.equal(page.shown(), "新丙");
}
console.log("speaker overlap tests passed");
