// Runs the scenarios of tools/replay with the real extension/content.js and a
// stub page. The layout checks need a browser: they are skipped here and run
// in tools/replay/replay.html. --all also prints the checks that passed.
import assert from "node:assert";
import { readFileSync } from "node:fs";
import vm from "node:vm";

const read = (path) => readFileSync(new URL(`../${path}`, import.meta.url), "utf8");
for (const filename of ["tools/replay/runner.js", "tools/replay/scenarios.js"]) {
  vm.runInThisContext(read(filename), { filename });
}
const { WLTReplay: replay, WLTScenarios: scenarios } = globalThis;
const code = read("extension/content.js");

function run(scenario, contentCode = code, use = () => {}) {
  const session = replay.createSession(scenario);
  try {
    vm.runInNewContext(contentCode, {
      ...session.globals,
      window: { ...session.globals },
      document: {
        fullscreenElement: null,
        documentElement: { append() {} },
        addEventListener() {},
        createElement() {
          const el = { style: {}, textContent: "", append() {} };
          session.elements.push(el);
          return el;
        },
      },
    }, { filename: "extension/content.js" });
    session.start();
    use(session);
  } catch (error) {
    return replay.broken(scenario, error);
  }
  return replay.runScenario(session, scenario);
}

const results = scenarios.map((scenario) => run(scenario));
console.log(replay.formatReport(results,
  { where: "Node（沒有版面）", all: process.argv.includes("--all") }));
const summary = replay.summarize(results, { hasLayout: false });
assert.ok(summary.ok, "replay scenarios failed, see the report above");
assert.equal(new Set(scenarios.map((s) => s.id)).size, scenarios.length);

// Exactly the layout checks are skipped, and the report says so. Where there
// is a layout, a skipped check is a failure.
{
  const layoutChecks = scenarios.flatMap((s) => s.steps)
    .flatMap((step) => step.sabotage || step.expect?.layout || []).length;
  assert.ok(layoutChecks > 0);
  assert.equal(summary.skip, layoutChecks);
  assert.equal(replay.summarize(results).ok, false);
  assert.match(replay.describe(results[scenarios.findIndex((s) => s.id === "long-url")]),
    /其中 \d+ 項未檢查/);
}

// The report has to notice a failure: wrong text, a broken step, no checks.
{
  const say = { send: { seq: 1, translated: "甲", speaker: "A", partial: false } };
  const bad = (steps) => run({ id: "bad", title: "故意失敗", steps });
  const wrong = bad([say, { note: "x", expect: { zh: "B：甲" } }]);
  assert.equal(wrong.passed, false);
  assert.equal(wrong.checks[0].actual, "A：甲");
  const text = replay.formatReport([wrong], { where: "test" });
  assert.match(text, /期望 "B：甲"/);
  assert.match(text, /實際 "A：甲"/);
  assert.match(text, /0\/1/);
  const good = { note: "x", expect: { zh: "A：甲" } };
  assert.equal(bad([say, good]).passed, true);
  for (const step of [
    { note: "x", expect: { typo: 1 } }, // no such check
    { note: "x", expect: { zh: undefined } }, // no expected value
    { note: "x", expect: {} }, // checks nothing
    { note: "x", expect: { layout: ["typo"] } },
    { note: "x", sabotage: ["typo"] },
    { wait: undefined },
    { typo: 1 },
  ]) {
    assert.equal(bad([say, good, step]).passed, false, JSON.stringify(step));
  }
  assert.equal(bad([say]).passed, false);
  assert.equal(replay.summarize([]).ok, false);
}

// Break content.js in one place each: the audit of the dense minute has to
// name the rule that is violated. If a snippet is gone, update it here.
{
  const dense = scenarios.find((s) => s.id === "dense");
  for (const [from, to, rule] of [
    [" && !prev.length && !lettered", " && !lettered", /^前綴/],
    ["if (isOlder(rank, shownRank))", "if (false)", /^新句不會被舊句蓋掉/],
    ['report("ui_never_shown")', "undefined", /^漏句計數/],
    ["sameSentence ? 0 : 900", "0", /^每句至少停留/],
    ["now - last.at < OVERLAP_MS", "false", /^上方舊句/],
    ["colored && SPEAKER_COLORS[speaker]", "colored && SPEAKER_COLORS.A", /^顏色/],
    [" || msg.seq <= Math.floor(shownRank / 3)", "", /^灰色原文/],
  ]) {
    assert.equal(code.split(from).length, 2, `not exactly once in content.js: ${from}`);
    const result = run(dense, code.replace(from, () => to));
    assert.equal(result.error, "", from);
    assert.equal(result.passed, false, from);
    const failed = result.checks.filter((c) => c.status === "fail").map((c) => c.what);
    assert.ok(failed.some((what) => rule.test(what)), `${from}: only ${failed.join("、")}`);
  }
}

// The scenarios for silence, music, gray source without a subtitle and made-up
// URLs, and the older one for the prefix of A, B, B: still there, and each fails once content.js behaves
// differently. The last change to url-hallucination is a guard that would hide
// URLs: that scenario describes what happens today and has to notice it.
for (const [id, from, to] of [
  ["abb-prefix", " && !prev.length && !lettered", " && !lettered"],
  ["silence", "if (!translated) return;", ""],
  ["silence", 'settings.showOriginal && draftLine.textContent !== ""', "settings.showOriginal"],
  ["music", "}, 12000);", "}, 60000);"],
  ["music", 'report("ui_never_shown")', "undefined"],
  ["gray-no-words", "}, 8000);", "}, 60000);"],
  ["gray-no-words", "}, 8000);", "}, 4000);"],
  ["gray-no-words", "Math.floor(draftRank / 3) <= Math.floor(rank / 3)",
    "Math.floor(draftRank / 3) === Math.floor(rank / 3)"],
  ["url-hallucination", "if (!translated) return;",
    "if (!translated || /www\\./.test(translated)) return;"],
]) {
  const scenario = scenarios.find((s) => s.id === id);
  assert.ok(scenario, `scenario is gone: ${id}`);
  assert.equal(code.split(from).length, 2, `not exactly once in content.js: ${from}`);
  const result = run(scenario, code.replace(from, () => to));
  assert.equal(result.error, "", `${id}: ${from}`);
  assert.equal(result.passed, false, `${id} did not notice: ${from}`);
}

// Long URLs. Whether they really fit is measured in the browser; here only
// that the rules are there: the translation breaks, all other rows are cut.
{
  let seen = 0;
  run({ id: "css", title: "css", steps: [] }, code, ({ parts }) => {
    assert.match(parts.zh.style.cssText, /(^|;)overflow-wrap:anywhere(;|$)/);
    assert.doesNotMatch(parts.zh.style.cssText, /nowrap|overflow:hidden|;;/);
    for (const name of ["prev0", "prev1", "orig", "draft"]) {
      assert.match(parts[name].style.cssText,
        /white-space:nowrap;overflow:hidden;text-overflow:ellipsis/);
      seen++;
    }
  });
  assert.equal(seen, 4); // run() catches errors
}

// window.chrome cannot be redefined in Chrome, only assigned to. Everything
// is put back, also when something cannot be replaced at all.
{
  const page = { width: 1 };
  Object.defineProperty(page, "chrome",
    { value: "real", writable: true, enumerable: true, configurable: false });
  Object.defineProperty(page, "fixed", { value: "real" });
  const restore = replay.swap(page, { chrome: "fake", width: 2, extra: 3 });
  assert.deepEqual([page.chrome, page.width, page.extra], ["fake", 2, 3]);
  restore();
  assert.deepEqual([page.chrome, page.width, "extra" in page], ["real", 1, false]);
  assert.throws(() => replay.swap(page, { width: 2, chrome: "fake", fixed: "fake" }));
  assert.deepEqual([page.chrome, page.width, page.fixed], ["real", 1, "real"]);
}

// The page uses the same files, the real content.js, and nothing from outside.
{
  const html = read("tools/replay/replay.html");
  assert.deepEqual([...html.matchAll(/<script src="([^"]+)"/g)].map((m) => m[1]),
    ["runner.js", "scenarios.js"]);
  assert.match(html, /CONTENT = "\.\.\/\.\.\/extension\/content\.js"/);
  assert.doesNotMatch(html, /type="module"|<link|<img|@import|url\(/);
  const inline = /<script>\n([\s\S]*)<\/script>/.exec(html)[1];
  new vm.Script(inline, { filename: "replay.html" }); // at least it parses
  // example.com is reserved for examples, and only ever shown as text.
  for (const text of [html, read("tools/replay/runner.js"), read("tools/replay/scenarios.js")]) {
    assert.doesNotMatch(text,
      /https?:\/\/(?!example\.com\/)|\bfetch\(|XMLHttpRequest|WebSocket|sendBeacon/);
  }
}
console.log("replay tests passed");
