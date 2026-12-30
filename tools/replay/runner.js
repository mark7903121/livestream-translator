// Offline replay of made-up subtitles through the real extension/content.js.
// Shared by replay.html (real page) and tests/test_replay.mjs (stub page): each
// of them only loads content.js, all the rest is here and in scenarios.js.
// A classic script, because browsers refuse modules from file:// pages.
(() => {
  // content.js creates its elements in this order.
  const PARTS = ["box", "zh", "orig", "draft", "slot", "prev0", "prev1", "toast"];

  // Replaces properties and returns the function that puts them back. Chrome
  // does not let window.chrome be redefined, only assigned to.
  function swap(target, values) {
    const undo = [];
    const restore = () => { while (undo.length) undo.pop()(); };
    try {
      for (const [name, value] of Object.entries(values)) {
        const old = Object.getOwnPropertyDescriptor(target, name);
        if (old && !old.configurable) {
          target[name] = value;
          undo.push(() => { target[name] = old.value; });
        } else {
          Object.defineProperty(target, name,
            { value, configurable: true, enumerable: true, writable: true });
          undo.push(() => {
            if (old) Object.defineProperty(target, name, old);
            else delete target[name];
          });
        }
        if (target[name] !== value) throw new Error(`瀏覽器不讓測試台替換 ${name}`);
      }
    } catch (error) {
      restore();
      throw error;
    }
    return restore;
  }

  function createClock(onChange) {
    let now = 1_000_000;
    let nextId = 1;
    const timers = new Map();
    return {
      now: () => now,
      pending: () => timers.size,
      setTimeout: (fn, ms) => { timers.set(nextId, { at: now + ms, fn }); return nextId++; },
      clearTimeout: (id) => { timers.delete(id); },
      advance(ms) {
        if (!(ms >= 0 && ms < Infinity)) throw new Error(`看不懂的等待時間：${ms}`);
        const end = now + ms;
        for (;;) {
          const due = [...timers].filter(([, t]) => t.at <= end)
            .sort((a, b) => a[1].at - b[1].at)[0];
          if (!due) break;
          timers.delete(due[0]);
          now = due[1].at;
          due[1].fn();
          onChange();
        }
        now = end;
      },
    };
  }

  // One freshly loaded content.js. The caller runs it with `globals` in place
  // and puts every element it creates into `elements`, then calls start().
  function createSession(scenario) {
    const clock = createClock(record);
    const began = clock.now();
    const elements = [];
    const reports = [];
    const parts = {};
    const sent = [];
    const trace = []; // what was on screen after every change, for audit()
    let onMessage;
    let onSettings;
    const elapsed = () => clock.now() - began;
    // Only the last state of a moment gets painted.
    function record() {
      if (trace.length && trace[trace.length - 1].at === elapsed()) trace.pop();
      trace.push({ at: elapsed(), ...observe({ parts, clock, reports }) });
    }
    const { width, height } = scenario.viewport || { width: 1280, height: 720 };
    return {
      clock,
      elements,
      reports,
      parts,
      sent,
      trace,
      elapsed,
      send(message) {
        if (message.type === "wlt-subtitle") sent.push(message);
        onMessage(message);
        record();
      },
      globals: {
        Date: { now: clock.now },
        setTimeout: clock.setTimeout,
        clearTimeout: clock.clearTimeout,
        innerWidth: width,
        innerHeight: height,
        matchMedia: () => ({ matches: false }), // same result with "reduce motion" on
        chrome: {
          storage: {
            sync: {
              get: (defaults, done) => {
                onSettings = () => done({ ...defaults, ...scenario.settings });
              },
            },
            onChanged: { addListener() {} },
          },
          runtime: {
            onMessage: { addListener: (fn) => { onMessage = fn; } },
            sendMessage: (m) => { if (m.type === "drop") reports.push(m.reason); },
          },
        },
      },
      start() {
        if (!onMessage || !onSettings || elements.length !== PARTS.length) {
          throw new Error("content.js 沒有正常載入，或字幕層結構改了，測試台要跟著更新");
        }
        PARTS.forEach((name, i) => { parts[name] = elements[i]; });
        onSettings(); // Chrome answers after the script has run, not during it
      },
    };
  }

  const visible = (el) => el.style.display !== "none";

  // Browsers hand "#8fd3ff" back as "rgb(143, 211, 255)".
  function hex(color) {
    const rgb = /^rgb\((\d+), (\d+), (\d+)\)$/.exec(color || "");
    if (!rgb) return color || "";
    return "#" + rgb.slice(1).map((n) => Number(n).toString(16).padStart(2, "0")).join("");
  }

  const LABELS = {
    zh: "目前字幕", above: "上方舊句（上到下）", gray: "灰色原文", orig: "原文小字",
    color: "字幕顏色", aboveColors: "舊句顏色", opacity: "字幕不透明度",
    aboveOpacity: "舊句不透明度", toast: "頂部提示", visible: "字幕框顯示中",
    reports: "漏句計數", timers: "未結束的計時器",
  };
  function observe({ parts, clock, reports }) {
    const on = visible(parts.box);
    const text = (el) => (on && visible(el) ? el.textContent : "");
    const above = on ? [parts.prev1, parts.prev0].filter(visible) : [];
    return {
      zh: text(parts.zh),
      above: above.map((row) => row.textContent),
      gray: text(parts.draft),
      orig: text(parts.orig),
      color: hex(parts.zh.style.color),
      aboveColors: above.map((row) => hex(row.style.color)),
      opacity: parts.zh.style.opacity,
      aboveOpacity: above.map((row) => row.style.opacity),
      toast: visible(parts.toast) ? parts.toast.textContent : "",
      visible: on,
      reports: [...reports],
      timers: clock.pending(),
    };
  }

  const LAYOUT_LABELS = {
    inViewport: "整個字幕框在視窗內",
    rowsInsideBox: "每一行都沒有超出字幕框",
    noOverlap: "各行互不重疊",
    zhWraps: "長譯文自動換行",
    zhNotCut: "譯文沒有超出底色",
    aboveOneLine: "上方舊句只有一行",
    aboveEllipsis: "過長的舊句以省略號收尾",
    sourceOneLine: "原文只有一行",
  };
  // One change each that has to make the check fail: [part, property, value].
  const SABOTAGE = {
    inViewport: ["box", "bottom", "-2000px"],
    rowsInsideBox: ["zh", "transform", "translateX(2000px)"],
    noOverlap: ["zh", "marginTop", "-40px"],
    zhWraps: ["zh", "whiteSpace", "nowrap"],
    zhNotCut: ["zh", "overflowWrap", "normal"], // needs a long URL
    aboveOneLine: ["prev0", "whiteSpace", "normal"],
    aboveEllipsis: ["prev0", "textOverflow", "clip"],
    sourceOneLine: ["orig", "whiteSpace", "normal"],
  };
  const NO_LAYOUT = "未檢查（要在瀏覽器才有版面）";

  // Needs a page that really lays out text: null with the stub of the tests.
  function measure(parts) {
    if (!parts.box.getBoundingClientRect) return null;
    const rect = (el) => el.getBoundingClientRect();
    // From the content: the height of the source rows is fixed by their slot,
    // so more lines would be cut off without making the row any higher.
    const lines = (el) => {
      const style = getComputedStyle(el);
      const padding = parseFloat(style.paddingTop) + parseFloat(style.paddingBottom);
      return Math.round((el.scrollHeight - padding) / parseFloat(style.lineHeight));
    };
    const { clientWidth, clientHeight } = parts.box.ownerDocument.documentElement;
    const above = [parts.prev1, parts.prev0].filter(visible);
    const source = [parts.draft, parts.orig].filter(visible);
    const rows = [...above, parts.zh, ...source].map(rect);
    const box = rect(parts.box);
    const span = (r) => `左${Math.round(r.left)} 右${Math.round(r.right)}`
      + ` 上${Math.round(r.top)} 下${Math.round(r.bottom)}`;
    const count = (els) => els.map((el) => `${lines(el)} 行`).join("、") || "沒有這一行";
    const NEAR = 0.5; // rounding of fractional pixels
    const inside = (r, left, top, right, bottom) => r.left >= left - NEAR
      && r.top >= top - NEAR && r.right <= right + NEAR && r.bottom <= bottom + NEAR;
    return {
      inViewport: {
        ok: inside(box, 0, 0, clientWidth, clientHeight),
        actual: `${span(box)}（視窗 ${clientWidth}×${clientHeight}）`,
      },
      rowsInsideBox: {
        ok: rows.every((r) => inside(r, box.left, box.top, box.right, box.bottom)),
        actual: `框 ${span(box)}；各行 ${rows.map(span).join("／")}`,
      },
      noOverlap: {
        ok: rows.every((r, i) => !i || r.top >= rows[i - 1].bottom - NEAR),
        actual: rows.map(span).join("／"),
      },
      zhWraps: { ok: lines(parts.zh) > 1, actual: count([parts.zh]) },
      zhNotCut: {
        ok: parts.zh.scrollWidth <= parts.zh.clientWidth + 1
          && parts.zh.scrollHeight <= parts.zh.clientHeight + 1,
        actual: `內容 ${parts.zh.scrollWidth}×${parts.zh.scrollHeight}`
          + `，框 ${parts.zh.clientWidth}×${parts.zh.clientHeight}`,
      },
      aboveOneLine: {
        ok: above.length > 0 && above.every((el) => lines(el) === 1), actual: count(above),
      },
      aboveEllipsis: {
        ok: above.length > 0 && above.every((el) => el.scrollWidth > el.clientWidth
          && getComputedStyle(el).textOverflow === "ellipsis"),
        actual: above.map((el) => `內容寬 ${el.scrollWidth}，框寬 ${el.clientWidth}`).join("、")
          || "沒有這一行",
      },
      sourceOneLine: {
        ok: source.length > 0 && source.every((el) => lines(el) === 1), actual: count(source),
      },
    };
  }

  // Does one step and returns its checks: { status: pass, fail or skip, ... }.
  function applyStep(session, step) {
    if ("wait" in step) session.clock.advance(step.wait);
    else if ("send" in step) session.send({ type: "wlt-subtitle", ...step.send });
    else if ("status" in step) session.send({ type: "wlt-status", ...step.status });
    else {
      const base = { at: session.elapsed(), note: step.note, screen: observe(session) };
      if ("expect" in step) return check(session, step.expect, base);
      if ("sabotage" in step) return sabotage(session, step.sabotage, base);
      if ("audit" in step) return audit(session, step.audit, base);
      throw new Error(`看不懂的步驟：${JSON.stringify(step)}`);
    }
    return [];
  }

  function compare(base, what, expected, actual) {
    if (expected === undefined) throw new Error(`沒有寫期望值：${what}`);
    const same = JSON.stringify(actual) === JSON.stringify(expected);
    return { ...base, status: same ? "pass" : "fail", what, expected, actual };
  }

  function check(session, { layout = [], ...values }, base) {
    const checks = Object.entries(values).map(([key, expected]) => {
      if (!Object.hasOwn(LABELS, key)) throw new Error(`看不懂的檢查項目：${key}`);
      return compare(base, LABELS[key], expected, base.screen[key]);
    });
    const measured = layout.length ? measure(session.parts) : null;
    for (const key of layout) {
      const what = LAYOUT_LABELS[key];
      if (!what) throw new Error(`看不懂的版面檢查：${key}`);
      checks.push({
        ...base, what, expected: "是",
        status: !measured ? "skip" : measured[key].ok ? "pass" : "fail",
        actual: measured ? `${measured[key].ok ? "是" : "否"}，${measured[key].actual}` : NO_LAYOUT,
      });
    }
    if (!checks.length) throw new Error(`沒有寫要檢查什麼：${base.note}`);
    return checks;
  }

  // Breaks the layout on purpose, one thing at a time, and puts it back: a
  // layout check that never fails would prove nothing.
  function sabotage({ parts }, keys, base) {
    return keys.map((key) => {
      if (!Object.hasOwn(SABOTAGE, key)) throw new Error(`看不懂的版面檢查：${key}`);
      const [part, property, value] = SABOTAGE[key];
      const before = parts[part].style[property];
      parts[part].style[property] = value;
      const measured = measure(parts);
      parts[part].style[property] = before || "";
      return {
        ...base, what: `故意弄壞「${LAYOUT_LABELS[key]}」`, expected: "抓到",
        status: !measured ? "skip" : measured[key].ok ? "fail" : "pass",
        actual: measured ? `${measured[key].ok ? "沒抓到" : "抓到"}，${measured[key].actual}`
          : NO_LAYOUT,
      };
    });
  }

  // What has to hold at every single moment of a scenario, not only where it
  // has an `expect`. States the rules (README, and the 0.9 s of content.js)
  // from what a viewer sees; tests/test_replay.mjs breaks content.js to prove
  // that each rule can fail. For scenarios with unique sentences, speaker
  // marks "both", and no reset in between.
  const SHOWN_MS = 900, CUT_IN_MS = 2500, ABOVE_MS = 2800, ABOVE_ROWS = 2;
  function audit({ sent, trace, reports }, { lost: expectedLost }, base) {
    const messages = new Map(); // translation -> message
    const sources = new Map(); // gray source -> seq
    for (const m of sent) {
      if (m.translated) messages.set(m.translated, m);
      if (m.sourceOnly) sources.set(m.original, m.seq);
    }
    const named = (speaker) => /^[A-H]$/.test(speaker);
    const markOf = (speaker) => ({ "+": "［多人］", "?": "？：" })[speaker] || `${speaker}：`;
    const read = (row) => {
      const [, mark = "", text] = /^(［多人］|[A-H？]：)?([\s\S]*)$/.exec(row);
      const message = messages.get(text);
      return message && { ...message, mark };
    };

    const wrong = { text: [], order: [], short: [], mark: [], color: [], above: [], gray: [] };
    const seen = new Set();
    const raised = new Map(); // seq -> when it moved up
    const colors = new Map(); // speaker -> color
    let shown = null; // the sentence in the bottom line, and the one before it
    let before = null;
    for (const state of trace) {
      const say = (list, text) =>
        wrong[list].push(`${(state.at / 1000).toFixed(3)} 秒：${text}`);
      const above = state.above.map(read);
      const line = state.zh ? read(state.zh) : null;
      if (line === undefined || above.includes(undefined)) {
        say("text", [...state.above, state.zh].join("／"));
        continue;
      }
      const appeared = line && line.seq !== shown?.seq;
      if (appeared) {
        if (shown && line.seq < shown.seq) say("order", `${shown.seq} 之後出現 ${line.seq}`);
        if (shown && state.at - shown.at < SHOWN_MS) {
          say("short", `第 ${shown.seq} 句只停留 ${state.at - shown.at} 毫秒`);
        }
        before = shown;
        shown = { ...line, at: state.at };
      }
      if (line) {
        seen.add(line.seq);
        // The only case without a letter: same voice, nobody else on screen.
        const goesOn = before?.speaker === line.speaker && line.speaker !== "+"
          && !above.length;
        if (line.mark && line.mark !== markOf(line.speaker)) say("mark", `標錯人 ${state.zh}`);
        if (!line.mark && !goesOn) say("mark", `少了前綴 ${state.zh}`);
        if (appeared && line.mark && goesOn) say("mark", `多了前綴 ${state.zh}`);
      }
      if (above.length > ABOVE_ROWS) say("above", `上方有 ${above.length} 句`);
      above.forEach((row, i) => {
        const below = above[i + 1] || line;
        if (below && row.seq >= below.seq) say("order", `${row.seq} 排在 ${below.seq} 上面`);
        if (row.mark !== markOf(row.speaker)) say("mark", `上方舊句 ${state.above[i]}`);
        if (!raised.has(row.seq)) raised.set(row.seq, state.at);
        if (state.at - raised.get(row.seq) >= ABOVE_MS) say("above", `第 ${row.seq} 句沒有收掉`);
      });
      if (appeared && before) {
        const cutIn = named(before.speaker) && named(line.speaker)
          && before.speaker !== line.speaker && line.covers !== before.seq
          && state.at - before.at < CUT_IN_MS;
        if (cutIn !== above.some((row) => row.seq === before.seq)) {
          say("above", `第 ${before.seq} 句${cutIn ? "應該" : "不該"}上移`);
        }
      }
      [line, ...above].forEach((row, i) => {
        if (!row) return;
        const color = i ? state.aboveColors[i - 1] : state.color;
        if (!colors.has(row.speaker)) colors.set(row.speaker, color);
        if (colors.get(row.speaker) !== color) say("color", `${row.speaker} 變成 ${color}`);
      });
      if (state.gray && !(sources.get(state.gray) > (shown?.seq ?? 0))) {
        say("gray", state.gray);
      }
    }
    for (const [speaker, color] of colors) {
      const shared = [...colors].some(([other, c]) => other !== speaker && c === color);
      if (named(speaker) ? !color || shared : color) {
        wrong.color.push(`${speaker} 是${color || "白色"}`);
      }
    }

    // A sentence is seen as well when it is part of a merged one.
    for (const m of sent) if (m.covers && seen.has(m.seq)) seen.add(m.covers);
    const lost = [...new Set(sent.map((m) => m.seq))].filter((seq) => !seen.has(seq))
      .sort((a, b) => a - b);
    const counted = reports.filter((reason) => reason === "ui_never_shown").length;
    return [
      ["從沒出現過的句子", expectedLost, lost],
      ["漏句計數和實際漏掉的句數相同", lost.length, counted],
      ["畫面上只有送出過的句子", [], wrong.text],
      ["新句不會被舊句蓋掉，舊句由上到下排", [], wrong.order],
      ["每句至少停留 0.9 秒才換句", [], wrong.short],
      ["前綴：換人或上方有舊句就標，接著說不標", [], wrong.mark],
      ["顏色：每人固定一色，彼此不同", [], wrong.color],
      ["上方舊句：該上移才上移，最多兩句，準時收掉", [], wrong.above],
      ["灰色原文一定屬於還沒出現的句子", [], wrong.gray],
    ].map(([what, expected, actual]) => compare(base, what, expected, actual));
  }

  function result(scenario, checks, error) {
    const passed = !error && checks.some((c) => c.status === "pass")
      && checks.every((c) => c.status !== "fail");
    return { id: scenario.id, title: scenario.title, passed, checks, error };
  }
  function runScenario(session, scenario) {
    const checks = [];
    try {
      for (const step of scenario.steps) checks.push(...applyStep(session, step));
    } catch (error) {
      return result(scenario, checks, String(error));
    }
    return result(scenario, checks, "");
  }
  // For a scenario whose page could not even be loaded.
  const broken = (scenario, error) => result(scenario, [], String(error));

  const countOf = (checks, status) => checks.filter((c) => c.status === status).length;

  // hasLayout: false where the layout checks cannot run. Anywhere else a check
  // that did not run is no success.
  function summarize(results, { hasLayout = true } = {}) {
    const checks = results.flatMap((r) => r.checks);
    const passed = results.filter((r) => r.passed).length;
    const failed = countOf(checks, "fail"), skipped = countOf(checks, "skip");
    return {
      ok: results.length > 0 && passed === results.length && (!hasLayout || !skipped),
      passed, total: results.length, pass: countOf(checks, "pass"), fail: failed, skip: skipped,
      text: `總結：${passed}/${results.length} 個情境通過`
        + `（檢查 ${countOf(checks, "pass")} 項通過、${failed} 項失敗、${skipped} 項未檢查）`,
    };
  }

  // "5 項檢查，其中 2 項未檢查"
  function describe({ checks }) {
    const skipped = countOf(checks, "skip");
    return `${checks.length} 項檢查${skipped ? `，其中 ${skipped} 項未檢查` : ""}`;
  }

  // Failed checks always come with both values; `all` adds the others.
  function formatReport(results, { where, all = false }) {
    const lines = [`字幕離線回放測試：${where}`];
    for (const r of results) {
      lines.push(`[${r.passed ? "通過" : "失敗"}] ${r.title}（${describe(r)}）`);
      if (r.error) lines.push(`    執行錯誤：${r.error}`);
      for (const c of r.checks) {
        if (!all && c.status !== "fail") continue;
        const mark = { pass: "通過", fail: "失敗", skip: "未檢查" }[c.status];
        lines.push(`    ${mark}｜${(c.at / 1000).toFixed(3)} 秒｜${c.note}｜${c.what}`,
          `        期望 ${JSON.stringify(c.expected)}`,
          `        實際 ${JSON.stringify(c.actual)}`);
      }
    }
    lines.push(summarize(results).text);
    return lines.join("\n");
  }

  globalThis.WLTReplay = {
    swap, createSession, applyStep, runScenario, broken, summarize, describe, formatReport,
  };
})();
