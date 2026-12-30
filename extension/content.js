// Subtitle overlay injected into Weverse pages.
(() => {
  if (window.__wltInjected) return;
  window.__wltInjected = true;

  // speakerMarks: both, prefix, color or off
  const settings = { showOriginal: true, fontSize: 26, speakerMarks: "both" };
  chrome.storage.sync.get(settings, (saved) => {
    Object.assign(settings, saved);
    applySettings();
  });
  chrome.storage.onChanged.addListener((changes) => {
    for (const [key, { newValue }] of Object.entries(changes)) {
      if (key in settings) settings[key] = newValue;
    }
    applySettings();
  });

  const box = document.createElement("div");
  box.id = "wlt-subtitle-box";
  box.style.cssText = [
    // Not left:50%, which leaves only half of the window for the text.
    "position:fixed", "left:0", "right:0", "margin:0 auto",
    "width:min(920px,92vw)", "bottom:max(7%,64px)",
    "z-index:2147483647", "pointer-events:none",
    "flex-direction:column", "align-items:center", "gap:4px",
    "text-align:center", "color:#fff", "display:none",
    "font-family:'Microsoft JhengHei','PingFang TC',system-ui,sans-serif",
  ].join(";");

  // Every row has a background of its own, so one that goes away does not
  // resize the others.
  const ROW = "box-sizing:border-box;max-width:100%;border-radius:8px;"
    + "background:rgba(0,0,0,.72);";
  // An outline of shadows: -webkit-text-stroke eats into dense characters.
  const OUTLINE = "text-shadow:1px 1px 0 rgba(0,0,0,.9),-1px 1px 0 rgba(0,0,0,.9),"
    + "1px -1px 0 rgba(0,0,0,.9),-1px -1px 0 rgba(0,0,0,.9),0 2px 4px rgba(0,0,0,.6);";
  const ONE_LINE = "white-space:nowrap;overflow:hidden;text-overflow:ellipsis;"
    + "line-height:1.35;padding:2px 12px;";
  const SOURCE = ROW + ONE_LINE + "font-weight:400;text-shadow:0 1px 2px rgba(0,0,0,.9);";
  const DRAFT_COLOR = "#c8c8c8";
  const SOURCE_COLOR = "#e6e6e6";

  // The tests find the first four elements by the order they are created in.
  const zhLine = document.createElement("div");
  zhLine.style.cssText = ROW + OUTLINE + "font-weight:600;line-height:1.4;padding:4px 14px;"
    + "overflow-wrap:anywhere"; // long URLs would run out of the background
  const origLine = document.createElement("div");
  origLine.style.cssText = SOURCE + `color:${SOURCE_COLOR}`;
  // Source of the sentence whose translation is still on its way. It neither
  // replaces a translation nor holds one back, but it takes the place of the
  // source below it; the gray bar tells that it belongs to the next sentence.
  const draftLine = document.createElement("div");
  draftLine.style.cssText = SOURCE
    + `color:${DRAFT_COLOR};border-left:3px solid ${DRAFT_COLOR};display:none`;
  // Both share one slot whose height is fixed even when it is empty: the box
  // is anchored at its bottom, so the translation above stays put.
  const slot = document.createElement("div");
  slot.style.cssText = "display:flex;justify-content:center;width:100%";
  slot.append(draftLine, origLine);
  // Sentences of other speakers that were cut short, the newest first.
  const prevRows = [0, 1].map(() => {
    const row = document.createElement("div");
    row.style.cssText = ROW + OUTLINE + ONE_LINE + "font-weight:600;display:none";
    return row;
  });
  box.append(prevRows[1], prevRows[0], zhLine, slot);

  const toast = document.createElement("div");
  toast.style.cssText = [
    "position:fixed", "left:50%", "top:18px", "transform:translateX(-50%)",
    "z-index:2147483647", "pointer-events:none", "display:none",
    "background:rgba(10,125,66,.92)", "color:#fff", "border-radius:999px",
    "padding:8px 18px", "font-size:15px",
    "font-family:'Microsoft JhengHei','PingFang TC',system-ui,sans-serif",
  ].join(";");

  function mount() {
    const host = document.fullscreenElement || document.documentElement;
    if (box.parentNode !== host) host.append(box, toast);
  }
  mount();
  document.addEventListener("fullscreenchange", mount);

  let current = "";
  // When someone cuts in, the sentence before stays above for a moment.
  const OVERLAP_MS = 2500, FADE_MS = 300;
  let prev = []; // newest first: { seq, speaker, text, at, until }
  let prevTimer = null;
  let onScreen = null; // the sentence in zhLine: { seq, speaker, text, at }

  function reducedMotion() {
    return Boolean(window.matchMedia?.("(prefers-reduced-motion: reduce)").matches);
  }
  function updateBox() {
    const drafting = settings.showOriginal && draftLine.textContent !== "";
    draftLine.style.display = drafting ? "" : "none";
    origLine.style.display =
      settings.showOriginal && !drafting && origLine.textContent !== "" ? "" : "none";
    slot.style.display = settings.showOriginal ? "flex" : "none";
    zhLine.style.display = current ? "" : "none";
    box.style.display = current || drafting ? "flex" : "none";
  }
  function applySettings() {
    const scale = window.innerWidth < 640 ? 0.8 : 1;
    const size = Math.max(16, Math.round(settings.fontSize * scale));
    const srcSize = Math.max(13, Math.round(size * 0.65));
    zhLine.style.fontSize = size + "px";
    for (const row of prevRows) row.style.fontSize = Math.round(size * 0.8) + "px";
    draftLine.style.fontSize = origLine.style.fontSize = srcSize + "px";
    slot.style.height = Math.ceil(srcSize * 1.35) + 4 + "px"; // one line and its padding
    if (settings.speakerMarks === "off") prev = [];
    renderPrev();
    updateBox();
  }
  applySettings();
  window.addEventListener?.("resize", applySettings);

  function renderPrev() {
    clearTimeout(prevTimer);
    const now = Date.now();
    prev = prev.filter((p) => now < p.until + FADE_MS)
      .slice(0, window.innerHeight < 480 ? 1 : 2);
    prevRows.forEach((row, i) => {
      const p = prev[i];
      row.style.display = p ? "" : "none";
      if (!p) return;
      const marks = settings.speakerMarks;
      // Always with its letter, even where it had none as the current line.
      row.textContent = (marks === "color" ? "" : `${p.speaker}：`) + p.text;
      row.style.color = marks === "prefix" ? "" : SPEAKER_COLORS[p.speaker];
      const fading = now >= p.until;
      row.style.transition = fading && !reducedMotion() ? `opacity ${FADE_MS}ms linear` : "none";
      row.style.opacity = fading ? "0" : "1";
    });
    if (prev.length) {
      const next = Math.min(...prev.map((p) => p.until + (now < p.until ? 0 : FADE_MS)));
      prevTimer = setTimeout(renderPrev, next - now);
    }
  }

  let hideTimer = null;
  let toastTimer = null;
  let draftTimer = null;
  let draftRank = -1;
  let lastShownAt = 0;
  let pendingTimer = null;
  let pendingRank = -1;
  // Messages arrive out of order (separate recognizers, slow Chrome
  // translation), so one number decides what is newer: the sentence
  // first, then draft < final < corrected within it.
  let shownRank = -1;
  const rankOf = (m) => (m.seq || 0) * 3 + (m.partial ? 0 : m.corrected ? 2 : 1);
  // One exception: a late correction may still replace the live draft of
  // the very next sentence, which is unfinished and comes again anyway.
  const isOlder = (rank, other) =>
    rank < other && !(rank % 3 === 2 && other === rank + 1);

  // Subtitles that never made it to the screen are counted in the backend
  // window. A newer version of the same sentence is not a loss.
  function report(reason) {
    try {
      chrome.runtime.sendMessage({ target: "offscreen", type: "drop", reason })
        ?.catch?.(() => {});
    } catch {} // extension was reloaded
  }
  function reportLost(where, rank, byRank) {
    if (Math.floor(rank / 3) === Math.floor(byRank / 3)) return;
    report(`ui_${where}_${["draft", "final", "corrected"][rank % 3]}`);
  }

  function clearPending() {
    clearTimeout(pendingTimer);
    pendingTimer = null;
    pendingRank = -1;
  }

  // The backend restarts seq on every connection, so a new capture must
  // not be compared with the previous one.
  function resetSubtitles() {
    clearPending();
    clearTimeout(hideTimer);
    clearTimeout(draftTimer);
    draftLine.textContent = "";
    draftRank = -1;
    current = "";
    zhLine.textContent = "";
    origLine.textContent = "";
    prev = [];
    onScreen = null;
    renderPrev(); // hides the rows and stops their timer
    updateBox();
    shownRank = -1;
    lastShownAt = 0;
    speakers.clear();
    lettered.clear();
  }

  // Who said it, as far as the backend can tell: A-H, "?" when it cannot,
  // "+" when several people talk at once. No label at all with one speaker.
  // C is pink and not green, which looks like B's yellow to the color-blind.
  const SPEAKER_COLORS = {
    A: "#8fd3ff", B: "#ffd166", C: "#ffb3c7", D: "#a5e887",
    E: "#d5b8ff", F: "#ffa96b", G: "#7fe3d4", H: "#e6e6a1",
  };
  const speakers = new Map(); // seq -> label, of the sentences shown
  const lettered = new Set(); // seq of the sentences shown with their letter

  // Colors the line and returns what goes in front of the text.
  function markSpeaker(seq, speaker) {
    const style = settings.speakerMarks;
    const colored = style === "both" || style === "color";
    zhLine.style.color = (colored && SPEAKER_COLORS[speaker]) || "";
    if (!speaker) return "";
    speakers.set(seq, speaker);
    if (style === "off") return "";
    if (speaker === "+") return "［多人］";
    if (style === "color") return "";
    // Only where the speaker changes, or while another speaker's sentence is
    // still above: without a letter this one would seem to be theirs too.
    // Once it has a letter it keeps it, so a correction that comes after
    // the row above is gone does not make the text jump.
    let before = seq - 1;
    while (before > seq - 20 && !speakers.has(before)) before--;
    if (speakers.get(before) === speaker && !prev.length && !lettered.has(seq)) return "";
    lettered.add(seq);
    return `${speaker === "?" ? "？" : speaker}：`;
  }

  function showSource(msg) {
    const rank = rankOf(msg);
    if (rank < draftRank || msg.seq <= Math.floor(shownRank / 3)) return;
    draftRank = rank;
    draftLine.textContent = msg.original;
    updateBox();
    clearTimeout(draftTimer);
    draftTimer = setTimeout(() => {
      draftLine.textContent = "";
      updateBox();
    }, 8000);
  }

  function showSubtitle(msg) {
    if (msg.sourceOnly) {
      showSource(msg);
      return;
    }
    const { translated, original, partial } = msg;
    if (!translated) return;
    const rank = rankOf(msg);
    if (isOlder(rank, shownRank)) {
      reportLost("late", rank, shownRank);
      return;
    }
    // Partials arrive ~1/s and flicker; only refresh them every 1.4s. The
    // next sentence's first draft waits as long, because the correction of
    // the one on screen tends to arrive about 1 s after its final. Once
    // that is shown, 900ms are enough.
    // Finals are held at least 900ms so sentences do not jump past
    // before they can be read. The final or corrected version of the
    // sentence already on screen replaces it right away.
    const now = Date.now();
    const sameSentence = Math.floor(rank / 3) === Math.floor(shownRank / 3);
    const correctionShown = shownRank % 3 === 2;
    const minGap = partial ? (correctionShown ? 900 : 1400) : sameSentence ? 0 : 900;
    const wait = minGap - (now - lastShownAt);
    if (wait > 0 && current) {
      // The queue holds one message: the newest, except that a draft
      // never pushes out a final (another draft follows in a second).
      if (isOlder(rank, pendingRank) || (partial && pendingRank % 3 > 0)) {
        reportLost("throttle", rank, pendingRank);
        return;
      }
      if (pendingTimer) reportLost("throttle", pendingRank, rank);
      clearPending();
      pendingRank = rank;
      pendingTimer = setTimeout(() => {
        clearPending();
        showSubtitle(msg);
      }, wait);
      return;
    }
    // Drop whatever was queued unless it is newer than this message.
    if (pendingRank <= rank) {
      if (pendingTimer) reportLost("throttle", pendingRank, rank);
      clearPending();
    }
    // Updating the sentence on screen must not hold back the next one
    // that is already queued: it could be pushed out without being seen.
    if (!(sameSentence && pendingTimer)) lastShownAt = now;
    // The number that matters: sentences that never had a translation on
    // screen. Their gray source alone does not count as shown.
    const skipped = Math.floor(rank / 3) - Math.floor(shownRank / 3) - 1
      - (msg.covers ? 1 : 0);
    if (shownRank >= 0) {
      for (let i = 0; i < Math.min(skipped, 20); i++) report("ui_never_shown");
    }
    // Normally a single line: keeping the previous sentence on screen made
    // every sentence appear twice (current, then previous). Only when
    // another known speaker cuts in does it move up, and not when this
    // message contains it (covers).
    const wasPartial = shownRank % 3 === 0;
    const last = onScreen;
    const named = (speaker) => speaker in SPEAKER_COLORS; // not "?" or "+"
    if (!sameSentence && last && current && settings.speakerMarks !== "off"
        && last.seq !== msg.covers && named(last.speaker) && named(msg.speaker)
        && last.speaker !== msg.speaker && now - last.at < OVERLAP_MS) {
      prev.unshift({ ...last, until: now + OVERLAP_MS });
    }
    prev = prev.filter((p) => p.seq !== msg.covers);
    onScreen = {
      seq: msg.seq, speaker: msg.speaker, text: translated,
      at: sameSentence && last ? last.at : now,
    };
    renderPrev();

    shownRank = rank;
    current = translated;
    zhLine.textContent = markSpeaker(msg.seq, msg.speaker) + current;
    zhLine.style.opacity = partial ? "0.82" : "1";
    origLine.textContent = original || "";
    let brighten = false; // the gray source gives way to the final one
    if (Math.floor(draftRank / 3) <= Math.floor(rank / 3)) {
      brighten = draftLine.textContent !== "";
      draftLine.textContent = "";
    }
    updateBox();
    // The new text is there at once and only gets brighter. Fading the old
    // one out first would flicker and cost time.
    const from = !sameSentence ? 0.4 : wasPartial && !partial ? 0.82 : null;
    if (!reducedMotion()) {
      if (from !== null) {
        zhLine.animate?.([{ opacity: from }, { opacity: partial ? 0.82 : 1 }],
          { duration: 160, easing: "ease-out" });
      }
      if (brighten) {
        origLine.animate?.([{ color: DRAFT_COLOR }, { color: SOURCE_COLOR }],
          { duration: 200 });
      }
    }
    clearTimeout(hideTimer);
    hideTimer = setTimeout(() => {
      current = "";
      zhLine.textContent = ""; // the box stays while there is a gray source
      origLine.textContent = "";
      updateBox();
    }, 12000); // a sentence can last 11 s, and the next one comes after that
  }

  function showToast(text) {
    toast.textContent = text;
    toast.style.display = "";
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { toast.style.display = "none"; }, 4000);
  }

  chrome.runtime.onMessage.addListener((message) => {
    if (message.type === "wlt-subtitle") showSubtitle(message);
    else if (message.type === "wlt-status") {
      // hide: capture stopped; reset: a new capture is starting.
      if (message.hide || message.reset) resetSubtitles();
      showToast(message.text);
    }
  });
})();
