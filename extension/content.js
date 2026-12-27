// Subtitle overlay injected into livestream platform pages.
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
    "position:fixed", "left:50%", "bottom:7%", "transform:translateX(-50%)",
    "max-width:min(920px,92vw)", "z-index:2147483647", "pointer-events:none",
    "background:rgba(0,0,0,.62)", "border-radius:12px", "padding:10px 18px",
    "text-align:center", "color:#fff", "display:none",
    "font-family:'Microsoft JhengHei','PingFang TC',system-ui,sans-serif",
    "text-shadow:0 1px 3px rgba(0,0,0,.8)", "line-height:1.45",
  ].join(";");

  const zhLine = document.createElement("div");
  zhLine.style.fontWeight = "600";
  const origLine = document.createElement("div");
  origLine.style.cssText = "opacity:.75;font-size:.62em;margin-top:2px";
  // Source of the sentence whose translation is still on its way. A line of
  // its own, so it neither replaces a translation nor holds one back. On
  // top, because the box is fixed at its bottom: the translation stays put.
  const draftLine = document.createElement("div");
  draftLine.style.cssText = "color:#b4b4b4;margin-bottom:2px;display:none";
  box.append(draftLine, zhLine, origLine);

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
  function updateBox() {
    const drafting = settings.showOriginal && draftLine.textContent !== "";
    draftLine.style.display = drafting ? "" : "none";
    box.style.display = current || drafting ? "" : "none";
  }
  function applySettings() {
    zhLine.style.fontSize = settings.fontSize + "px";
    draftLine.style.fontSize = Math.round(settings.fontSize * 0.7) + "px";
    origLine.style.display = settings.showOriginal ? "" : "none";
    updateBox();
  }
  applySettings();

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
    updateBox();
    shownRank = -1;
    lastShownAt = 0;
    speakers.clear();
  }

  // Who said it, as far as the backend can tell: A-H, "?" when it cannot,
  // "+" when several people talk at once. No label at all with one speaker.
  const SPEAKER_COLORS = {
    A: "#8fd3ff", B: "#ffd166", C: "#a5e887", D: "#ffb3c7",
    E: "#d5b8ff", F: "#ffa96b", G: "#7fe3d4", H: "#e6e6a1",
  };
  const speakers = new Map(); // seq -> label, of the sentences shown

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
    // Only where the speaker changes. Decided by the sentence before this
    // one, so a correction keeps the mark its first version had.
    let before = seq - 1;
    while (before > seq - 20 && !speakers.has(before)) before--;
    if (speakers.get(before) === speaker) return "";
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
    shownRank = rank;
    current = translated;
    // Single line only: keeping the previous sentence on screen made
    // every sentence appear twice (current, then previous).
    zhLine.textContent = markSpeaker(msg.seq, msg.speaker) + current;
    zhLine.style.opacity = partial ? "0.82" : "1";
    origLine.textContent = original || "";
    if (Math.floor(draftRank / 3) <= Math.floor(rank / 3)) draftLine.textContent = "";
    updateBox();
    clearTimeout(hideTimer);
    hideTimer = setTimeout(() => {
      current = "";
      zhLine.textContent = ""; // the box stays while there is a gray line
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
