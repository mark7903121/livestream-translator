// Runs the real extension/offscreen.js against stubs, to check that the
// Chrome fallback is really used and source text never poses as a translation.
import assert from "node:assert";

const realSetTimeout = globalThis.setTimeout;
const wait = (ms = 10) => new Promise((resolve) => realSetTimeout(resolve, ms));
globalThis.setTimeout = (fn, ms) => realSetTimeout(fn, ms === 3000 ? 30 : ms);
console.error = () => {}; // failures below are provoked on purpose

let socket;
let onMessage;
let chromeReply = async () => "";
const subtitles = [];
const stopReasons = [];
const define = (name, value) =>
  Object.defineProperty(globalThis, name, { value, configurable: true, writable: true });

define("WebSocket", class {
  static OPEN = 1;
  readyState = 1;
  sent = [];
  audio = []; // samples per message
  constructor() { socket = this; }
  send(data) {
    if (typeof data === "string") this.sent.push(JSON.parse(data));
    else this.audio.push(new Int16Array(data).length);
  }
  close() {}
});
define("chrome", {
  runtime: {
    sendMessage: async (m) => {
      if (m.type === "subtitle") subtitles.push(m.payload);
      if (m.type === "stopped") stopReasons.push(m.reason);
    },
    onMessage: { addListener: (fn) => { onMessage = fn; } },
  },
});
// start() stops here, after the socket handlers are in place.
define("navigator", { mediaDevices: { getUserMedia: () => new Promise(() => {}) } });
define("Translator", {
  // The Japanese language pack is not installed.
  availability: async ({ sourceLanguage }) => (sourceLanguage === "ja" ? "unavailable" : "available"),
  create: async () => ({ translate: (text) => chromeReply(text) }),
});

const { downsampleToInt16 } = await import("../extension/offscreen.js");
onMessage({ target: "offscreen", type: "start", streamId: "x" });
await wait();
socket.onopen();
await wait();

async function receive(message) {
  subtitles.length = 0;
  socket.sent.length = 0;
  await socket.onmessage({ data: JSON.stringify(message) });
  await wait();
  return {
    shown: subtitles.at(-1),
    drops: socket.sent.filter((m) => m.type === "drop").map((m) => m.reason),
  };
}

// Reported case 3, no Chrome translation either: marked as source text.
const cake = "アップでね、公開する、ケーキ";
{
  const { shown, drops } = await receive({ type: "transcript", seq: 1, lang: "ja", text: cake });
  assert.equal(shown.translated, `［原文］${cake}`);
  assert.equal(shown.original, "");
  assert.deepEqual(drops, ["ui_chrome_unavailable"]);
}
{
  const { shown } = await receive({
    type: "corrected", seq: 1, lang: "ja", text: cake, translated: "", translation_failed: true });
  assert.equal(shown.translated, `［原文］${cake}`);
}

// HY-MT failed, Chrome works: its translation is shown.
chromeReply = async () => "看這個";
{
  const { shown, drops } = await receive({
    type: "corrected", seq: 2, lang: "ko", text: "이거 봐", translated: "", translation_failed: true });
  assert.equal(shown.translated, "看這個");
  assert.equal(shown.original, "이거 봐");
  assert.equal(shown.corrected, true);
  assert.deepEqual(drops, []);
}

// HY-MT worked: used as it is, Chrome is not asked.
chromeReply = async () => { throw new Error("must not be called"); };
{
  const { shown, drops } = await receive({
    type: "corrected", seq: 3, lang: "ko", text: "이거 봐", translated: "看這裡", translation_failed: false,
    speaker: "B" });
  assert.equal(shown.translated, "看這裡");
  assert.equal(shown.speaker, "B");
  assert.deepEqual(drops, []);
}

// Speech the backend did not understand: Chrome does not get to translate it.
for (const text of ["Elfader, der elfader", ""]) {
  const { shown, drops } = await receive({
    type: "corrected", seq: 3, lang: text ? "en" : "yue", text, translated: "［聽不清］", translation_failed: false });
  assert.equal(shown.translated, "［聽不清］");
  assert.equal(shown.original, text);
  assert.deepEqual(drops, []);
}

// The draft was translated; an untranslated correction does not replace it.
{
  chromeReply = async () => "看這個";
  await receive({ type: "transcript", seq: 4, lang: "ko", text: "이거 봐" });
  chromeReply = async (text) => text; // echo
  const { shown, drops } = await receive({
    type: "corrected", seq: 4, lang: "ko", text: "이거 봐요", translated: "", translation_failed: true });
  assert.equal(shown, undefined);
  assert.deepEqual(drops, ["ui_chrome_echo", "ui_correction_untranslated"]);
}

// An echo from Chrome never makes the sentence disappear: draft, final and
// correction all show the source, or say that nothing was understood.
{
  chromeReply = async (text) => text;
  for (const type of ["partial", "transcript", "corrected"]) {
    const { shown, drops } = await receive({
      type, seq: 6, lang: "ko", text: "이거 봐", translated: "", translation_failed: true });
    assert.equal(shown.translated, "［原文］이거 봐");
    assert.deepEqual(drops, ["ui_chrome_echo"]);
  }
  const { shown } = await receive({
    type: "corrected", seq: 7, lang: "ko", text: "", translated: "", translation_failed: true });
  assert.equal(shown.translated, "［聽不清］");
}

// Drafts marked by the backend are shown as source only. Chrome is not asked,
// and the correction brings the translation.
{
  chromeReply = async () => { throw new Error("must not be called"); };
  for (const type of ["partial", "transcript"]) {
    const { shown, drops } = await receive({
      type, seq: 8, lang: "ko", text: "이거 봐", translate: false });
    assert.deepEqual(shown, {
      translated: "", original: "이거 봐", seq: 8, sourceOnly: true, partial: type === "partial" });
    assert.deepEqual(drops, []);
  }
  const { shown } = await receive({
    type: "corrected", seq: 8, lang: "ko", text: "이거 봐", translated: "看這裡", covers: 7 });
  assert.equal(shown.translated, "看這裡");
  assert.equal(shown.covers, 7);
}

// A hanging Chrome translator no longer blocks the drafts.
{
  chromeReply = () => new Promise(() => {});
  receive({ type: "partial", seq: 5, lang: "ko", text: "이거 봐" });
  await wait(60);
  assert.equal(subtitles.at(-1).translated, "［原文］이거 봐");
  chromeReply = async () => "看這個";
  const { shown } = await receive({ type: "partial", seq: 5, lang: "ko", text: "이거 봐요" });
  assert.equal(shown.translated, "看這個");
  assert.equal(shown.partial, true);
}

// Reasons from content.js are passed on to the backend.
{
  socket.sent.length = 0;
  onMessage({ target: "offscreen", type: "drop", reason: "ui_never_shown" });
  assert.deepEqual(socket.sent, [{ type: "drop", reason: "ui_never_shown" }]);
}
console.log("offscreen fallback tests passed");

// M3: resampling to 16 kHz. The state starts over when the rate changes,
// which every call below does.
{
  const sine = (hz, rate) =>
    Float32Array.from({ length: rate }, (_, i) => 0.5 * Math.sin((2 * Math.PI * hz * i) / rate));
  const inChunks = (input, rate, size) => {
    const out = [];
    for (let i = 0; i < input.length; i += size) {
      out.push(...downsampleToInt16(input.subarray(i, i + size), rate));
    }
    return out;
  };
  for (const hz of [1000, 5000, 10000]) {
    for (const rate of [48000, 44100]) {
      const whole = [...downsampleToInt16(sine(hz, rate), rate)];
      assert.ok(whole.length > 15900 && whole.length <= 16000, `${whole.length} samples`);
      let error = 0; // against the ideal result, without the onset
      for (let i = 100; i < whole.length; i++) {
        const ideal = hz < 8000 ? 0.5 * Math.sin((2 * Math.PI * hz * i) / 16000) : 0;
        error = Math.max(error, Math.abs(whole[i] / 32767 - ideal));
      }
      assert.ok(error < 0.01, `${hz} Hz at ${rate} Hz: off by ${error}`);
      downsampleToInt16(new Float32Array(1), 8000); // reset
      assert.deepEqual(inChunks(sine(hz, rate), rate, 128), whole);
    }
  }
  console.log("resampling tests passed");
}

// The message that stays on screen says what to do.
{
  onMessage({ target: "offscreen", type: "start", streamId: "x" });
  await wait();
  socket.onerror();
  await wait();
  assert.match(stopReasons.at(-1), /start-backend\.bat/);

  onMessage({ target: "offscreen", type: "start", streamId: "x" });
  await wait();
  socket.onopen();
  socket.onclose();
  await wait();
  assert.equal(stopReasons.length, 2);
  assert.match(stopReasons.at(-1), /start-backend\.bat/);
  console.log("stop reason tests passed");
}

// Sound goes out every 40 ms: the backend can only react once it is there.
{
  let port;
  define("AudioContext", class {
    sampleRate = 48000;
    audioWorklet = { addModule: async () => {} };
    createMediaStreamSource() { return { connect() {} }; }
    async close() {}
  });
  define("AudioWorkletNode", class {
    constructor() { port = this.port = {}; }
  });
  chrome.runtime.getURL = (path) => path;
  navigator.mediaDevices.getUserMedia = async () => ({ getTracks: () => [] });
  onMessage({ target: "offscreen", type: "start", streamId: "x" });
  await wait();
  socket.onopen();
  await wait();
  for (let i = 0; i < 375; i++) port.onmessage({ data: new Float32Array(128) }); // 1 s
  // The low-pass keeps back the last 1 ms, so the 25th message is not full.
  assert.deepEqual(socket.audio, Array(24).fill(640));
  console.log("audio chunk tests passed");
}
process.exit(0);
