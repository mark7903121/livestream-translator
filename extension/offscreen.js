// Offscreen document: owns the tab-audio stream, streams 16 kHz PCM to the
// local backend over WebSocket, translates transcripts with Chrome's
// built-in Translator API, and forwards subtitles to the background worker.
import { PRE_REPLACE, POST_REPLACE, applyReplacements, isEcho, resolveLang } from "./glossary.js";

const BACKEND_URL = "ws://127.0.0.1:8765";
const TARGET_RATE = 16000;
const SEND_SAMPLES = 640; // 40 ms, two frames of the backend's VAD

let stream = null;
let audioCtx = null;
let socket = null;
let capturing = false;
let downsampleState = null;
let sendBuffer = [];
const translators = new Map();
let translatorWarned = false;

function toBackground(message) {
  chrome.runtime.sendMessage({ target: "background", ...message }).catch(() => {});
}

function status(text, error = false) {
  toBackground({ type: "status", text, error });
}

// Tell the backend why something was not shown, so its window has the
// whole picture. Reason codes only, no subtitle text.
function reportDrop(reason) {
  if (socket && socket.readyState === WebSocket.OPEN) {
    socket.send(JSON.stringify({ type: "drop", reason }));
  }
}

// --- audio ---------------------------------------------------------------

// Windowed-sinc low-pass, passing everything up to about 6.5 kHz. Without
// it, sound above 8 kHz (cymbals, hiss) folds back into the speech range.
const LOWPASS_HZ = 7200;
const LOWPASS_REACH = 16; // output samples to each side; delays by 1 ms
const PHASES = 256; // positions between two input samples (44.1 kHz)

function lowpassKernel(state, frac) {
  const phase = Math.round(frac * PHASES);
  if (!state.kernels[phase]) {
    const { half, inputRate } = state;
    const kernel = new Float32Array(2 * half + 2);
    let sum = 0;
    for (let i = 0; i < kernel.length; i++) {
      const t = i - half - phase / PHASES;
      const x = (2 * Math.PI * LOWPASS_HZ * t) / inputRate;
      const sinc = x === 0 ? 1 : Math.sin(x) / x;
      kernel[i] = sinc * (0.5 + 0.5 * Math.cos((Math.PI * t) / (half + 1)));
      sum += kernel[i];
    }
    state.kernels[phase] = kernel.map((k) => k / sum);
  }
  return state.kernels[phase];
}

export function downsampleToInt16(input, inputRate) {
  // Stateful: chunks can have any size.
  if (!downsampleState || downsampleState.inputRate !== inputRate) {
    const half = Math.ceil((LOWPASS_REACH * inputRate) / TARGET_RATE);
    downsampleState = {
      inputRate, half, pos: half, tail: new Float32Array(half), kernels: [],
    };
  }
  const state = downsampleState;
  const { half } = state;
  const buffer = new Float32Array(state.tail.length + input.length);
  buffer.set(state.tail);
  buffer.set(input, state.tail.length);
  const out = [];
  let idx = Math.floor(state.pos);
  while (idx + half + 1 < buffer.length) {
    const kernel = lowpassKernel(state, state.pos - idx);
    let sample = 0;
    for (let i = 0; i < kernel.length; i++) sample += kernel[i] * buffer[idx - half + i];
    out.push(Math.max(-32768, Math.min(32767, Math.round(sample * 32767))));
    state.pos += inputRate / TARGET_RATE;
    idx = Math.floor(state.pos);
  }
  state.tail = buffer.slice(idx - half);
  state.pos -= idx - half;
  return Int16Array.from(out);
}

function onPcmChunk(floatChunk) {
  if (!capturing || !socket || socket.readyState !== WebSocket.OPEN) return;
  const int16 = downsampleToInt16(floatChunk, audioCtx.sampleRate);
  for (const s of int16) sendBuffer.push(s);
  while (sendBuffer.length >= SEND_SAMPLES) {
    const chunk = Int16Array.from(sendBuffer.splice(0, SEND_SAMPLES));
    socket.send(chunk.buffer);
  }
}

// --- translation ---------------------------------------------------------

const translatorRetryAt = new Map();
const translatorPending = new Map();
const TRANSLATE_TIMEOUT_MS = 3000;

async function getTranslator(lang) {
  if (translators.has(lang)) return translators.get(lang);
  // Failed creations are retried at most every 30 s, so enabling the
  // language packs in the options page takes effect without a restart.
  if (Date.now() < (translatorRetryAt.get(lang) || 0)) return null;
  let translator = null;
  let reason = "Translator API 不存在（Chrome 版本太舊）";
  try {
    if (typeof Translator !== "undefined") {
      const availability = await Translator.availability({
        sourceLanguage: lang,
        targetLanguage: "zh-Hant",
      });
      reason = `availability=${availability}`;
      if (availability !== "unavailable") {
        // Note: when availability is "downloadable", Chrome requires a
        // user gesture to start the download, which this offscreen
        // document does not have. The options page button handles that.
        translator = await Translator.create({
          sourceLanguage: lang,
          targetLanguage: "zh-Hant",
        });
      }
    }
  } catch (err) {
    reason = `${err?.name || "Error"}: ${err?.message || err}`;
    console.error("Translator.create failed", err);
  }
  if (translator) {
    translators.set(lang, translator);
  } else {
    translatorRetryAt.set(lang, Date.now() + 30000);
    if (!translatorWarned) {
      translatorWarned = true;
      status(
        `翻譯尚未啟用（${lang}→繁中 ${reason}）。請右鍵點擴充功能圖示→選項，按「啟用翻譯並下載語言包」。`,
        true
      );
    }
  }
  return translator;
}

async function chromeTranslate(lang, text) {
  // One creation at a time: it can take long, and sentences keep coming.
  if (!translatorPending.has(lang)) {
    translatorPending.set(
      lang, getTranslator(lang).finally(() => translatorPending.delete(lang)));
  }
  const translator = await translatorPending.get(lang);
  if (!translator) {
    reportDrop("ui_chrome_unavailable");
    return "";
  }
  try {
    const prepared = applyReplacements(text, PRE_REPLACE);
    const translated = applyReplacements(await translator.translate(prepared), POST_REPLACE);
    if (!isEcho(lang, text, translated)) return translated;
    reportDrop("ui_chrome_echo");
  } catch (err) {
    console.error("translate failed", err);
    reportDrop("ui_chrome_error");
  }
  return "";
}

// "" when there is no usable translation. Never waits longer than
// TRANSLATE_TIMEOUT_MS: a hanging Translator used to block every draft.
async function translate(lang, text) {
  if (lang === "zh" || lang === "yue") return text;
  if (/^[ㅋㅎ\s!.~]+$/.test(text)) return "哈哈哈";
  let timer;
  const timeout = new Promise((resolve) => {
    timer = setTimeout(() => {
      reportDrop("ui_chrome_timeout");
      resolve("");
    }, TRANSLATE_TIMEOUT_MS);
  });
  const result = await Promise.race([chromeTranslate(lang, text), timeout]);
  clearTimeout(timer);
  return result;
}

// Without a translation the source is shown, marked as such. There is
// always something to show: a sentence never disappears here.
function sendSubtitle(msg, lang, translated, extra) {
  toBackground({
    type: "subtitle",
    payload: {
      translated: translated || (msg.text ? `［原文］${msg.text}` : "［聽不清］"),
      original: translated ? msg.text : "",
      lang,
      seq: msg.seq,
      covers: msg.covers, // the sentence before it, when that is part of it
      speaker: msg.speaker, // only with speaker labels on, never for drafts
      ...extra,
    },
  });
}

// A draft the backend does not want translated: the correction follows and
// brings the translation. Until then only the source is shown, in gray.
function sendSource(msg, extra) {
  toBackground({
    type: "subtitle",
    payload: { translated: "", original: msg.text, seq: msg.seq, sourceOnly: true, ...extra },
  });
}

// --- lifecycle -----------------------------------------------------------

async function start(streamId) {
  if (capturing) await stop(false);
  capturing = true;
  translatorWarned = false;
  sendBuffer = [];
  downsampleState = null;

  socket = new WebSocket(BACKEND_URL);
  socket.binaryType = "arraybuffer";
  const socketReady = new Promise((resolve, reject) => {
    socket.onopen = () => { socket.send(JSON.stringify({ type: "ping" })); resolve(); };
    socket.onerror = () => reject(new Error("連不上本機後端"));
  });
  let partialBusy = false;
  let pendingPartial = null;
  let translatedSeq = 0; // newest sentence whose draft has a translation
  const handlePartial = async (msg) => {
    if (msg.translate === false) { sendSource(msg, { partial: true }); return; }
    if (partialBusy) { pendingPartial = msg; return; }
    partialBusy = true;
    try {
      const lang = resolveLang(msg.lang, msg.text);
      sendSubtitle(msg, lang, await translate(lang, msg.text), { partial: true });
    } finally {
      partialBusy = false;
      if (pendingPartial) {
        const next = pendingPartial;
        pendingPartial = null;
        handlePartial(next);
      }
    }
  };

  socket.onmessage = async (event) => {
    let msg;
    try { msg = JSON.parse(event.data); } catch { return; }
    if (msg.type === "pong") {
      status("即時翻譯進行中（本機辨識）");
    } else if (msg.type === "partial") {
      handlePartial(msg);
    } else if (msg.type === "transcript") {
      pendingPartial = null;
      if (msg.translate === false) { sendSource(msg, { partial: false }); return; }
      const lang = resolveLang(msg.lang, msg.text);
      const translated = await translate(lang, msg.text);
      if (translated) translatedSeq = Math.max(translatedSeq, msg.seq);
      sendSubtitle(msg, lang, translated, { partial: false, asrMs: msg.asr_ms });
    } else if (msg.type === "corrected") {
      // Corrected transcript; HY-MT translation included unless the local
      // translator is off or failed, then Chrome translates it.
      const lang = resolveLang(msg.lang, msg.text);
      const translated = (!msg.translation_failed && msg.translated)
        || await translate(lang, msg.text);
      if (!translated && translatedSeq === msg.seq) {
        // The translated draft on screen beats untranslated source.
        reportDrop("ui_correction_untranslated");
        return;
      }
      sendSubtitle(msg, lang, translated, {
        partial: false, corrected: true, asrMs: msg.asr_ms,
      });
    }
  };
  socket.onclose = () => {
    if (capturing) {
      // The reason is what stays on screen, so it says what to do.
      const reason = "本機後端已斷線，請確認 start-backend.bat 還開著，再點圖示重新開始。";
      status(reason, true);
      stop(false);
      toBackground({ type: "stopped", reason });
    }
  };

  try {
    await socketReady;
  } catch {
    capturing = false;
    const reason = "連不上本機後端。請先雙擊 start-backend.bat，等它顯示 Ready 再點圖示。";
    status(reason, true);
    toBackground({ type: "stopped", reason });
    return;
  }

  stream = await navigator.mediaDevices.getUserMedia({
    audio: { mandatory: { chromeMediaSource: "tab", chromeMediaSourceId: streamId } },
    video: false,
  });
  audioCtx = new AudioContext();
  await audioCtx.audioWorklet.addModule(chrome.runtime.getURL("pcm-worklet.js"));
  const source = audioCtx.createMediaStreamSource(stream);
  source.connect(audioCtx.destination); // so the user still hears the tab
  const worklet = new AudioWorkletNode(audioCtx, "pcm-processor");
  worklet.port.onmessage = (event) => onPcmChunk(event.data);
  source.connect(worklet);
}

async function stop(notify = true) {
  capturing = false;
  try {
    if (socket && socket.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({ type: "flush" }));
    }
  } catch {}
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  if (audioCtx) await audioCtx.close().catch(() => {});
  audioCtx = null;
  if (socket) {
    socket.onclose = null;
    socket.close();
    socket = null;
  }
  if (notify) toBackground({ type: "stopped" });
}

chrome.runtime.onMessage.addListener((message) => {
  if (!message || message.target !== "offscreen") return;
  if (message.type === "start") {
    start(message.streamId).catch((err) => {
      console.error("start failed", err);
      const reason = "擷取聲音失敗：" + (err?.message || err);
      status(reason, true);
      toBackground({ type: "stopped", reason });
    });
  } else if (message.type === "stop") {
    stop(false);
  } else if (message.type === "drop") {
    reportDrop(message.reason); // from content.js
  }
});
