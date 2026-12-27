// Service worker: click the toolbar icon to start/stop capture on the
// current livestream platform tab. tabCapture stream ids must be obtained inside the
// action-click gesture, so there is deliberately no popup.
const OFFSCREEN_URL = "offscreen.html";

async function getState() {
  const { capturingTabId } = await chrome.storage.session.get("capturingTabId");
  return capturingTabId ?? null;
}

async function setBadge(text, color = "#0a7d42") {
  await chrome.action.setBadgeText({ text });
  if (text) await chrome.action.setBadgeBackgroundColor({ color });
}

async function ensureOffscreen() {
  const contexts = await chrome.runtime.getContexts({
    contextTypes: ["OFFSCREEN_DOCUMENT"],
    documentUrls: [chrome.runtime.getURL(OFFSCREEN_URL)],
  });
  if (contexts.length === 0) {
    await chrome.offscreen.createDocument({
      url: OFFSCREEN_URL,
      reasons: ["USER_MEDIA"],
      justification: "Capture the livestream platform tab audio the user asked to translate and play it back.",
    });
  }
}

async function ensureContentScript(tabId) {
  try {
    await chrome.tabs.sendMessage(tabId, { type: "wlt-ping" });
  } catch {
    await chrome.scripting.executeScript({
      target: { tabId },
      files: ["content.js"],
    });
  }
}

async function sendToTab(tabId, message) {
  try {
    await chrome.tabs.sendMessage(tabId, message);
  } catch {
    // Tab may have navigated away; nothing to show subtitles on.
  }
}

async function stopCapture(tabId, reason) {
  await chrome.storage.session.remove("capturingTabId");
  await setBadge("");
  try {
    await chrome.runtime.sendMessage({ target: "offscreen", type: "stop" });
  } catch {}
  try {
    await chrome.offscreen.closeDocument();
  } catch {}
  if (tabId != null) {
    await sendToTab(tabId, { type: "wlt-status", text: reason || "即時翻譯已停止", hide: true });
  }
}

const SUPPORTED = /^https:\/\/([^/]+\.)?(weverse\.io|youtube\.com|bilibili\.com)\//;

async function startCapture(tab) {
  if (!tab.url || !SUPPORTED.test(tab.url)) {
    await setBadge("!", "#c0392b");
    setTimeout(() => setBadge(""), 3000);
    return;
  }
  await ensureContentScript(tab.id);
  await ensureOffscreen();
  // Obtain the stream id last: it is single-use and expires quickly.
  const streamId = await chrome.tabCapture.getMediaStreamId({ targetTabId: tab.id });
  await chrome.storage.session.set({ capturingTabId: tab.id });
  await setBadge("ON");
  await sendToTab(tab.id, { type: "wlt-status", text: "即時翻譯啟動中…", reset: true });
  await chrome.runtime.sendMessage({
    target: "offscreen",
    type: "start",
    streamId,
    tabId: tab.id,
  });
}

chrome.action.onClicked.addListener(async (tab) => {
  const capturingTabId = await getState();
  if (capturingTabId != null) {
    await stopCapture(capturingTabId);
    if (capturingTabId === tab.id) return;
  }
  try {
    await startCapture(tab);
  } catch (err) {
    console.error("startCapture failed", err);
    await chrome.storage.session.remove("capturingTabId");
    await setBadge("!", "#c0392b");
    await sendToTab(tab.id, {
      type: "wlt-status",
      text: "啟動失敗：" + (err?.message || err),
    });
  }
});

chrome.runtime.onMessage.addListener((message) => {
  if (!message || message.target !== "background") return;
  (async () => {
    const tabId = await getState();
    if (message.type === "subtitle" && tabId != null) {
      await sendToTab(tabId, { type: "wlt-subtitle", ...message.payload });
    } else if (message.type === "status") {
      if (tabId != null) {
        await sendToTab(tabId, { type: "wlt-status", text: message.text });
      }
      if (message.error) await setBadge("!", "#c0392b");
    } else if (message.type === "stopped") {
      await stopCapture(tabId, message.reason);
    }
  })();
});

chrome.tabs.onRemoved.addListener(async (tabId) => {
  if ((await getState()) === tabId) await stopCapture(null);
});

// Chrome only tells us the address of pages we have permission for. After
// moving to any other site there is no url at all, which must stop the
// capture too: that site's sound is none of our business.
chrome.tabs.onUpdated.addListener(async (tabId, changeInfo, tab) => {
  if (!changeInfo.url && !changeInfo.status) return; // title, muted, ...
  if (tab?.url && SUPPORTED.test(tab.url)) return;
  if ((await getState()) === tabId) await stopCapture(tabId, "已離開支援網站，即時翻譯停止");
});
