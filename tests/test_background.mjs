// Runs the real extension/background.js against stubs: when does leaving a
// page stop the capture (M7)?
import assert from "node:assert";
import { readFileSync } from "node:fs";
import vm from "node:vm";

const read = (name) => readFileSync(new URL(`../extension/${name}`, import.meta.url), "utf8");
const TAB = 7;

async function load() {
  const session = { capturingTabId: TAB };
  let onUpdated;
  const nothing = async () => {};
  const listener = { addListener() {} };
  vm.runInNewContext(read("background.js"), {
    console,
    setTimeout,
    chrome: {
      storage: {
        session: {
          get: async () => ({ ...session }),
          set: async (values) => { Object.assign(session, values); },
          remove: async (key) => { delete session[key]; },
        },
      },
      action: { setBadgeText: nothing, setBadgeBackgroundColor: nothing, onClicked: listener },
      runtime: { sendMessage: nothing, onMessage: listener },
      offscreen: { closeDocument: nothing },
      tabs: {
        sendMessage: nothing,
        onRemoved: listener,
        onUpdated: { addListener: (fn) => { onUpdated = fn; } },
      },
    },
  });
  return {
    // Chrome leaves url out of both objects when we may not know it.
    updated: (changeInfo, url, tabId = TAB) =>
      onUpdated(tabId, changeInfo, url ? { id: tabId, url } : { id: tabId }),
    capturing: () => "capturingTabId" in session,
  };
}

// Staying on a supported site, by reload or by link.
for (const url of ["https://weverse.io/lesserafim/live/1", "https://music.youtube.com/watch?v=1"]) {
  const { updated, capturing } = await load();
  await updated({ status: "loading" }, url);
  await updated({ status: "loading", url }, url);
  await updated({ status: "complete" }, url);
  assert.ok(capturing(), url);
}
// Another site: its address is hidden from the extension.
for (const status of ["loading", "complete"]) {
  const { updated, capturing } = await load();
  await updated({ status }, undefined);
  assert.ok(!capturing(), status);
}
// ...or visible, if the user allowed it.
{
  const { updated, capturing } = await load();
  await updated({ url: "https://example.com/" }, "https://example.com/");
  assert.ok(!capturing());
}
// Other tabs, and changes that are no navigation.
{
  const { updated, capturing } = await load();
  await updated({ status: "loading" }, undefined, TAB + 1);
  await updated({ title: "x" }, undefined);
  await updated({ audible: false }, undefined);
  assert.ok(capturing());
}
// A page that gets subtitles must also be one whose address is visible,
// or reloading it would stop the capture.
{
  const manifest = JSON.parse(read("manifest.json"));
  for (const match of manifest.content_scripts[0].matches) {
    assert.ok(manifest.host_permissions.includes(match), match);
  }
}
console.log("leaving the site tests passed");
