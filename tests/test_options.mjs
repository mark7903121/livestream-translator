// Runs the real extension/options.js against stubs: what happens when the
// click expires while the first language pack is still downloading (M9)?
import assert from "node:assert";
import { readFileSync } from "node:fs";
import vm from "node:vm";

const code = readFileSync(new URL("../extension/options.js", import.meta.url), "utf8");

const elements = {};
const downloaded = new Set();
const saved = {};
let clicked = false;
let failure = null;
const getElementById = (id) => (elements[id] ??= {
  addEventListener(type, fn) { this[type] = fn; },
});
vm.runInNewContext(code, {
  document: { getElementById },
  chrome: { storage: { sync: { get() {}, set: (values) => Object.assign(saved, values) } } },
  Translator: {
    availability: async ({ sourceLanguage }) =>
      (downloaded.has(sourceLanguage) ? "available" : "downloadable"),
    // Every download needs a click of its own.
    create: async ({ sourceLanguage }) => {
      if (failure) throw failure;
      if (!downloaded.has(sourceLanguage)) {
        if (!clicked) throw Object.assign(new Error("gesture"), { name: "NotAllowedError" });
        clicked = false;
        downloaded.add(sourceLanguage);
      }
      return { translate: async () => "你好" };
    },
  },
});

async function click() {
  clicked = true;
  await elements.enableTranslator.click();
  assert.equal(elements.enableTranslator.disabled, false);
  return elements.translatorStatus.textContent;
}

let text = await click();
assert.match(text, /韓文：完成/);
assert.match(text, /日文：還沒下載/);
assert.match(text, /請再按一次/);
assert.doesNotMatch(text, /全部完成/);

await click();
text = await click();
assert.equal(text.match(/：完成/g).length, 3);
assert.doesNotMatch(text, /請再按一次/);
assert.match(text, /全部完成/);

// Any other problem is shown as it is: clicking again would not help.
failure = new Error("disk full");
text = await click();
assert.match(text, /失敗（Error: disk full）/);
assert.doesNotMatch(text, /請再按一次/);
console.log("language pack tests passed");

elements.speakerMarks.value = "color";
elements.speakerMarks.change();
assert.equal(saved.speakerMarks, "color");
console.log("speaker option tests passed");
