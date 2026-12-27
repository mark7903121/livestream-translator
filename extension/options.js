const defaults = { showOriginal: true, fontSize: 26, speakerMarks: "both" };
const speakerMarks = document.getElementById("speakerMarks");
const showOriginal = document.getElementById("showOriginal");
const fontSize = document.getElementById("fontSize");
const fontSizeValue = document.getElementById("fontSizeValue");

chrome.storage.sync.get(defaults, (saved) => {
  showOriginal.checked = saved.showOriginal;
  fontSize.value = saved.fontSize;
  fontSizeValue.textContent = saved.fontSize;
  speakerMarks.value = saved.speakerMarks;
});

speakerMarks.addEventListener("change", () => {
  chrome.storage.sync.set({ speakerMarks: speakerMarks.value });
});

showOriginal.addEventListener("change", () => {
  chrome.storage.sync.set({ showOriginal: showOriginal.checked });
});
fontSize.addEventListener("input", () => {
  fontSizeValue.textContent = fontSize.value;
  chrome.storage.sync.set({ fontSize: Number(fontSize.value) });
});

// Chrome requires a user gesture to download Translator language packs,
// so this runs from the button click on this options page. Once the packs
// are downloaded, the offscreen document can create translators freely.
const enableBtn = document.getElementById("enableTranslator");
const translatorStatus = document.getElementById("translatorStatus");
const LANGS = [
  ["ko", "韓文", "안녕하세요 피어나 여러분"],
  ["ja", "日文", "こんにちは、ありがとうございます"],
  ["en", "英文", "Hello FEARNOT, thank you so much"],
];

enableBtn.addEventListener("click", async () => {
  enableBtn.disabled = true;
  const lines = [];
  let clickAgain = false;
  const render = () => { translatorStatus.textContent = lines.join("\n"); };
  if (typeof Translator === "undefined") {
    translatorStatus.textContent =
      "這個 Chrome 沒有 Translator API。請更新 Chrome 到 138 以上（chrome://settings/help）。";
    enableBtn.disabled = false;
    return;
  }
  for (const [code, label, sample] of LANGS) {
    const i = lines.push(`${label}：檢查中…`) - 1;
    render();
    try {
      const availability = await Translator.availability({
        sourceLanguage: code,
        targetLanguage: "zh-Hant",
      });
      lines[i] = `${label}：${availability}，建立翻譯器中…`;
      render();
      const translator = await Translator.create({
        sourceLanguage: code,
        targetLanguage: "zh-Hant",
        monitor(m) {
          m.addEventListener("downloadprogress", (e) => {
            lines[i] = `${label}：下載語言包 ${Math.round(e.loaded * 100)}%`;
            render();
          });
        },
      });
      const out = await translator.translate(sample);
      lines[i] = `${label}：完成，測試「${sample}」→「${out}」`;
    } catch (err) {
      if (err?.name === "NotAllowedError") {
        // The click expired while an earlier pack was downloading.
        clickAgain = true;
        lines[i] = `${label}：還沒下載，Chrome 要求再按一次按鈕`;
      } else {
        lines[i] = `${label}：失敗（${err?.name || "Error"}: ${err?.message || err}）`;
      }
    }
    render();
  }
  lines.push(clickAgain
    ? "請再按一次上面的按鈕，繼續下載剩下的語言包。已完成的不會重新下載。"
    : "全部完成的話，回 livestream platform 頁面重新點圖示開始即可。");
  render();
  enableBtn.disabled = false;
});
