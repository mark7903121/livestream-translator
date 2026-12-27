import assert from "node:assert";
import { readFileSync } from "node:fs";
import { KO_SUFFIX, NOT_BEFORE, PRE_REPLACE, POST_REPLACE, applyReplacements } from "../extension/glossary.js";

// glossary.js must carry exactly the data in backend/glossary.json.
const source = JSON.parse(
  readFileSync(new URL("../backend/glossary.json", import.meta.url), "utf8"));
assert.deepEqual(PRE_REPLACE, [...source.pre, ...source.pre_extension_only]);
assert.deepEqual(POST_REPLACE, source.post);
assert.equal(KO_SUFFIX, source.ko_suffix);
assert.deepEqual(NOT_BEFORE, source.not_before);
console.log("glossary.js matches glossary.json");

const pre = (text) => applyReplacements(text, PRE_REPLACE);

assert.equal(pre("채원이랑 은채"), "Chaewon이랑 Eunchae");
assert.equal(pre("宮脇咲良と一葉"), "SakuraとKazuha");
assert.equal(applyReplacements("Chaewon and Eunchae", POST_REPLACE), "采源 and 恩採");
assert.equal(pre("피어나"), "FEARNOT");
console.log("glossary tests passed");

import { detectLangByScript, resolveLang } from "../extension/glossary.js";
assert.equal(detectLangByScript("안녕하세요"), "ko");
assert.equal(detectLangByScript("ありがとう"), "ja");
assert.equal(detectLangByScript("hello everyone"), "en");
assert.equal(resolveLang("zh", "안녕하세요"), "ko");
assert.equal(resolveLang("auto", "ありがとう"), "ja");
assert.equal(resolveLang("ko", "안녕하세요"), "ko");
console.log("language detection tests passed");

assert.equal(pre("윤진이 퍼젝켓 보고"), "Yunjin이 毛毛外套 보고");
assert.ok(pre("따라서 손민수 해요").includes("bought the same item"));
assert.ok(pre("오랜만에 일찍").includes("after a long time"));
console.log("slang glossary tests passed");

// Terms inside longer words must be left alone.
for (const word of ["피아노 연주하는 사람", "스포츠 좋아해요", "미꾸라지", "하이브리드 자동차"]) {
  assert.equal(pre(word), word);
}
// ...while normal use, with or without particles, still works.
for (const [text, want] of [
  ["즈하야 이리 와", "Kazuha 이리 와"],
  ["스포일러 금지", "spoiler 금지"],
  ["스포하면 안 돼", "spoiler하면 안 돼"],
  ["주하는 어디", "Kazuha는 어디"],
  ["꾸라언니한테 물어봐", "Sakura언니한테 물어봐"],
  ["하이브에서", "HYBE에서"],
  ["쌈무, 제니퍼, 만채!", "Chaewon, Yunjin, Eunchae!"],
  ["붐팔라 챌린지", "BOOMPALA 챌린지"],
]) assert.equal(pre(text), want);
for (const josa of ["은", "는", "이", "가", "을", "를", "의", "와", "과", "도", "야", "씨", "님", "언니", "한테", "에게"]) {
  assert.equal(pre(`은채${josa} `), `Eunchae${josa} `);
}
// Same cases as test_everyday_words_are_not_names in test_glossary.py.
for (const text of ["쌈무 먹고 싶어", "스파게티 맛있다", "さくらんぼ食べたい", "さくらが咲いた"]) {
  assert.equal(pre(text), text);
}
for (const [text, want] of [
  ["쌈무 밥 먹었어", "Chaewon 밥 먹었어"],
  ["さくらもちゃんと来た", "Sakuraもちゃんと来た"],
  ["さくらが散歩してた", "Sakuraが散歩してた"],
  ["안무가님이 왔어요", "choreographer이 왔어요"],
  ["채원이지", "Chaewon이지"],
]) assert.equal(pre(text), want);
// Same cases as in test_glossary.py: later additions.
for (const text of ["サクランボ食べたい", "サクラが咲いた", "サクラメントに行った", "アニマルセラピー", "꽃이 피어나다", "가즈아", "팬싸움"]) {
  assert.equal(pre(text), text);
}
for (const [text, want] of [
  ["은채다!", "Eunchae다!"],
  ["사쿠라뿐이야", "Sakura뿐이야"],
  ["윤진이나 은채", "Yunjin이나 Eunchae"],
  ["피어나분들한테는", "FEARNOT분들한테는"],
  ["이브, 프시케 그리고 푸른 수염의 아내", "Eve Psyche 그리고 Bluebeard's wife"],
]) assert.equal(pre(text), want);
const post = (text) => applyReplacements(text, POST_REPLACE);
for (const [text, want] of [
  ["キムチェウォン", "采源"], ["Kim Chae-won", "采源"], ["サクラ", "Sakura"],
  ["宮脇咲良", "Sakura"], ["Huh Yunjin", "允真"], ["가즈하", "一葉"], ["恩彩", "恩採"],
  ["恩采", "恩採"], ["ルセラ", "LE SSERAFIM"], ["Fearnots", "FEARNOT"],
  ["アンチフラジャイル", "ANTIFRAGILE"], ["퍼펙트 나이트", "Perfect Night"],
]) assert.equal(post(pre(text)), want);
for (const text of ["色彩源自大自然", "感恩采源", "感恩彩虹"]) assert.equal(post(text), text);
assert.equal(post("彩源自己來了"), "采源自己來了");
console.log("korean word-boundary tests passed");

// Same cases as TestEcho in test_accurate.py: both sides must agree.
import { isEcho } from "../extension/glossary.js";
for (const [source, out, lang] of [
  ["アップでね、公開する、ケーキ", "アップでね、公開する、ケーキ", "ja"],
  ["アップでね、公開する、ケーキ", "アップでね，公開する，蛋糕", "ja"],
  ["이거 봐", "이거 봐.", "ko"],
  ["이거 봐", "Look at this", "ko"],
  ["Thank you", "Thank you!", "en"],
  ["말都 되잖아", "말都 되잖아", "ko"],
  ["스마스을 보내나요?", "스마스을 寄嗎？俺が512", "ko"],
]) assert.equal(isEcho(lang, source, out), true, out);
for (const [source, out, lang] of [
  ["アップでね、公開する、ケーキ", "用特寫，公開，蛋糕", "ja"],
  ["乾杯", "乾杯", "ja"],
  ["사쿠라!", "Sakura!", "ko"],
  ["BOOMPALA!", "BOOMPALA!", "en"],
  ["OK", "OK", "en"],
  ["엠비티아이", "MBTI", "ko"],
  ["435", "435", "ko"],
  ["오빠가 뭐예요", "「오빠」是什麼意思", "ko"],
  ["你好", "你好", "zh"],
  ["붐팔라 피어나", "BOOMPALA FEARNOT", "ko"],
  ["웃겨 ㅋㅋㅋ", "好好笑ㅋㅋㅋ", "ko"],
]) assert.equal(isEcho(lang, source, out), false, out);
console.log("echo detection tests passed");
