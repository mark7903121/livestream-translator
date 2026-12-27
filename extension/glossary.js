// LE SSERAFIM glossary. Before translation, known names are replaced with
// a canonical romanization the translator preserves; after translation the
// canonical form is replaced with the Traditional Chinese name.
//
// The data below is generated from backend/glossary.json (the single
// source). Edit that file first, then mirror the change here;
// tests/test_glossary.mjs and tests/test_glossary.py fail on any difference.
export const KO_SUFFIX = "은|는|이|가|을|를|의|와|과|랑|도|야|아|씨|님|만|들|요|네|로|으로|에|에서|에게|한테|께|께서|부터|까지|처럼|보다|하고|언니|누나|오빠|짱|쨩|상|에요|예요|인데|입니다|라고|라는|라서|밖에|마다|만큼|이고|이지|이죠|이니까|이거든|이구나|분들|분|다|이나|뿐|[였었][가-힣]{0,3}|[하해했할한합][가-힣]{0,4}";

// Followed by this, the term is an everyday word and not a name: eating
// 쌈무 or spaghetti, cherries, cherry blossoms, アニマルセラピー, 피어나다 (to
// bloom), 色彩源自, 感恩采源.
export const NOT_BEFORE = {
  "쌈무": "[은는이을를도만랑가로에]{0,2}\\s*(?:먹|맛|싸[서먹]|드[세실시])",
  "스파게티": "[은는이을를도만랑가로에]{0,2}\\s*(?:먹|맛|드[세실시])",
  "さくら": "んぼ|餅|色(?!々)|並木|前線|吹雪|の花(?!束)|の木|[がも]?(?:咲[いくけ]|散っ|散る|満開)",
  "サクラ": "ンボ|メント|エビ|レビュー|餅|色(?!々)|並木|前線|吹雪|の花(?!束)|の木|[がも]?(?:咲[いくけ]|散っ|散る|満開)",
  "ルセラ": "[ァ-ヺー]",
  "피어나": "다",
  "彩源": "自(?!己)|於",
  "恩彩": "[虹蛋色券]",
  "恩采": "源",
};

export const PRE_REPLACE = [
  ["김채원", "Chaewon"],
  ["채원", "Chaewon"],
  ["사쿠라", "Sakura"],
  ["미야와키 사쿠라", "Sakura"],
  ["허윤진", "Yunjin"],
  ["윤진", "Yunjin"],
  ["카즈하", "Kazuha"],
  ["나카무라 카즈하", "Kazuha"],
  ["홍은채", "Eunchae"],
  ["은채", "Eunchae"],
  ["르세라핌", "LE SSERAFIM"],
  ["피어나", "FEARNOT"],
  ["퍼젝켓", "毛毛外套"],
  ["퍼 자켓", "毛毛外套"],
  ["퍼자켓", "毛毛外套"],
  ["손민수 하요", "bought the same item"],
  ["손민수 해요", "bought the same item"],
  ["손민수 했어요", "bought the same item"],
  ["손민수", "buying the same item"],
  ["스포일러", "spoiler"],
  ["스포", "spoiler"],
  ["춘식이", "春植"],
  ["キム・チェウォン", "Chaewon"],
  ["チェウォン", "Chaewon"],
  ["宮脇咲良", "Sakura"],
  ["咲良", "Sakura"],
  ["さくら", "Sakura"],
  ["ホ・ユンジン", "Yunjin"],
  ["ユンジン", "Yunjin"],
  ["中村一葉", "Kazuha"],
  ["一葉", "Kazuha"],
  ["カズハ", "Kazuha"],
  ["ホン・ウンチェ", "Eunchae"],
  ["ウンチェ", "Eunchae"],
  ["ルセラフィム", "LE SSERAFIM"],
  ["ピオナ", "FEARNOT"],
  ["쌈무", "Chaewon"],
  ["쌈아치", "Chaewon"],
  ["채채", "Chaewon"],
  ["꾸라", "Sakura"],
  ["제니퍼", "Yunjin"],
  ["즈하", "Kazuha"],
  ["주하", "Kazuha"],
  ["쭈하", "Kazuha"],
  ["즈하야", "Kazuha"],
  ["카즈하짱", "Kazuha"],
  ["만채", "Eunchae"],
  ["핌둥이들", "LE SSERAFIM members"],
  ["핌봉", "FIMBONG light stick"],
  ["붐팔라", "BOOMPALA"],
  ["뿜팔라", "BOOMPALA"],
  ["붐파라", "BOOMPALA"],
  ["붐팔러", "BOOMPALA"],
  ["boom pala", "BOOMPALA"],
  ["Boompala", "BOOMPALA"],
  ["셀레브레이션", "CELEBRATION"],
  ["안티프래자일", "ANTIFRAGILE"],
  ["안티 프래자일", "ANTIFRAGILE"],
  ["언포기븐", "UNFORGIVEN"],
  ["피어리스", "FEARLESS"],
  ["퍼펙트 나잇", "Perfect Night"],
  ["퍼펙트나잇", "Perfect Night"],
  ["스파게티", "SPAGHETTI"],
  ["퓨어플로우", "PUREFLOW"],
  ["임퓨리티스", "Impurities"],
  ["블루 플레임", "Blue Flame"],
  ["이브 프시케", "Eve Psyche"],
  ["푸른 수염의 아내", "Bluebeard's wife"],
  ["소스뮤직", "Source Music"],
  ["하이브", "HYBE"],
  ["위버스", "livestream platform"],
  ["응원봉", "light stick"],
  ["포토카드", "photo card"],
  ["포카", "photo card"],
  ["팬사인회", "fan sign event"],
  ["컴백", "comeback"],
  ["타이틀곡", "title track"],
  ["수록곡", "B-side track"],
  ["안무가 선생님", "choreographer"],
  ["안무가님", "choreographer"],
  ["안무", "choreography"],
  ["브이로그", "vlog"],
  ["미야와키사쿠라", "Sakura"],
  ["나카무라카즈하", "Kazuha"],
  ["나카무라 가즈하", "Kazuha"],
  ["가즈하", "Kazuha"],
  ["카주하", "Kazuha"],
  ["르 세라핌", "LE SSERAFIM"],
  ["르쎄라핌", "LE SSERAFIM"],
  ["宮脇さくら", "Sakura"],
  ["宮脇サクラ", "Sakura"],
  ["サクラ", "Sakura"],
  ["中村カズハ", "Kazuha"],
  ["キムチェウォン", "Chaewon"],
  ["キム チェウォン", "Chaewon"],
  ["チェウオン", "Chaewon"],
  ["ル・セラフィム", "LE SSERAFIM"],
  ["ルセラ", "LE SSERAFIM"],
  ["ウィバース", "livestream platform"],
  ["Kim Chaewon", "Chaewon"],
  ["Kim Chae-won", "Chaewon"],
  ["Chae-won", "Chaewon"],
  ["Miyawaki Sakura", "Sakura"],
  ["Huh Yunjin", "Yunjin"],
  ["Huh Yun-jin", "Yunjin"],
  ["Yun-jin", "Yunjin"],
  ["Nakamura Kazuha", "Kazuha"],
  ["Hong Eunchae", "Eunchae"],
  ["Hong Eun-chae", "Eunchae"],
  ["Eun-chae", "Eunchae"],
  ["Le Sserafim", "LE SSERAFIM"],
  ["Le Serafim", "LE SSERAFIM"],
  ["Le Seraphim", "LE SSERAFIM"],
  ["Fearnots", "FEARNOT"],
  ["Fearnot", "FEARNOT"],
  ["Boom Pala", "BOOMPALA"],
  ["Boom pala", "BOOMPALA"],
  ["boompala", "BOOMPALA"],
  ["셀러브레이션", "CELEBRATION"],
  ["안티프레자일", "ANTIFRAGILE"],
  ["안티 프레자일", "ANTIFRAGILE"],
  ["퍼펙트 나이트", "Perfect Night"],
  ["퍼펙트나이트", "Perfect Night"],
  ["퓨어 플로우", "PUREFLOW"],
  ["블루플레임", "Blue Flame"],
  ["이브, 프시케", "Eve Psyche"],
  ["더 그레이트 머메이드", "The Great Mermaid"],
  ["그레이트 머메이드", "The Great Mermaid"],
  ["사워 그레이프스", "Sour Grapes"],
  ["노 셀레스티얼", "No Celestial"],
  ["굿 파츠", "Good Parts"],
  ["플래시 포워드", "Flash Forward"],
  ["굿 본즈", "Good Bones"],
  ["스완송", "Swan Song"],
  ["스완 송", "Swan Song"],
  ["체이싱 라이트닝", "Chasing Lightning"],
  ["소 시니컬", "So Cynical"],
  ["アンチフラジャイル", "ANTIFRAGILE"],
  ["アンフォーギヴン", "UNFORGIVEN"],
  ["アンフォーギブン", "UNFORGIVEN"],
  ["フィアレス", "FEARLESS"],
  ["パーフェクトナイト", "Perfect Night"],
  ["パーフェクト・ナイト", "Perfect Night"],
  ["포토 카드", "photo card"],
  ["팬 사인회", "fan sign event"],
  ["팬싸인회", "fan sign event"],
  ["팬싸", "fan sign event"],
  ["타이틀 곡", "title track"],
  ["what you're getting yourself into", "what awaits you"],
  ["what you are getting yourself into", "what awaits you"],
  // "pre_extension_only": words only Chrome Translator mangles.
  ["피어니", "FEARNOT"],
  ["주접", "彩虹屁"],
  ["최애", "本命"],
  ["입덕", "入坑"],
  ["탈덕", "退坑"],
  ["라방", "直播"],
  ["댓글", "留言"],
  ["소통", "互動"],
  ["본방사수", "死守本放"],
  ["음방", "音樂節目"],
  ["오랜만에", "after a long time"],
];

export const POST_REPLACE = [
  ["Chaewon", "采源"],
  ["彩琉", "采源"],
  ["彩源", "采源"],
  ["蔡源", "采源"],
  ["Yunjin", "允真"],
  ["雲珍", "允真"],
  ["允珍", "允真"],
  ["Kazuha", "一葉"],
  ["Eunchae", "恩採"],
  ["恩彩", "恩採"],
  ["恩采", "恩採"],
  ["宮脇咲良", "Sakura"],
  ["咲良", "Sakura"],
  ["perkket", "毛毛外套"],
  ["兒子敏秀", "跟著買同款"],
  // Sakura / FEARNOT / LE SSERAFIM stay as-is.
];

// Whole-word pattern for a Korean term. Particles and endings may follow;
// any other Hangul means the term is just part of a longer word (연주하는,
// 스포츠). Null for terms in other scripts without a NOT_BEFORE rule. Same
// as backend/glossary.py.
const termPatterns = new Map();
function termPattern(from) {
  if (!termPatterns.has(from)) {
    let pattern = from.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    if (NOT_BEFORE[from]) pattern += `(?!${NOT_BEFORE[from]})`;
    const korean = /[가-힣]/.test(from);
    if (korean) pattern = `(?<![가-힣])${pattern}(?=(?:${KO_SUFFIX}){0,3}(?![가-힣]))`;
    termPatterns.set(from, korean || NOT_BEFORE[from] ? new RegExp(pattern, "g") : null);
  }
  return termPatterns.get(from);
}

export function applyReplacements(text, pairs) {
  let out = text;
  // Longest first so full names win over short forms.
  for (const [from, to] of [...pairs].sort((a, b) => b[0].length - a[0].length)) {
    const pattern = termPattern(from);
    out = pattern ? out.replace(pattern, () => to) : out.split(from).join(to);
  }
  return out;
}

// Fallback language detection from the transcript's script, used when the
// recognizer reports an unknown or clearly wrong language (a cause of
// sentences showing without translation).
export function detectLangByScript(text) {
  if (/[\uac00-\ud7a3]/.test(text)) return "ko";
  if (/[\u3040-\u30ff]/.test(text)) return "ja";
  if (/[a-zA-Z]/.test(text)) return "en";
  return "zh";
}

// True when a "translation" is still (nearly all) source language. Same
// rule as is_echo() in backend/accurate.py. Names may stay untranslated.
const NAMES = [...new Set(PRE_REPLACE.map(([, to]) => to))]
  .filter((to) => to.split(" ").every((word) => /^[A-Z]/.test(word)))
  .sort((a, b) => b.length - a.length);
const NATIVE = { // ㅋㅋ and ㅠㅠ may stay, so no single jamo
  ko: [/[가-힣\u3041-\u3096\u30a1-\u30fa\u30fc]/g, 0.3],
  ja: [/[가-힣\u3041-\u3096\u30a1-\u30fa\u30fc]/g, 0.3],
  en: [/[a-z]/gi, 0.8],
};
const lettersOf = (text) => (text.match(/\p{L}/gu) || []).join("");

export function isEcho(lang, source, translated) {
  if (!NATIVE[lang]) return false;
  const [native, share] = NATIVE[lang];
  const letters = lettersOf(NAMES.reduce((t, name) => t.split(name).join(" "), translated));
  if (!letters || /^([A-Z]+|[A-Za-z]{1,2})$/.test(letters)) return false; // OK, MBTI
  const squash = (text) => (text.toLowerCase().match(/[\p{L}\p{N}]/gu) || []).join("");
  if (squash(source) === squash(translated)) return source.match(native) !== null;
  if (!/[\u3400-\u9fff]/.test(letters)) return true;
  return (letters.match(native) || []).length >= share * letters.length;
}

export function resolveLang(reported, text) {
  const byScript = detectLangByScript(text);
  if (!reported || reported === "auto") return byScript;
  if ((reported === "zh" || reported === "yue") && byScript !== "zh") return byScript;
  return reported;
}
