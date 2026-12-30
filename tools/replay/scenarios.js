// The only list of replay scenarios, for replay.html and tests/test_replay.mjs.
// All sentences are made up. Steps run in order on a fake clock:
//   wait(ms) | a message of the backend | expect(note, what has to be on screen)
//   | sabotage(note, layout checks that have to notice it) | audit(note, { lost })
// `expect` compares only what it names, see LABELS and LAYOUT_LABELS in runner.js.
// Expected values are written by hand. Colors, 0.82 and the times to the
// millisecond are what content.js does today: they notice a change, but do not
// prove that these are the best values.
(() => {
  const A = "#8fd3ff", B = "#ffd166", C = "#ffb3c7";

  const wait = (ms) => ({ wait: ms });
  const source = (seq, original) =>
    ({ send: { seq, translated: "", original, partial: false, sourceOnly: true } });
  const draft = (seq, translated) => ({ send: { seq, translated, partial: true } });
  const final = (seq, translated, speaker, original) =>
    ({ send: { seq, translated, original, speaker, partial: false } });
  const corrected = (seq, translated, speaker, original) =>
    ({ send: { seq, translated, original, speaker, partial: false, corrected: true } });
  const status = (text, extra) => ({ status: { text, ...extra } });
  const expect = (note, values) => ({ expect: values, note });
  const sabotage = (note, layout) => ({ sabotage: layout, note });
  const audit = (note, values) => ({ audit: values, note });

  const LONG_A = "前一位講的這句話也故意寫得非常長，移上去之後只能佔一行。".repeat(4);
  const LONG_B = "這句話故意寫得很長，用來確認字幕會換行。".repeat(5);
  const LONG_KO = "이 문장은 자막이 한 줄로 잘리는지 확인하려고 일부러 길게 썼어요. ".repeat(4).trim();

  // One word of 160 letters: there is no place to break it.
  const URL_ZH = `活動網址是 https://example.com/live?id=${"a1B2c3D4".repeat(20)} 記得看`;
  const URL_KO = `링크는 https://example.com/live?id=${"a1B2c3D4".repeat(20)}`;
  const ALL_LAYOUT = ["inViewport", "rowsInsideBox", "noOverlap", "zhWraps", "zhNotCut",
    "aboveOneLine", "aboveEllipsis", "sourceOneLine"];

  // One minute of several people talking at once. The first column is when each
  // sentence ends, taken from the times (not the text) of a real live video,
  // 14:33 to 15:33. Speakers and delays are made up. 7 and 8 are merged.
  const DENSE = [ // [ms, speaker, ms until its translation, ms until its source]
    [0, "A", 600], [2525, "B", 500], [4925, "B", 500], [6325, "C", 600], [9125, "A", 600],
    [10820, "C", 600], [12785, "D", null], [13685, "D", 700],
    [14970, "C", 600, 1000], // its source comes after its translation
    [17265, "C", 600], [19780, "E", 600], [23485, "A", 600],
    [25365, "B", 2200], // so late that 14 is there already
    [26280, "A", 600], [28895, "A", 600], [29970, "C", 600], [32685, "+", 600],
    [34325, "D", 600], [38010, "D", 600], [41515, "B", 600], [45285, "?", 600],
    [48050, "E", 600],
    [49650, "E", 1500], [50705, "A", 845], [51380, "B", 570], // piled up: 25 pushes out 24
    [52865, "C", 600], [55955, "C", 600],
  ];
  const denseText = (seq) => (seq === 8 ? "第 7 句和第 8 句，合在一起翻"
    : `第 ${seq} 句，搶話用的占位字幕${seq % 4 ? "" : "，這句比較長，看看來不來得及讀完"}`);
  function denseSteps(checks) {
    const events = DENSE.flatMap(([end, speaker, delay, sourceDelay = 0], i) => {
      const seq = i + 1, original = `자리 표시용 ${seq}번 문장`;
      const message = corrected(seq, denseText(seq), speaker, original);
      if (seq === 8) message.send.covers = 7;
      const translation = delay === null ? [] : [[end + delay, message]];
      return [[end + sourceDelay, source(seq, original)], ...translation];
    });
    const steps = [];
    let now = 0;
    // Stable: a check comes after the messages of the same moment.
    for (const [at, step] of [...events, ...checks].sort((a, b) => a[0] - b[0])) {
      if (at > now) steps.push(wait(at - now));
      now = at;
      steps.push(step);
    }
    return steps;
  }

  // A, B, B, with each way of marking the speaker.
  const marks = (speakerMarks, title, seen) => ({
    id: `marks-${speakerMarks}`,
    title,
    settings: { speakerMarks },
    steps: [
      corrected(1, "甲一", "A"), wait(1000),
      corrected(2, "乙一", "B"), wait(1000),
      corrected(3, "乙二", "B"),
      expect("A→B→B 的第三句", seen),
    ],
  });

  globalThis.WLTScenarios = [
    {
      id: "single-order",
      title: "單人順序：原文先出，譯文依序取代",
      steps: [
        source(1, "첫 번째"),
        expect("第一句只有原文", { zh: "", gray: "첫 번째", visible: true }),
        wait(800),
        corrected(1, "第一句", undefined, "첫 번째"),
        expect("譯文到了", { zh: "第一句", gray: "", orig: "첫 번째", color: "", above: [] }),
        wait(1500),
        source(2, "두 번째"),
        expect("下一句原文不影響目前譯文", { zh: "第一句", gray: "두 번째", orig: "" }),
        wait(1000),
        corrected(2, "第二句", undefined, "두 번째"),
        expect("第二句", { zh: "第二句", gray: "", orig: "두 번째", above: [] }),
        wait(2000),
        corrected(3, "第三句"),
        expect("第三句", { zh: "第三句", above: [], reports: [] }),
      ],
    },
    {
      id: "same-speaker",
      title: "A→A：同一人連續說話不重複前綴",
      steps: [
        corrected(1, "甲一", "A"),
        expect("第一次出現要標", { zh: "A：甲一", color: A }),
        wait(1000),
        corrected(2, "甲二", "A"),
        expect("接著說不再標，舊句也不上移", { zh: "甲二", color: A, above: [] }),
        wait(3000),
        corrected(3, "甲三", "A"),
        expect("停久一點也一樣", { zh: "甲三", color: A, above: [] }),
      ],
    },
    {
      id: "change-speaker",
      title: "A→B：換人加前綴、換顏色",
      steps: [
        corrected(1, "甲一", "A"), wait(3000),
        corrected(2, "乙一", "B"),
        expect("換成 B，隔了 3 秒所以舊句不留", { zh: "B：乙一", color: B, above: [] }),
        wait(3000),
        corrected(3, "甲二", "A"),
        expect("換回 A", { zh: "A：甲二", color: A, above: [] }),
      ],
    },
    {
      id: "abb-prefix",
      title: "A→B→B：A 的舊句還在時，第二句 B 也要前綴",
      steps: [
        corrected(1, "甲一", "A"), wait(1000),
        corrected(2, "乙一", "B"),
        expect("B 插話，A 上移", { zh: "B：乙一", above: ["A：甲一"], aboveColors: [A] }),
        wait(1000),
        corrected(3, "乙二", "B"),
        expect("A 還在上面，B 補前綴", { zh: "B：乙二", color: B, above: ["A：甲一"] }),
        wait(2000),
        expect("A 消失後，畫面上的前綴不跳掉", { zh: "B：乙二", above: [] }),
        corrected(4, "乙三", "B"),
        expect("上面沒人了，不再補前綴", { zh: "乙三", color: B, above: [] }),
      ],
    },
    {
      id: "cut-in",
      title: "搶話插隊：舊句上移，最多留兩句",
      steps: [
        corrected(1, "甲一", "A"), wait(1000),
        corrected(2, "乙一", "B"), wait(1000),
        corrected(3, "丙一", "C"),
        expect("三人搶話，舊的在上", {
          zh: "C：丙一", color: C, above: ["A：甲一", "B：乙一"], aboveColors: [A, B],
          layout: ["inViewport", "rowsInsideBox", "noOverlap", "aboveOneLine"],
        }),
        wait(1000),
        corrected(4, "甲二", "A"),
        expect("第四句進來，最舊的先走", {
          zh: "A：甲二", above: ["B：乙一", "C：丙一"], aboveColors: [B, C], reports: [],
        }),
      ],
    },
    {
      id: "cut-in-low-window",
      title: "搶話插隊：視窗很矮時舊句只留一句",
      viewport: { width: 1280, height: 400 },
      steps: [
        corrected(1, "甲一", "A"), wait(1000),
        corrected(2, "乙一", "B"), wait(1000),
        corrected(3, "丙一", "C"),
        expect("只留最近的一句", { zh: "C：丙一", above: ["B：乙一"] }),
      ],
    },
    {
      id: "cut-in-fast",
      title: "搶話太快：前一句至少停留 0.9 秒",
      steps: [
        corrected(1, "甲一", "A"), wait(300),
        corrected(2, "乙一", "B"),
        expect("B 先排隊", { zh: "A：甲一", above: [] }),
        wait(599),
        expect("0.899 秒還是 A", { zh: "A：甲一", above: [] }),
        wait(1),
        expect("0.9 秒換 B，A 上移", { zh: "B：乙一", above: ["A：甲一"], reports: [] }),
      ],
    },
    {
      id: "late-correction",
      title: "修正晚到：保留前綴，也不蓋掉新句",
      steps: [
        final(1, "甲一", "A"), wait(1000),
        final(2, "乙一", "B"), wait(1000),
        final(3, "乙二", "B"),
        expect("定稿有前綴", { zh: "B：乙二", above: ["A：甲一"] }),
        wait(2500),
        corrected(3, "乙二修正", "B"),
        expect("A 已消失，修正仍保留前綴", { zh: "B：乙二修正", color: B, above: [] }),
        corrected(2, "乙一修正", "B"),
        wait(2000),
        expect("更舊的修正不蓋新句，並列入計數",
          { zh: "B：乙二修正", reports: ["ui_late_corrected"] }),
      ],
    },
    {
      id: "draft-to-final",
      title: "草稿被定稿覆蓋",
      steps: [
        draft(1, "草稿"),
        expect("草稿較淡、沒有前綴", { zh: "草稿", opacity: "0.82", color: "" }),
        wait(200),
        final(1, "定稿", "A"),
        expect("定稿立刻取代", { zh: "A：定稿", opacity: "1", color: A, above: [] }),
        wait(100),
        draft(1, "遲到的草稿"),
        wait(2000),
        expect("遲到的草稿無效", { zh: "A：定稿", opacity: "1", reports: [] }),
      ],
    },
    {
      id: "old-draft",
      title: "舊草稿、舊原文不蓋新句",
      steps: [
        corrected(1, "第一句"), wait(1000),
        corrected(2, "第二句"), wait(100),
        draft(1, "舊草稿"),
        source(1, "늦은 원문"),
        source(2, "늦은 원문"),
        expect("馬上看", { zh: "第二句", gray: "" }),
        wait(2000),
        expect("也沒有排隊等著出現", { zh: "第二句", gray: "", reports: ["ui_late_draft"] }),
      ],
    },
    {
      id: "many",
      title: "多人同時說話：［多人］，舊句不上移",
      steps: [
        corrected(1, "甲一", "A"), wait(1000),
        corrected(2, "大家一起喊", "+"),
        expect("多人不上色", { zh: "［多人］大家一起喊", color: "", above: [] }),
        wait(1000),
        corrected(3, "又一起笑", "+"),
        expect("連續多人每句都標", { zh: "［多人］又一起笑", above: [] }),
        wait(1000),
        corrected(4, "乙一", "B"),
        expect("回到一個人", { zh: "B：乙一", color: B, above: [] }),
        wait(1000),
        corrected(5, "不知道是誰", "?"),
        expect("分不出是誰", { zh: "？：不知道是誰", color: "", above: [] }),
      ],
    },
    {
      id: "reset",
      title: "重置與停止：畫面、排隊、前綴全部清空",
      steps: [
        corrected(1, "甲一", "A"), wait(1000),
        corrected(2, "乙一", "B"), wait(100),
        corrected(3, "排隊中", "C"),
        source(4, "네 번째"),
        expect("重置前三種內容都有", { zh: "B：乙一", above: ["A：甲一"], gray: "네 번째" }),
        status("重新開始", { reset: true }),
        expect("立刻清空", { visible: false, zh: "", above: [], gray: "", toast: "重新開始" }),
        wait(3000),
        expect("排隊的那句沒有冒出來", { visible: false, zh: "", above: [] }),
        corrected(1, "新的第一句", "B"),
        expect("句號從 1 重來，前綴重算", { zh: "B：新的第一句", above: [], reports: [] }),
        wait(1000),
        expect("提示 4 秒後消失", { zh: "B：新的第一句", toast: "" }),
        status("已停止", { hide: true }),
        expect("停止也清空", { visible: false, zh: "", toast: "已停止" }),
        wait(4000),
        expect("沒有殘留", { visible: false, toast: "", timers: 0 }),
      ],
    },
    {
      id: "fade",
      title: "淡出時序：舊句 2.5 秒、譯文 12 秒、原文 8 秒，無殘留",
      steps: [
        corrected(1, "甲一", "A"), wait(1000),
        corrected(2, "乙一", "B"), wait(2499),
        expect("上移後 2.499 秒還沒淡出", { above: ["A：甲一"], aboveOpacity: ["1"] }),
        wait(1),
        expect("2.5 秒開始淡出", { above: ["A：甲一"], aboveOpacity: ["0"] }),
        wait(299),
        expect("淡出中，版面還沒收", { above: ["A：甲一"], aboveOpacity: ["0"] }),
        wait(1),
        expect("2.8 秒收掉", { above: [], zh: "B：乙一" }),
        wait(9199),
        expect("譯文 11.999 秒還在", { zh: "B：乙一", visible: true }),
        wait(1),
        expect("12 秒全部收掉", { visible: false, zh: "", above: [], timers: 0 }),
        source(3, "세 번째"), wait(7999),
        expect("只有原文，7.999 秒還在", { gray: "세 번째", visible: true }),
        wait(1),
        expect("8 秒收掉", { visible: false, gray: "", timers: 0 }),
      ],
    },
    {
      id: "long-text",
      title: "長文本：譯文換行，舊句與原文各一行，不溢出",
      steps: [
        corrected(1, LONG_A, "A"), wait(1000),
        corrected(2, LONG_B, "B", LONG_KO),
        expect("兩句都很長", {
          zh: `B：${LONG_B}`, above: [`A：${LONG_A}`], orig: LONG_KO,
          layout: ["inViewport", "rowsInsideBox", "noOverlap", "zhWraps", "zhNotCut",
            "aboveOneLine", "aboveEllipsis", "sourceOneLine"],
        }),
        wait(500),
        source(3, LONG_KO),
        expect("換成下一句的灰色原文", {
          gray: LONG_KO, layout: ["inViewport", "rowsInsideBox", "noOverlap", "sourceOneLine"],
        }),
      ],
    },
    {
      id: "long-url",
      title: "長網址：沒有空格也要斷行，不超出底色",
      steps: [
        corrected(1, LONG_A, "A"), wait(1000),
        corrected(2, URL_ZH, "B", LONG_KO),
        expect("譯文裡有長網址", {
          zh: `B：${URL_ZH}`, above: [`A：${LONG_A}`], orig: LONG_KO, layout: ALL_LAYOUT,
        }),
        sabotage("反證：版面檢查真的抓得到錯", ALL_LAYOUT),
        expect("弄壞後有復原", { zh: `B：${URL_ZH}`, layout: ALL_LAYOUT }),
        wait(1000),
        corrected(3, "接著說", "C"),
        source(4, URL_KO),
        expect("網址上移後只佔一行，原文裡的網址也是", {
          zh: "C：接著說", above: [`A：${LONG_A}`, `B：${URL_ZH}`], gray: URL_KO,
          layout: ["inViewport", "rowsInsideBox", "noOverlap", "aboveOneLine",
            "aboveEllipsis", "sourceOneLine"],
        }),
      ],
    },
    // The guards against silence, music and made-up URLs are in the backend, which
    // does not run here: tests/test_accurate.py and tests/test_backend.py test
    // them. These four replay what is left for the browser after them.
    {
      id: "silence",
      title: "靜音：沒有語音就沒有字幕，空白訊息也不出現",
      steps: [
        wait(30000),
        expect("30 秒靜音，後端什麼都沒送", { visible: false, zh: "", gray: "", timers: 0 }),
        corrected(1, "第一句"), wait(1000),
        // The backend sends no empty text. If it ever does, nothing happens.
        corrected(2, ""),
        source(2, ""),
        expect("空白訊息不蓋掉目前字幕", { zh: "第一句", gray: "", above: [], reports: [] }),
        wait(11000),
        expect("第一句到期後沒有留下空框", { visible: false, zh: "", gray: "", timers: 0 }),
        wait(20000),
        corrected(3, "第三句"),
        expect("說話後恢復；第 2 句沒有字，但有編號，所以列入計數",
          { zh: "第三句", above: [], reports: ["ui_never_shown"] }),
      ],
    },
    {
      id: "music",
      title: "背景音樂：只聽到音符或標點，也沒有灰色原文，畫面保持空白",
      steps: [
        corrected(1, "唱歌前的最後一句"), wait(11999),
        expect("音樂開始，舊字幕照常留到 12 秒", { zh: "唱歌前的最後一句", visible: true }),
        wait(1),
        expect("舊字幕準時收掉", { visible: false, zh: "", gray: "", timers: 0 }),
        // 2 and 3 were "♪♪" and "..." for both recognizers: no message for
        // them. When SenseVoice does hear words, see gray-no-words.
        wait(18000),
        expect("音樂持續，畫面還是空的", { visible: false, zh: "", gray: "", reports: [] }),
        corrected(4, "唱完之後的第一句"),
        expect("唱完恢復，沒出現的兩句都列入計數", {
          zh: "唱完之後的第一句", above: [], reports: ["ui_never_shown", "ui_never_shown"],
        }),
      ],
    },
    {
      // SenseVoice sends its gray source without asking Whisper, which then
      // hears no words (suspect_lost): no second message takes it away.
      id: "gray-no-words",
      title: "有灰色原文，但 Whisper 沒聽出字：灰字最多留 8 秒",
      steps: [
        corrected(1, "唱歌前的最後一句"), wait(1000),
        source(2, "라라라 노래 가사"),
        expect("灰字出現，目前譯文不動",
          { zh: "唱歌前的最後一句", gray: "라라라 노래 가사", visible: true }),
        wait(7999),
        expect("7.999 秒還在", { zh: "唱歌前的最後一句", gray: "라라라 노래 가사" }),
        wait(1),
        expect("8 秒灰字收掉，譯文還沒到期",
          { zh: "唱歌前的最後一句", gray: "", visible: true }),
        wait(3000),
        expect("譯文也到期，沒有留下空框", { visible: false, zh: "", gray: "", timers: 0 }),
        source(3, "랄랄라 두 번째 가사"), wait(2000),
        expect("又一句歌詞，畫面上只有灰字",
          { zh: "", gray: "랄랄라 두 번째 가사", visible: true, reports: [] }),
        corrected(4, "唱完之後的第一句"),
        expect("下一句到了，舊灰字馬上讓位；只有灰字的兩句都列入計數", {
          zh: "唱完之後的第一句", gray: "", above: [],
          reports: ["ui_never_shown", "ui_never_shown"],
        }),
      ],
    },
    {
      // Not how it should be, but how it is: the backend counts such a text as
      // whisper_url and shows it all the same. content.js cannot tell it from
      // a real URL (see long-url). Change this once the backend holds it back:
      // test_made_up_url_is_counted_and_still_sent in tests/test_backend.py
      // fails then.
      id: "url-hallucination",
      title: "現況（守衛只計數、不擋）：編造的網址仍會顯示，但不影響下一句",
      steps: [
        corrected(1, "前一句"), wait(1000),
        source(2, "www.example.com"),
        expect("灰色原文也沒有網址守衛", { zh: "前一句", gray: "www.example.com" }),
        wait(600),
        // An untranslated URL is an echo, so it arrives marked as source text.
        corrected(2, "［原文］www.example.com"),
        expect("網址當成一般字幕顯示", { zh: "［原文］www.example.com", gray: "", reports: [] }),
        wait(1000),
        corrected(3, "下一句"),
        expect("下一句照常取代", { zh: "下一句", gray: "", above: [], reports: [] }),
        wait(12000),
        expect("沒有殘留", { visible: false, zh: "", gray: "", timers: 0 }),
      ],
    },
    {
      id: "dense",
      title: "60 秒密集搶話：27 句、五個人，全程稽核",
      steps: denseSteps([
        [5425, expect("A→B→B：A 還在上面，B 再標一次",
          { zh: `B：${denseText(3)}`, above: [`A：${denseText(1)}`] })],
        [14385, expect("第 7、8 句合併，不算漏句",
          { zh: `D：${denseText(8)}`, above: [], reports: [] })],
        [15970, expect("第 9 句的原文晚到，不再顯示", { zh: `C：${denseText(9)}`, gray: "" })],
        [17865, expect("D→C→C：D 還在上面，C 再標一次",
          { zh: `C：${denseText(10)}`, above: [`D：${denseText(8)}`] })],
        [26880, expect("第 14 句先到；A 接著 A，不標",
          { zh: denseText(14), above: [], reports: ["ui_never_shown"] })],
        [27565, expect("第 13 句太晚到，不倒退",
          { zh: denseText(14), reports: ["ui_never_shown", "ui_late_corrected"] })],
        [52049, expect("第 25 句在排隊，第 23 句還沒滿 0.9 秒",
          { zh: denseText(23), above: [] })],
        [52050, expect("第 24 句被擠掉，有列入計數", {
          zh: `B：${denseText(25)}`, above: [`E：${denseText(23)}`],
          reports: ["ui_never_shown", "ui_late_corrected", "ui_throttle_corrected",
            "ui_never_shown"],
        })],
        [53465, expect("三個人疊在一起", {
          zh: `C：${denseText(26)}`, above: [`E：${denseText(23)}`, `B：${denseText(25)}`],
          layout: ["inViewport", "rowsInsideBox", "noOverlap", "aboveOneLine"],
        })],
        [60000, expect("最後一句，C 接著 C，不標", { zh: denseText(27), above: [], gray: "" })],
        [60000, audit("整段 60 秒的每一次畫面變化", { lost: [13, 24] })],
        [68555, expect("說完 12 秒後收乾淨", { visible: false, timers: 0 })],
      ]),
    },
    marks("prefix", "標示設定：只有字母",
      { zh: "B：乙二", color: "", above: ["A：甲一"], aboveColors: [""] }),
    marks("color", "標示設定：只有顏色",
      { zh: "乙二", color: B, above: ["甲一"], aboveColors: [A] }),
    marks("off", "標示設定：不標示",
      { zh: "乙二", color: "", above: [] }),
  ];
})();
