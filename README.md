# Livestream Translator — 影片/直播即時翻譯

![Release](https://img.shields.io/github/v/release/mark7903121/livestream-translator) ![License](https://img.shields.io/badge/license-MIT-green) ![Local-first](https://img.shields.io/badge/local--first-no%20cloud-blue) ![GPU](https://img.shields.io/badge/GPU-CUDA%20%2B%20Vulkan-orange)

**Korean / Japanese / English livestream speech → Traditional Chinese subtitles, in real time, fully on your own GPU. No cloud, no upload, no subscription.**

![Demo: real livestream subtitles translated locally](demo.png)

## Why

| | Cloud caption services | This project |
|---|---|---|
| Cost | subscription / per-minute | free, local models |
| Privacy | audio uploaded | audio never leaves your PC |
| Latency | network round-trip | speculative recognition starts at 320 ms pause |
| Language lock | auto-detect flips on short lines | ko > ja > en locking, no flip-flopping |
| Fan terms | generic MT | curated glossary (names, slang, song titles) |

## Architecture

```mermaid
flowchart LR
  A[Browser tab audio] --> B[VAD segmentation]
  B --> C[Whisper large-v3-turbo<br/>whisper.cpp CUDA]
  C --> D[HY-MT 7B<br/>llama.cpp Vulkan]
  D --> E[Subtitle overlay]
  B -. 320ms speculative .-> C
```

## Roadmap

- [x] Language locking (ko > ja > en)
- [x] Speculative recognition + retry
- [x] Speaker labels (optional)
- [ ] Offline replay subtitling
- [ ] Synthetic overlap fine-tuning

---
## 安裝（Windows，第一次下載約 3.4 GB）

1. 安裝 Python 3.11 以上：https://www.python.org/downloads/
   安裝時勾選 **Add python.exe to PATH**。（已裝可跳過）
2. 解壓縮這個 zip 到你想放的位置（例如 `F:\livestream-translator`）。
   注意：辨識模型（約 240 MB）、Python 環境與套件快取都放在這個資料夾裡，含準確版模型合計約 4.5 GB，
   所以想省 C 槽空間的話，這個資料夾也要放在 F 槽，光把 Python 裝在 F 槽不夠。
3. 雙擊 **`start-backend.bat`**。
   第一次會自動建立環境、安裝套件、下載辨識模型（約 240 MB）與準確版模型（Whisper turbo 約 874 MB＋CUDA 執行檔約 736 MB、HY-MT 1.8B 約 1.5 GB、llama.cpp 約 39 MB）。HY-MT 只核對下載長度，其他檔案都驗證 SHA-256。下載中斷沒關係，不完整的檔案會自動刪除，重跑會跳過已完成的檔案。準確版下載失敗時會先以快速版啟動，不會卡住。
   看到 `Ready. Listening on ws://127.0.0.1:8765` 就是成功。**這個視窗看影片時要保持開啟。**
4. Chrome 網址列輸入 `chrome://extensions/`，右上角開啟「開發者模式」，
   點「載入未封裝項目」，選擇解壓縮後的 **`extension`** 資料夾。
5. 把擴充功能釘選到工具列（拼圖圖示 → 釘選）。

## 使用

1. 先確認後端視窗還開著、顯示 Ready。
2. 開 Livestream 影片頁並播放。
3. 點工具列的擴充功能圖示開始（圖示出現 ON，頁面上方跳出「即時翻譯進行中」）。
4. 再點一次圖示停止。字幕大小、是否顯示原文：右鍵圖示 → 選項。

第一次使用前，先右鍵點擴充功能圖示 → 選項，按「啟用翻譯並下載語言包」，等韓／日／英三行都顯示完成（出現「請再按一次」就再按，最多三次）。Chrome 規定語言包下載必須由點擊觸發，沒做這步只會顯示原文。

### 翻譯模型選擇

用哪個檔案啟動，就用哪個翻譯模型，每次開都一樣，不用再打 `set`：

| 啟動檔 | 翻譯模型 | Whisper 修正模型 |
| --- | --- | --- |
| `start-backend.bat`（預設） | HY-MT 1.8B：快、省顯存 | 原版 |
| `start-backend-fim.bat` | HY-MT 1.8B | 你微調過的 `-fim` 版（要先跑完微調） |
| `start-backend-7b.bat` | HY-MT 7B：第一次多下載約 4.6 GB、較慢、顯存吃緊 | 有 `-fim` 版就用它，沒有就用原版 |

實際載入的模型看視窗的 `HY-MT model: ...` 那行。選定的模型載入失敗時，會自動改用另一個已下載的模型。

**7B 太慢會自動換成 1.8B**：連續 3 句翻譯超過 1.5 秒或低於每秒 15 個 token，就換成已下載的 1.8B，直到下次重開後端。只換一次，視窗會印出原因；換的那幾秒由 Chrome 翻譯。1.8B 換不成就重新載入 7B。
想強制留在 7B：在資料夾開「命令提示字元」，先執行 `set WLT_HY_MODEL=7b-force`，再執行 `start-backend-7b.bat`。

舊版下載過 7B、但不打算再用的話，可以自行刪除 `backend\models\hy-mt\HY-MT1.5-7B-Q4_K_M.gguf`，省下約 4.6 GB；程式不會自動刪。

### 分辨是誰在說話（選用，預設關閉）

雙擊一次 **`setup-speakers.bat`**（下載約 28 MB 的聲紋模型，只用 CPU、不佔顯存），再重開後端。看到 `Speaker labels on` 就是開好了。

- 兩人以上說話時，字幕會用不同顏色，並在換人時加上「A：」「B：」；同一人連續說話不重複標。只有一個人說話時不會標。
- 「？：」是分不出來是誰，`［多人］` 是好幾個人同時說話。字母只代表同一個聲音，不是成員名字，每次重新開始會重排。
- 每個人要說過兩句（其中一句滿 1.5 秒）才會有字母。說話途中的草稿不標，定稿才標。
- 兩人搶話時會盡量切成兩句分開翻譯；翻譯時也只參考同一人前面說的話。
- 標示方式：右鍵圖示 → 選項，可選顏色＋字母、只有字母、只有顏色、不標示。
- 整個停用：啟動前執行 `set WLT_SPEAKERS=off`；移除：刪掉 `backend\models\speaker`。
- 判斷門檻還沒用真實直播調過，可能標錯人。聲紋只留在記憶體，停止翻譯就消失。

### Whisper 搶跑（預設開啟）

一句話要停頓約 0.66 秒才算講完。搶跑是停頓約 0.32 秒、顯卡又有空時，就先把這句送給 Whisper；之後真的講完了，直接用這份結果，這句字幕最多快約 0.34 秒。

- 停頓後又開口（很小聲也算）、和前一句合併、或一段裡換人說話：搶跑結果作廢，整句照原本的方式重聽，不會漏句或亂序。
- 前面還有句子在修正或翻譯時不搶跑；停頓還沒結束、顯卡就空出來的話，會立刻補跑（v0.5.27），省下的時間比 0.34 秒少。會和前一句合併的句子不補跑。搶跑出錯、超過 1.5 秒或沒聽出字，也照原本的方式重聽；連續失敗 2 次就停用，重新開始翻譯才恢復。
- 切句時機、語言判斷、翻譯都不變。`WLT_LANG=auto` 時要先等草稿決定語言，所以不搶跑。
- 代價是顯卡會多跑一些作廢的辨識。想關閉：在資料夾開「命令提示字元」，先執行 `set WLT_SPECULATIVE=off`，再執行平常用的啟動檔。
- 效果看 `[summary]` 的 `speculative adopted 8/10 (80%)`：10 次搶跑用上 8 次。用上的那句，`[corrected ...]` 行尾會有 `(speculative)`，`asr` 接近 0 是正常的，等搶跑的時間算在 `queue` 裡。

## 自動學習（v0.5.20）

不用上傳任何檔案，全部只存在你電腦的 `backend\learning.jsonl`（只存文字、不存音訊，上限 5 MB 自動輪替）：

- **重複句快取**：同一句原文出現至少兩次、且兩次譯文一致，之後再出現就直接用快取譯文，不跑翻譯模型，又快又一致；若同一句曾翻出不同譯文（代表看上下文），永遠不快取。草稿和修正聽到的內容差很多時，原文本身可能聽錯，那次只算半次。換翻譯模型、改詞庫或改翻譯提示後，舊快取自動失效、重新累積（升級到 v0.5.22 會重新累積一次）。
- **學詞進辨識提示（預設暫停）**：後端會統計修正字幕裡反覆出現的詞，但預設不放進 Whisper 辨識提示。原因是學到的多半是兩個辨識器本來就聽得懂的詞，真正聽錯的歌名反而學不到。想試用：啟動前執行 `set WLT_LEARN_TERMS=on`。
- 後端啟動時會印一行 `[learning] ... past sentences, ... cached phrases, ... learned ASR terms`，快取命中印 `[learning] phrase cache hit`。
- 想重置：刪掉 `backend\learning.jsonl`（和 `.jsonl.1`）即可。想完全停用：啟動前設環境變數 `WLT_LEARNING=off`。

### 離線報告（選用）

只讀本機檔案，不連網、不用模型，也**不會改詞庫**。在資料夾開「命令提示字元」執行，報告存到 `backend\logs\`（內含說過的話，請當成私人檔案）：

- **詞庫候選清單**：`.venv\Scripts\python.exe tools\learning_report.py mine`
  列出疑似誤聽的寫法、詞庫沒有的常見詞、同一句的不同譯文。看過之後，要加的再手動加。
- **和官方字幕比對**：`.venv\Scripts\python.exe tools\learning_report.py eval --subs 字幕檔.vtt`
  先用正常速度看過那支回放，再給它電腦裡已有的**韓文** `.vtt` 或 `.srt`（日文加 `--lang ja`、英文加 `--lang en`）。會列出修正有沒有比草稿準、哪些詞庫詞沒聽到。對不上時會說明原因，不產生報告。

### 翻譯品質評估（選用）

同樣只讀本機檔案、不連網，報告存到 `backend\logs\quality-日期.md`。

- **雙擊 `evaluate.bat`**：檢查 `backend\learning.jsonl` 的譯文，列出數字保留率、專名命中率，以及重複、提示詞洩漏、簡體殘留、沒翻、過長的句子；依模型與詞庫版本分欄，方便比較。
- **把檔案拖到 `evaluate.bat` 上**，會多出對應的部分（可以一次選好幾個一起拖）：

| 檔案 | 多出什麼 |
| --- | --- |
| `.vtt` 或 `.srt`：那支影片的**韓文**官方字幕 | 覆蓋率、漏句率、可能漏掉的句子和時間 |
| `.txt`：從後端視窗複製、貼到記事本存檔的文字 | 修正延遲的中位數、p95、最慢，以及後端自己統計的漏句上限 |
| `.jsonl`：另一份學習紀錄 | 改用這份，不用 `backend\learning.jsonl` |

- 比對字幕前，要先開著翻譯、用正常速度看過那支回放。日文或英文字幕改用指令：`.venv\Scripts\python.exe tools\quality_report.py 字幕檔.vtt --lang ja`（英文用 `en`）。
- 漏句率是**估計值**：學習紀錄不含快取命中、只有草稿的句子，所以多半偏高。語意翻錯查不出來，要自己看。
- 想先看報告長什麼樣子：把 `examples\eval` 裡的三個檔案一起拖上去（內容是編造的，故意放了幾種錯誤）。
- 有逐句時間的輸出檔時，可以用 `tools\compare_subtitles.py` 同時比對原文和繁中字幕。格式與指令見 `docs\research-notes.md` 的「實測片段」。字幕若是機器產生的，分數不等於正確率。

## 聽錯語言時怎麼處理

只支援韓、日、英三種語言。短句和感嘆詞常被草稿辨識器誤判成中文、粵語或其他語言，處理方式如下：

1. **語言看文字，不看辨識器的標籤**：韓文字→韓文；假名→日文；拉丁字母為主→英文；漢字為主且沒有韓文字和假名→可疑。
2. **可疑的草稿先不顯示**，交給 Whisper 重聽：第一次自動判斷語言、不帶提示詞；結果還是可疑，就用上一句的語言（沒有上一句就用韓文）再聽一次。這種句子會比平常的草稿晚約 1 秒以上出現。
3. **重聽後仍是亂碼就顯示 `［聽不清］`**，不翻譯。有開「顯示原文」時，下方小字會附上聽到的內容；編出來的中文或粵語連小字也不顯示。

- **成員真的講中文**：草稿和 Whisper 都聽到差不多的中文，才以繁體原樣顯示，不翻譯。兩邊不一致就當成聽錯。Whisper 停用或出錯時無法確認，會直接顯示草稿的中文。
- **粵語**不支援：出現「咩、嚟、啲、唔、嘅」這類字一律當亂碼。
- 「啊」「嗯」「네」「はい」「ok」等感嘆詞和短句不受影響，照常立刻顯示。

## 已知限制

- 亂碼只能靠文字特徵判斷，聽錯但看起來像正常句子的韓文抓不到；零碎韓文（例如「자료 아려 야 맞아」）只認得很窄的一種型態。
- 中文夾小寫英文且中間沒空格（例如「想喝coffee」）會被當成亂碼；英文字首大寫或前後有空格則不會。
- 停頓約 0.66 秒算一句講完，才會出字幕；一直講不停時最長約 11 秒切一句。講話途中的草稿預設關閉，啟動前執行 `set WLT_PARTIAL=on` 才有：講滿約 0.6 秒開始出現，之後約每秒更新。
- 不到 0.3 秒的短回應（「네」「응」）要等 Whisper 確認才顯示，會比一般草稿晚；Whisper 沒聽出內容就當成雜音，不顯示。Whisper 停用時無法確認，會直接顯示，雜音也可能跟著出現。
- 小聲說話要比背景明顯大聲才抓得到。背景音樂突然響起時，前幾秒可能被當成說話一次。
- 團體搶話、笑聲、背景音樂大時辨識會變差；人名已用詞庫固定（采源、Sakura、允真、一葉、恩採、FEARNOT）。
- 草稿翻譯需要 Chrome 138 以上並先在選項頁啟用語言包；修正字幕的翻譯由本機 HY-MT 完成，不依賴 Chrome。
- HY-MT 翻譯可用 NVIDIA／AMD 顯卡（llama.cpp Vulkan 版）；Whisper 修正需要 NVIDIA 顯卡（CUDA 版）。準確版約需 4 GB 記憶體；顯卡不可用時自動退回快速版。
- Whisper 啟動時會先測速，太慢（多半是退回 CPU）就自動停用；播放中連續 3 句修正超過 2.5 秒也會停用。停用後草稿和翻譯照常，視窗會印出原因。
- 後端視窗會印 `[corrected ko] asr ... ms, hy-mt ... ms, queue ... ms`，那是修正階段的耗時，正常現象。
- 字幕前面有 `［原文］` 代表這句沒有可用的譯文（本機翻譯與 Chrome 翻譯都失敗，或語言包沒裝），顯示的是原文。
- 沒講完的短句（例如停在「-니까」「けど」）會先單獨翻一次，再和下一句合在一起重翻，所以下一句字幕可能包含前半句。
- 韓文句裡單獨的 1–2 個漢字或假名會被當成聽錯而移除，所以真的只夾一個很短的日文詞（例如「はい」）時也會不見；3 個字以上和英文專名不動。
- 原文數字沒寫單位時，譯文自己加的「元」一律拿掉，句尾的「個」等量詞也會拿掉；原文有寫就保留。
- 簡轉繁只轉有把握的字；「面／麵」「天后」這類兩可的字會保留原樣。
- 支援 weverse.io、YouTube、Bilibili；全螢幕播放字幕也會顯示。同一分頁換到其他網站會自動停止翻譯。

## 疑難排解

- **點圖示跳「連不上本機後端」**：後端視窗沒開或還沒 Ready。先雙擊 `start-backend.bat`。
- **後端視窗顯示 Python not found**：重裝 Python 並勾選 Add to PATH，或確認 `py` 指令可用。
- **沒有字幕但後端有印 `[ko] audio ... asr ...`**：辨識正常，問題在翻譯或字幕顯示；確認 Chrome 版本 138+，並重新整理 Livestream 頁面再點圖示。
- **後端完全沒印東西**：確認影片有聲音、不是靜音分頁；停掉再重新點圖示開始。
- **防火牆跳出詢問**：後端只綁本機 127.0.0.1，不需要對外開放，選「取消／封鎖」也不影響本機連線（若連不上再允許私人網路）。
- **視窗印出 `Whisper correction disabled`**：看同一行的原因，細節在 `backend\logs\whisper.log`（每次啟動覆寫）。關掉其他吃顯卡的程式再重開後端會重新測速。
- **7B 很慢（`[slow]`，`predicted_per_second` 只有個位數）**：多半是顯卡記憶體滿了，Windows 把一部分搬到慢很多的共用記憶體。
  1. 開工作管理員 → 效能 → GPU，看「專用 GPU 記憶體」是否接近 8 GB、「共用 GPU 記憶體」是否變大。視窗的 `HY-MT load: ...` 那行也會印專用記憶體用量。`offloaded` 層數全滿**不代表**沒有溢出，要看記憶體。
  2. 關掉遊戲、剪輯軟體等吃顯卡的程式，再重開後端。後端關閉後，工作管理員裡若還有 `llama-server.exe` 或 `whisper-server.exe`，也要結束掉。
  3. 還是慢就改用 `start-backend-fim.bat`（1.8B）。
- **視窗印出 `port 8765 is already in use`**：後端已經在另一個視窗開著，用那個就好；找不到視窗就到工作管理員結束 `python.exe` 再重開。
- **視窗印出 `Port 8766 is busy`（或 8767）**：會自動換一個埠繼續，不影響使用。但多半是上次沒關乾淨的 `llama-server.exe`／`whisper-server.exe` 還佔著顯示記憶體，到工作管理員結束它們再重開後端。
- **視窗印出 `stopped by itself`**：翻譯或修正程式當掉了，會在背景自動重啟一次；期間由 Chrome 翻譯、或只顯示草稿。常常出現的話，多半是顯示記憶體不夠。
- **套件壞掉想重裝**：刪掉 `.venv` 資料夾再執行 `start-backend.bat`。平常啟動會跳過安裝，不需要網路。
- **視窗印出 `without protection from web pages`**：字幕照常，但這版 `whisper-server` 擋不住其他網頁對它送請求，請回報這行。
- **視窗印出 `Rejected connection`**：有擴充功能以外的網頁或工具想連後端，已被擋下，不用處理。
- **想看辨識原文除錯**：關掉後端，在資料夾開終端機執行 `.venv\Scripts\python.exe backend\server.py --debug-text`。

### 有說話但沒翻譯：看 `[drop]` 和 `[summary]`

後端每分鐘和停止時會印一行 `[summary ...]`，列出這段時間每種漏字原因的次數（同一原因最多印 5 行 `[drop]`，次數照算；不印逐字稿）。截圖最後那行 `[summary end of session]` 回報即可。

行尾的數字這樣看：

- `estimate: corrected 7/7 segments, missed at most 4/11 (36%)`：切出 7 句、7 句有修正字幕；連同太短沒送辨識的共 11 段聲音，最多漏 4 段。這是**上限**，被正確略過的雜音也算在內；太小聲的秒數不算在內。
- `whole session: ...`：同樣的算法，但涵蓋整場，只在停止時印。這行其他數字只算到上一次 `[summary]` 為止，不是整場。
- `first draft median ... ms after speech starts`：從開口到送出第一個草稿的時間（含約 0.3 秒預錄，不含 Chrome 翻譯）。`correction latency` 則從句子的定稿草稿送出後起算，兩者起點不同。

| reason | 意思 |
| --- | --- |
| `vad_too_short` | 聲音不到 0.16 秒，當成雜音略過（0.08 秒以上而且 1 秒內有下一句，會併進下一句） |
| `vad_too_quiet_seconds`（在 drops 前面） | 有聲音但太小聲，沒被當成說話的秒數 |
| `short_held`（在 drops 前面） | 不到 0.3 秒的短片段，等 Whisper 確認才顯示 |
| `speculative_started`／`speculative_adopted`／`speculative_discarded`（在 drops 前面） | Whisper 搶跑的開始／用上／作廢次數，見上面「Whisper 搶跑」。作廢不是漏句，那句會照常重聽。`speculative_error` 是其中出錯或逾時的次數，`speculative_postponed` 是其中等顯卡空出來才補跑的次數 |
| `speaker_split`／`speaker_many`／`speaker_unsure`（在 drops 前面） | 一段裡換人而切成兩句／多人同時說話／分不出是誰的次數 |
| `speaker_late`／`speaker_error`（在 drops 前面） | 聲紋來不及算／算不出來，那句照常顯示，只是分不出是誰 |
| `short_unclear` | 短片段沒通過 Whisper 確認，多半是雜音，不顯示（也會讓 `ui_never_shown` 加 1） |
| `draft_no_text`／`draft_repeat`／`draft_gibberish`／`draft_error` | 草稿辨識沒聽出字／整句重複字／亂碼／出錯 |
| `draft_suspect` | 草稿像是聽錯語言或亂碼，先不顯示、等 Whisper 重聽（沒有修正階段時直接丟棄）。括號內是原因：`cantonese` 粵語字、`han` 整句漢字、`mixed` 漢字黏英文碎片、`foreign` 德文或西班牙文等、`other_script` 其他文字、`salad` 零碎韓文、`chant` 同一個片假名詞重複三次以上 |
| `partial_draft_suspect`（在 drops 前面） | 講話途中的草稿可疑，沒有顯示，定稿仍會處理 |
| `whisper_suspect` | Whisper 的結果也可疑，再聽一次或不採用；括號內原因同上 |
| `asr_garbled` | 重聽後仍是亂碼，或翻譯模型不認得這個詞，顯示 `［聽不清］` |
| `suspect_lost` | 可疑草稿或短片段還沒等到重聽結果就被新句子擠掉、輪不到或出錯，這句沒有顯示 |
| 其他 `whisper_...` | Whisper 修正被擋下或出錯，改用草稿文字翻譯；草稿本身可疑時會再聽一次，或顯示 `［聽不清］` |
| `mt_translit_repeat` | 譯文只是把同一個詞照發音拼三次以上（例如「歐馬羅歐馬羅歐馬羅」），重試一次，仍相同就顯示 `［聽不清］` |
| `mt_echo`／`mt_repeat`／`mt_empty`／`number_missing` | 譯文沒翻／重複字／空白／漏數字，自動重試一次 |
| `mt_prompt_leak` | 譯文整句都是提示詞（例如「上一句原文：…」），不帶上下文重試一次；只夾帶一部分時直接剝除，記在 drops 前面的 `mt_prompt_leak_stripped` |
| `mt_too_long` | 譯文比原文長太多，多半混進上一句，不帶上下文重試一次；兩次都太長就取較短的 |
| `mt_truncated` | 譯文碰到長度上限被切斷，加大額度重試一次；寫 `runaway output` 的是模型亂講停不下來，不加大 |
| `source_stray_script_removed`（在 drops 前面） | 韓文句夾 1–2 個漢字／假名（或日文句夾韓文），當成聽錯，翻譯前移除 |
| `mt_timeout`／`mt_error`／`translation_failed` | 本機翻譯失敗，改由 Chrome 翻譯 |
| `number_changed`／`number_added` | 譯文數字和原文不同（前者已改回）／多出數字 |
| `hy_mt_slow`（在 drops 前面） | 翻譯模型太慢的次數（7B 低於每秒 15 個 token、1.8B 低於 40），見上面「7B 很慢」 |
| `correction_queue_full` | 修正來不及做，先做最新一句，舊句保留草稿字幕 |
| `correction_stale` | 修正晚了 4 秒以上，而且已經有更新的句子，舊句保留草稿字幕 |
| `ui_chrome_...` | Chrome 翻譯不可用、逾時、出錯或沒翻（`echo`）。句子不會消失：先顯示 `［原文］`，修正字幕到了再換掉 |
| `ui_correction_untranslated` | 修正後沒有譯文，保留已翻好的草稿 |
| `ui_throttle_...`／`ui_late_...` | 字幕換太快被下一句取代／太晚到（晚到的修正可以蓋掉下一句還沒講完的草稿，但不會蓋掉下一句的定稿） |
| **`ui_never_shown`** | **整句從頭到尾沒出現在畫面上，這個數字最重要** |

## 隱私與安全

- 後端只監聽 127.0.0.1（本機），而且只接受 Chrome 擴充功能連線；音訊只在記憶體處理，不存檔、不上傳；預設不印逐字稿。
- 辨識與翻譯的**文字**會存在本機的 `backend\learning.jsonl`（見「自動學習」），不想留就設 `WLT_LEARNING=off`。
- 模型來源：SenseVoice 從 sherpa-onnx 官方 repo、Whisper turbo 從 ggerganov 官方 repo、whisper.cpp 從 ggml-org GitHub release、HY-MT 從騰訊官方 repo、llama.cpp 從 ggml-org GitHub release；下載後驗證 SHA-256（HY-MT 沒有內建雜湊，只核對下載長度），不符自動刪除。選用的聲紋模型從 k2-fsa/sherpa-onnx GitHub release，也沒有內建雜湊，試跑成功才安裝。
- 套件只從 PyPI 安裝：sherpa-onnx、websockets、numpy。

## 驗證回報（請告訴我）

用一支回放試 3–5 分鐘，回報：①字幕大概慢幾秒 ②中文翻得懂嗎、哪句翻錯 ③有沒有錯誤提示。
我再依結果調整切句、詞庫或修正階段的取捨（例如修正太慢就跳過舊句）。
