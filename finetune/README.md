# 成員聲音微調工具包

用官方 FIM-LOG 的韓文字幕微調 Whisper，讓它更適應五位成員的聲音、
暱稱與常用詞。只供個人使用，不要散布下載的音訊或訓練出的模型。

## 需求
- NVIDIA 顯卡（RTX 3060 Ti 8 GB 可跑，訓練時不要同時玩遊戲）
- F 槽暫時空出約 20 GB
- 已安裝主專案並跑過一次後端（需要現有 Whisper 模型做資料過濾）
- ffmpeg 由工具包自動安裝（imageio-ffmpeg），不用自己裝

## 執行
雙擊 run-finetune.bat，依序自動：
1. 下載最多 20 支官方 FIM-LOG 音訊與韓文字幕（約 1-2 GB）
2. 依字幕切段，用現有模型轉錄比對，丟掉對不上的片段
   （官方字幕是剪輯過的，這步避免學到錯誤對齊）
3. LoRA 微調 2 輪（數小時，建議睡前跑）
4. 轉成 ggml q8_0，安裝到 backend\models\whisper\...-fim.bin

開始下載前會先檢查顯示卡、套件、後端模型與磁碟空間，有問題會直接停下來說明。

## 第二輪：Weverse 回放（run-finetune-weverse.bat）
1. 先跑過 run-finetune.bat 建立環境。只是要重建環境的話，看到 [1/4] 就可以關掉視窗。
2. 在已登入 Weverse 的 Chrome 用「Get cookies.txt LOCALLY」匯出，改名為
   cookies.txt 放進 finetune 資料夾。**它等同你的登入憑證，不要傳給別人。**
3. 關掉後端視窗，雙擊 run-finetune-weverse.bat。

- 失敗或中斷就直接重跑，做完的階段會跳過。訓練中途中斷則要從頭訓練。
- cookies.txt 在下載階段全部成功後自動刪除。中途放棄的話請自己刪掉。
- 同一支影片一直失敗：從 weverse_urls.txt 刪掉那一行再重跑。
- 想整個重來（例如換一批影片）：刪掉 .weverse-pipeline.json，重新放 cookies.txt。

## 啟用微調模型
啟動後端前設定環境變數（在 start-backend.bat 同一個視窗）：
  set WLT_WHISPER_MODEL=F:\weverse-live-translate\backend\models\whisper\ggml-large-v3-turbo-q8_0-fim.bin
不設定就用原版模型，翻其他影片時建議用原版。

## 清理
訓完可刪：data\、segments\、checkpoints\、merged\、whisper.cpp\、.venv\
