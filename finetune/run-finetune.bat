@echo off
chcp 65001 >nul
title LE SSERAFIM Whisper 微調工具包
cd /d %~dp0
set UV=%~dp0uv.exe
if not exist "%UV%" (
  echo 下載 uv（Python 環境管理工具）...
  powershell -Command "Invoke-WebRequest https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip -OutFile uv.zip; Expand-Archive uv.zip -DestinationPath . -Force; Remove-Item uv.zip"
)
if not exist ".venv\Scripts\python.exe" (
  echo 建立 Python 3.12 環境並安裝套件（第一次約下載 3 GB，含 PyTorch CUDA）...
  "%UV%" python install 3.12
  "%UV%" venv --python 3.12 .venv
  "%UV%" pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu124
  "%UV%" pip install --python .venv\Scripts\python.exe -r requirements.txt
)
"%UV%" pip install --python .venv\Scripts\python.exe -r requirements.txt || goto :err
set PY=.venv\Scripts\python.exe
echo.
echo 檢查顯示卡、套件、後端模型與磁碟空間...
%PY% run_weverse_pipeline.py --check || goto :err
echo.
echo [1/4] 下載官方 FIM-LOG 音訊與韓文字幕
%PY% download_data.py || goto :err
echo.
echo [2/4] 切段並過濾（用現有模型比對字幕，約 30-60 分鐘）
%PY% prepare_dataset.py || goto :err
echo.
echo [3/4] LoRA 微調（數小時，建議睡前執行；中斷可從 checkpoints 續跑需手動）
%PY% train_lora.py || goto :err
echo.
echo [4/4] 轉成 whisper.cpp 格式並安裝
%PY% convert_model.py || goto :err
echo.
echo 完成。啟用微調模型：set WLT_WHISPER_MODEL=%%CD%%\..\backend\models\whisper\ggml-large-v3-turbo-q8_0-fim.bin 後再啟動後端。
pause
exit /b 0
:err
echo 執行失敗，請把上方錯誤訊息截圖回報。
pause
exit /b 1
