@echo off
chcp 65001 >nul
title LE SSERAFIM Weverse 回放微調（第二輪）
cd /d %~dp0
if not exist ".venv\Scripts\python.exe" (
  echo 請先跑過 run-finetune.bat 建立環境。
  pause
  exit /b 1
)
echo 下載前請確認 cookies.txt 已放在 finetune 資料夾（下載成功後自動刪除）。
echo 中斷或失敗可直接重跑，已完成的階段會跳過，不用重下載、不用重訓練。
pause
.venv\Scripts\python.exe run_weverse_pipeline.py
if errorlevel 1 (
  echo.
  echo 執行失敗，請把上方錯誤訊息截圖回報。進度已保留，重跑會接續。
  pause
  exit /b 1
)
echo.
echo 完成。用 start-backend-fim.bat 啟動即為第二輪微調模型。
pause
exit /b 0
