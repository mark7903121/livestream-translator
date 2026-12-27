@echo off
chcp 65001 >nul
title livestream platform Live Translate Backend (FIM fine-tuned model)
set "WLT_WHISPER_MODEL=%~dp0backend\models\whisper\ggml-large-v3-turbo-q8_0-fim.bin"
if not exist "%WLT_WHISPER_MODEL%" echo [WARN] No fine-tuned model yet, using the original Whisper model.
if not exist "%WLT_WHISPER_MODEL%" set "WLT_WHISPER_MODEL="
if defined WLT_WHISPER_MODEL echo Using fine-tuned Whisper model: %WLT_WHISPER_MODEL%
call "%~dp0start-backend.bat"
