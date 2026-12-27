@echo off
rem Same as the usual start file, but translates with HY-MT 7B.
rem Uses the fine-tuned Whisper model when there is one.
if /i not "%WLT_HY_MODEL%"=="7b-force" set "WLT_HY_MODEL=7b"
rem Use the program's defaults (all off), whatever Windows still remembers.
rem To turn one on, write on after its = sign here.
set "WLT_SPEAKERS="
set "WLT_DRAFT_TRANSLATE="
set "WLT_PARTIAL="
set "WLT_START=start-backend.bat"
if exist "%~dp0backend\models\whisper\ggml-large-v3-turbo-q8_0-fim.bin" set "WLT_START=start-backend-fim.bat"
echo Using HY-MT 7B via %WLT_START%
call "%~dp0%WLT_START%"
