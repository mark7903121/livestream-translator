@echo off
rem Double-click: checks the translations in backend\learning.jsonl.
rem Drop files on it: .vtt/.srt subtitles, .txt window text, .jsonl log.
title livestream platform Live Translate - Quality report
"%~dp0.venv\Scripts\python.exe" "%~dp0tools\quality_report.py" %*
pause
