@echo off
rem Double-click once: installs the speaker labels (about 28 MB, CPU only).
rem To remove them again, delete the folder backend\models\speaker.
title livestream platform Live Translate - Speaker labels
if not exist "%~dp0.venv\Scripts\python.exe" echo Run start-backend.bat once first, then this file again.
if exist "%~dp0.venv\Scripts\python.exe" "%~dp0.venv\Scripts\python.exe" "%~dp0backend\speakers.py"
pause
