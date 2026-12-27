@echo off
chcp 65001 >nul
cd /d %~dp0
title livestream platform Live Translate - Backend

rem Keep pip's download cache inside this folder, so installing on
rem another drive (e.g. F:) does not quietly fill up C:.
set "PIP_CACHE_DIR=%~dp0.pip-cache"

set "PY="
where py >nul 2>nul
if not errorlevel 1 set "PY=py -3"
rem Really run python: the Microsoft Store placeholder is found by "where"
rem as well, but does nothing.
if not defined PY (
  python -c "import venv" >nul 2>nul
  if not errorlevel 1 set "PY=python"
)
rem Custom install location, PATH not picked up yet.
if not defined PY if exist "F:\Python315\python.exe" set PY="F:\Python315\python.exe"
if not defined PY (
  echo [ERROR] Python not found.
  echo Install Python 3.11 or newer from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH" during installation, then run this again.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment...
  %PY% -m venv .venv
  if errorlevel 1 (
    echo [ERROR] Failed to create virtual environment.
    pause
    exit /b 1
  )
)

rem Skip pip (and the network) when this requirements.txt is installed
rem already and the packages really load.
fc /b backend\requirements.txt .venv\installed-requirements.txt >nul 2>nul
if not errorlevel 1 .venv\Scripts\python.exe -c "import numpy, sherpa_onnx, websockets" >nul 2>nul
if errorlevel 1 (
  echo Installing packages, this may take a few minutes...
  .venv\Scripts\python.exe -m pip install --upgrade pip --quiet
  .venv\Scripts\python.exe -m pip install -r backend\requirements.txt
  if errorlevel 1 (
    echo [ERROR] Package installation failed. Check your network and run again.
    pause
    exit /b 1
  )
  copy /y backend\requirements.txt .venv\installed-requirements.txt >nul
)

echo Checking speech model (first run downloads about 240 MB)...
.venv\Scripts\python.exe backend\download_model.py
if errorlevel 1 (
  echo [ERROR] Model download failed. Check your network and run again.
  pause
  exit /b 1
)

echo Checking accuracy models (first run downloads about 3.2 GB:
echo Whisper GPU correction + HY-MT translation)...
.venv\Scripts\python.exe backend\download_accurate.py
if errorlevel 1 (
  echo [WARN] Accuracy models not ready; starting in fast mode only.
  echo Run this file again later to finish the download.
)

echo.
echo Starting backend. Keep this window open while watching livestream platform.
echo Press Ctrl+C to stop.
echo.
.venv\Scripts\python.exe backend\server.py
pause
