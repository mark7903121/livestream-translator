@echo off
rem Double-click: replays made-up subtitles through the real subtitle code in
rem the browser and shows a report. Works offline; needs no Python or Node.
rem Chrome is preferred because the extension runs there, then Edge. The
rem default app for .html comes last: it can be an editor.
title Subtitle replay test
set "PAGE=%~dp0tools\replay\replay.html"
set "BROWSER="
if exist "%ProgramFiles%\Microsoft\Edge\Application\msedge.exe" set "BROWSER=%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"
if exist "%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe" set "BROWSER=%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"
if exist "%LocalAppData%\Google\Chrome\Application\chrome.exe" set "BROWSER=%LocalAppData%\Google\Chrome\Application\chrome.exe"
if exist "%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe" set "BROWSER=%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"
if exist "%ProgramFiles%\Google\Chrome\Application\chrome.exe" set "BROWSER=%ProgramFiles%\Google\Chrome\Application\chrome.exe"
if not exist "%PAGE%" echo [ERROR] tools\replay\replay.html not found. Extract the whole zip first.
if not exist "%PAGE%" pause
if not exist "%PAGE%" exit /b 1
if defined BROWSER start "" "%BROWSER%" "%PAGE%"
if not defined BROWSER start "" "%PAGE%"
