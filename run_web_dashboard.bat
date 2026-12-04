@echo off
title KWS Microcontroller Web Dashboard
cd /d "%~dp0"
echo ===================================================
echo Starting Microcontroller KWS Interactive Web Dashboard
echo ===================================================
echo Binding to local interface...
echo.
.venv\Scripts\python.exe src/web_dashboard.py
pause
