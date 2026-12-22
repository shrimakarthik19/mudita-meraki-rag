@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo Please run setup.bat first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -X utf8 start_openrouter.py
if errorlevel 1 (
    pause
    exit /b 1
)
