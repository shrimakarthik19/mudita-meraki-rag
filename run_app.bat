@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo Double-click setup.bat first, then run this launcher again.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -X utf8 -m streamlit run app.py --server.address=127.0.0.1 --browser.serverAddress=127.0.0.1 --server.showEmailPrompt=false --browser.gatherUsageStats=false
if errorlevel 1 (
    echo If a package is missing, run setup.bat.
    pause
    exit /b 1
)
