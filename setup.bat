@echo off
setlocal
cd /d "%~dp0" || exit /b 1
python -m venv .venv || goto failed
rem Use an extended Windows path for Streamlit's deeply nested files.
".venv\Scripts\python.exe" -X utf8 -m pip install --prefix "\\?\%CD%\.venv" --no-compile --only-binary=:all: -r requirements.txt || goto failed
".venv\Scripts\python.exe" -m pip check || goto failed
echo Setup complete. Double-click run_app.bat to start.
pause
exit /b 0

:failed
echo Setup failed. Check the message above and the Windows steps in README.md.
pause
exit /b 1
