@echo off
setlocal
cd /d "%~dp0" || exit /b 1
".venv\Scripts\python.exe" -X utf8 check_retrieval.py
set "result=%errorlevel%"
pause
exit /b %result%
