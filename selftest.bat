@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist ".venv\Scripts\python.exe" (
    echo Run install.bat first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m vrc_ai.selftest %*
echo.
echo Report: %~dp0selftest_report.txt
start "" notepad "%~dp0selftest_report.txt"
pause
