@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist ".venv\Scripts\python.exe" (
    echo Run install.bat first.
    pause
    exit /b 1
)
echo Starting AI. Press Ctrl+C to stop (all inputs are released on exit).
".venv\Scripts\python.exe" -m vrc_ai.main %*
pause
