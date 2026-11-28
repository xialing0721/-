@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
echo ============================================================
echo  DeepSeek x VRChat AI - install
echo ============================================================

set "PY="
rem Prefer 3.12: rapidocr-onnxruntime / faster-whisper have no wheels for 3.13+ yet
py -3.12 --version >nul 2>nul && set "PY=py -3.12"
if not defined PY (
    py -3.11 --version >nul 2>nul && set "PY=py -3.11"
)
if not defined PY (
    py -3 --version >nul 2>nul && set "PY=py -3"
)
if not defined PY (
    python --version >nul 2>nul && set "PY=python"
)
if not defined PY (
    echo Python not found. Installing Python 3.12 with winget...
    winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
    echo.
    echo Python installed. Close this window and double-click install.bat again.
    pause
    exit /b 1
)
echo Using: %PY%

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment .venv ...
    %PY% -m venv .venv || goto :fail
)
".venv\Scripts\python.exe" -m pip install --upgrade pip || goto :fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt -r requirements-vision.txt -r requirements-voice.txt || goto :fail
rem OCR on the GPU (any DirectX 12 card): ~0.2 s per frame instead of ~2 s. Both packages provide "onnxruntime".
".venv\Scripts\python.exe" -m pip uninstall -y onnxruntime >nul 2>nul
".venv\Scripts\python.exe" -m pip install onnxruntime-directml || ".venv\Scripts\python.exe" -m pip install onnxruntime
rem NVIDIA GPU: CUDA 12 libraries for Whisper on the GPU (~0.2 s per sentence instead of ~3 s on CPU, ~1 GB download)
where nvidia-smi >nul 2>nul && ".venv\Scripts\python.exe" -m pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"

".venv\Scripts\python.exe" -m vrc_ai.setup_wizard
echo.
echo Done. Next: open VRChat, then double-click selftest.bat
pause
exit /b 0

:fail
echo.
echo Install FAILED. Copy the messages above and send them to Claude.
pause
exit /b 1
