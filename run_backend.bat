@echo off
title Voice Backend Server (Kokoro TTS)
cd /d "%~dp0"

echo ========================================================
echo Starting Voice Backend Server...
echo ========================================================

:: Check if virtual environment exists; auto-create if missing
if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found in .venv. Setting it up...
    where python >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] Python not found on PATH. Please install Python 3.12+.
        pause
        exit /b 1
    )
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv.
        pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    where nvidia-smi >nul 2>&1
    if errorlevel 1 (
        echo No NVIDIA GPU detected; installing CPU-only PyTorch...
        ".venv\Scripts\python.exe" -m pip install -r requirements-cpu.txt
        if errorlevel 1 (
            echo [ERROR] Failed to install requirements-cpu.txt.
            pause
            exit /b 1
        )
    )
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Failed to install requirements.txt.
        pause
        exit /b 1
    )
)

set "ALLOW_PROCESS_RESTART=1"

:loop
".venv\Scripts\python.exe" -m uvicorn app:create_app --factory --host 0.0.0.0 --port 8000
if "%ERRORLEVEL%"=="75" (
    echo.
    echo Restarting Voice Backend Server...
    echo.
    goto loop
)

pause
