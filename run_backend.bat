@echo off
title Voice Backend Server (Kokoro TTS)
cd /d "%~dp0"

echo ========================================================
echo Starting Voice Backend Server...
echo ========================================================

:: Check if virtual environment exists
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found in .venv.
    echo Please make sure the virtual environment is set up.
    pause
    exit /b 1
)

:: Run the FastAPI Uvicorn server
".venv\Scripts\python.exe" -m uvicorn app:create_app --factory --host 0.0.0.0 --port 8000

pause
