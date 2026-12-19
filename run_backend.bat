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
