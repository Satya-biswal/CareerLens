@echo off
echo.
echo ╔══════════════════════════════════════════╗
echo ║     CareerLens AI - Startup Script       ║
echo ╚══════════════════════════════════════════╝
echo.

:: Check Python
python --version >nul 2>&1
IF ERRORLEVEL 1 (
    echo [ERROR] Python is not installed or not in PATH.
    echo         Download from https://python.org
    pause & exit /b 1
)

:: Create venv if needed
IF NOT EXIST "backend\venv\" (
    echo [INFO] Creating virtual environment...
    python -m venv backend\venv
)

:: Activate venv
call backend\venv\Scripts\activate.bat

:: Install dependencies
echo [INFO] Installing dependencies (first run may take a minute)...
pip install -q --upgrade pip
pip install -q -r backend\requirements.txt

echo.
echo [INFO] Dependencies ready!
echo.

:: Ask for Gemini API key
SET /P GEMINI_KEY="[OPTIONAL] Enter Gemini API key (or press Enter to skip): "
IF NOT "%GEMINI_KEY%"=="" (
    SET GEMINI_API_KEY=%GEMINI_KEY%
    echo [INFO] Gemini key set for this session.
) ELSE (
    echo [INFO] No key provided - set it later in the UI.
)

echo.
echo [INFO] Starting Flask backend on http://localhost:5000
echo        First run trains ML models - may take ~30 seconds
echo.

:: Start backend
start "CareerLens Backend" /B python backend\app.py

:: Wait a moment
timeout /t 5 /nobreak > nul

:: Open frontend
echo [INFO] Opening frontend in browser...
start "" "%CD%\frontend\index.html"

echo.
echo ══════════════════════════════════════════
echo   Frontend: %CD%\frontend\index.html
echo   Backend:  http://localhost:5000
echo ══════════════════════════════════════════
echo.
echo Press any key to stop the backend server.
pause > nul

taskkill /F /IM python.exe /T >nul 2>&1
echo [INFO] Server stopped.
