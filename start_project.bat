@echo off
cd /d "%~dp0"
echo ===================================================
echo Starting AI Resume Job Recommender Project
echo ===================================================

set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"

if not exist "%PYTHON_EXE%" (
    echo [ERROR] Virtual environment python not found at:
    echo "%PYTHON_EXE%"
    echo Please make sure .venv exists.
    pause
    exit /b 1
)

echo [1/2] Starting FastAPI Backend on port 8000...
start "Backend Server (FastAPI)" cmd /k "cd /d "%~dp0" && "%PYTHON_EXE%" -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload"

echo [2/2] Starting Frontend on port 3000...
start "Frontend Server" cmd /k "cd /d "%~dp0" && "%PYTHON_EXE%" -m http.server 3000 --directory frontend"

echo.
echo Services have been launched in separate windows!
echo Backend API: http://127.0.0.1:8000
echo Frontend UI: http://localhost:3000
echo.
timeout /t 2 >nul
start http://localhost:3000
echo You can close this window. The servers will continue running in their respective windows.
pause

