@echo off
chcp 65001 > nul
title AI Quality Inspection - Launcher
color 0A
cls
echo ======================================================================
echo          AI Quality Inspection Platform (Stages 1 - 4 Unified)
echo ======================================================================
echo.
echo [*] Checking environment...

set ROOT_DIR=D:\AI_Quality_Inspection
set APP_DIR=D:\AI_Quality_Inspection\AI_Quality_Inspection
set VENV_UVICORN=D:\AI_Quality_Inspection\.venv\Scripts\uvicorn.exe
set FRONTEND_DIR=D:\AI_Quality_Inspection\AI_Quality_Inspection\frontend

if not exist "%VENV_UVICORN%" (
    color 0C
    echo [ERROR] Virtual environment uvicorn not found at:
    echo         %VENV_UVICORN%
    echo Please make sure .venv exists in D:\AI_Quality_Inspection
    pause
    exit /b 1
)

echo [1/3] Starting FastAPI Backend on http://127.0.0.1:8000 ...
start "AI Quality Inspection - Backend" /d "%APP_DIR%" "%VENV_UVICORN%" backend.main:app --host 127.0.0.1 --port 8000 --reload

echo [2/3] Starting Vite React Frontend on http://localhost:5173 ...
start "AI Quality Inspection - Frontend" /d "%FRONTEND_DIR%" cmd /c "npm run dev"

echo [3/3] Initializing servers...
timeout /t 3 /nobreak > nul

echo.
echo [*] Opening browser to http://localhost:5173 ...
start http://localhost:5173

color 0B
echo.
echo ======================================================================
echo   Application successfully started!
echo.
echo   - Web UI:      http://localhost:5173
echo   - Backend API: http://127.0.0.1:8000
echo   - Swagger API: http://127.0.0.1:8000/docs
echo   - Health:      http://127.0.0.1:8000/api/health
echo.
echo   [Tip] To stop both servers, close this window or press any key below.
echo ======================================================================
echo.
pause

echo.
echo [*] Stopping servers...
taskkill /FI "WINDOWTITLE eq AI Quality Inspection - Backend*" /T /F > nul 2>&1
taskkill /FI "WINDOWTITLE eq AI Quality Inspection - Frontend*" /T /F > nul 2>&1
for /f "tokens=5" %%a in ('netstat -aon ^| findstr :8000 ^| findstr LISTENING') do taskkill /f /pid %%a > nul 2>&1
for /f "tokens=5" %%a in ('netstat -aon ^| findstr :5173 ^| findstr LISTENING') do taskkill /f /pid %%a > nul 2>&1
echo [*] All servers stopped.
timeout /t 2 > nul
