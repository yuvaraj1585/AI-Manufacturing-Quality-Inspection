@echo off
chcp 65001 > nul
title AI Quality Inspection - Launcher
color 0A
cls
echo ======================================================================
echo       Multi-Product AI Quality Inspection Platform - Launcher
echo ======================================================================
echo.
echo [*] Checking environment...

set "APP_DIR=%~dp0"
if "%APP_DIR:~-1%"=="\" set "APP_DIR=%APP_DIR:~0,-1%"
set "FRONTEND_DIR=%APP_DIR%\frontend"

set "VENV_PYTHON="
if exist "%APP_DIR%\.venv\Scripts\python.exe" set "VENV_PYTHON=%APP_DIR%\.venv\Scripts\python.exe"
if not defined VENV_PYTHON if exist "%APP_DIR%\..\.venv\Scripts\python.exe" set "VENV_PYTHON=%APP_DIR%\..\.venv\Scripts\python.exe"

if not defined VENV_PYTHON (
    where python > nul 2>&1
    if errorlevel 1 (
        color 0C
        echo [ERROR] Python virtual environment not found and python is not on PATH.
        echo         Expected .venv in "%APP_DIR%" or its parent folder.
        pause
        exit /b 1
    )
    set "VENV_PYTHON=python"
)

if not exist "%FRONTEND_DIR%\node_modules" (
    echo [*] Installing frontend dependencies ^(first run^)...
    pushd "%FRONTEND_DIR%"
    call npm install
    if errorlevel 1 (
        popd
        color 0C
        echo [ERROR] npm install failed. Make sure Node.js is installed.
        pause
        exit /b 1
    )
    popd
)

echo [1/3] Starting FastAPI Backend on http://127.0.0.1:8000 ...
start "AI Quality Inspection - Backend" /d "%APP_DIR%" cmd /k ""%VENV_PYTHON%" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload"

echo [2/3] Starting Vite React Frontend on http://localhost:5173 ...
start "AI Quality Inspection - Frontend" /d "%FRONTEND_DIR%" cmd /k "npm run dev"

echo [3/3] Initializing servers...
timeout /t 3 /nobreak > nul

echo.
echo [*] Opening browser to http://localhost:5173 ...
start "" "http://localhost:5173"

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
echo   [Tip] To stop both servers, press any key below.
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
