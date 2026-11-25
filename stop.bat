@echo off
title Stop AI Quality Inspection
echo Stopping AI Quality Inspection servers...
taskkill /FI "WINDOWTITLE eq AI Quality Inspection - Backend*" /T /F > nul 2>&1
taskkill /FI "WINDOWTITLE eq AI Quality Inspection - Frontend*" /T /F > nul 2>&1
for /f "tokens=5" %%a in ('netstat -aon ^| findstr :8000 ^| findstr LISTENING') do taskkill /f /pid %%a > nul 2>&1
for /f "tokens=5" %%a in ('netstat -aon ^| findstr :5173 ^| findstr LISTENING') do taskkill /f /pid %%a > nul 2>&1
echo All servers stopped.
timeout /t 2 > nul
