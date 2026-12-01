@echo off
setlocal
cd /d "%~dp0"
if not exist "runtime\python\pythonw.exe" (
    echo Portable runtime missing. Please extract the complete offline package.
    pause
    exit /b 1
)
start "" "runtime\python\pythonw.exe" -E -s app.py
