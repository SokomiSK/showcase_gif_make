@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Falta el entorno local .venv. Revisa README.md.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m steamshowcase
if errorlevel 1 pause
