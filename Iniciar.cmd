@echo off
setlocal
cd /d "%~dp0"

rem Si se abre desde dentro del ZIP, Windows saca solo este archivo.
if not exist "instalar.ps1" (
    echo Faltan archivos. Extrae el ZIP completo en una carpeta y abre Iniciar.cmd desde ahi.
    pause
    exit /b 1
)

rem Se revisa cada vez: si algo se borro, se vuelve a ofrecer la instalacion.
".venv\Scripts\python.exe" -m steamshowcase.requisitos >nul 2>nul
if not errorlevel 1 goto abrir

powershell -NoProfile -ExecutionPolicy Bypass -File "instalar.ps1"
if errorlevel 1 (
    pause
    exit /b 1
)

:abrir
".venv\Scripts\python.exe" -m steamshowcase
if errorlevel 1 pause
