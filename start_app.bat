@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================================
echo   RehberNabiz (SKET-AI) - TUBITAK 2204-A Destek Sistemi
echo   Web Arayuzu: http://127.0.0.1:8000
echo ============================================================
".venv\Scripts\uvicorn.exe" backend.main:app --host 127.0.0.1 --port 8000
pause
