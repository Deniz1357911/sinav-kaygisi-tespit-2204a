@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================================
echo   RehberNabiz (SKET-AI) - %100 Yerel Ag & Ollama Surumu
echo   Bu Bilgisayar : http://127.0.0.1:8000
echo   Okul Yerel Agi: http://[PC-IP]:8000  (Intranet / Cevrimdisi)
echo ============================================================
if exist "%LOCALAPPDATA%\Programs\Ollama\ollama.exe" (
    powershell -NoProfile -Command "try { Invoke-RestMethod http://127.0.0.1:11434/api/tags -TimeoutSec 1 | Out-Null } catch { Start-Process '%LOCALAPPDATA%\Programs\Ollama\ollama.exe' -ArgumentList 'serve' -WindowStyle Hidden }"
)
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:8000"
".venv\Scripts\uvicorn.exe" backend.main:app --host 0.0.0.0 --port 8000
pause
