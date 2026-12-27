@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
echo ====================================================================
echo   RehberNabiz (SKET-AI) - Yerel Ag & Ollama Otomatik Kurulum
echo   Odabasi 75. Yil Ortaokulu / LGS Hazirlik (100%% Cevrimdisi KVKK)
echo ====================================================================
echo.

where uv >nul 2>nul
if %errorlevel% neq 0 (
    if exist "%USERPROFILE%\.local\bin\uv.exe" (
        set "PATH=%USERPROFILE%\.local\bin;%PATH%"
    ) else (
        echo [1/5] uv paket yoneticisi indiriliyor...
        powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
        set "PATH=%USERPROFILE%\.local\bin;%PATH%"
    )
)

echo [2/5] Python 3.12 sanal ortami (.venv) hazirlaniyor...
uv venv --python 3.12 --allow-existing .venv
if %errorlevel% neq 0 (
    echo HATA: Python 3.12 sanal ortami olusturulamadi.
    pause
    exit /b 1
)

echo [3/5] Yapay zeka, ses ve web kutuphaneleri kuruluyor...
uv pip install --python ".venv\Scripts\python.exe" -r requirements.txt
if %errorlevel% neq 0 (
    echo HATA: Bagimliliklar kurulamadi.
    pause
    exit /b 1
)

echo [4/5] Yerel Ollama AI motoru ve qwen2.5:1.5b modeli kontrol ediliyor...
set "OLLAMA_BIN="
if exist "%LOCALAPPDATA%\Programs\Ollama\ollama.exe" set "OLLAMA_BIN=%LOCALAPPDATA%\Programs\Ollama\ollama.exe"
if "%OLLAMA_BIN%"=="" (
    where ollama >nul 2>nul && set "OLLAMA_BIN=ollama"
)
if "%OLLAMA_BIN%"=="" (
    echo      Ollama indiriliyor ve sessiz kuruluyor...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "Invoke-WebRequest -Uri 'https://ollama.com/download/OllamaSetup.exe' -OutFile '$env:TEMP\OllamaSetup.exe'; Start-Process '$env:TEMP\OllamaSetup.exe' -ArgumentList '/VERYSILENT','/NORESTART' -Wait; Remove-Item '$env:TEMP\OllamaSetup.exe' -ErrorAction SilentlyContinue"
    if exist "%LOCALAPPDATA%\Programs\Ollama\ollama.exe" set "OLLAMA_BIN=%LOCALAPPDATA%\Programs\Ollama\ollama.exe"
)
if not "%OLLAMA_BIN%"=="" (
    powershell -NoProfile -Command "try { Invoke-RestMethod http://127.0.0.1:11434/api/tags -TimeoutSec 1 | Out-Null } catch { Start-Process '%OLLAMA_BIN%' -ArgumentList 'serve' -WindowStyle Hidden; Start-Sleep -Seconds 3 }"
    "%OLLAMA_BIN%" pull qwen2.5:1.5b
) else (
    echo      UYARI: Ollama kurulamadi; uygulama yerel ML motoruyla devam edecek.
)

echo [5/5] Yerel model ve sifir-PII demo veritabani hazirlaniyor...
".venv\Scripts\python.exe" -c "from ml.analyzer import MultimodalAnxietyAnalyzer; from backend.database import init_db, DB_PATH; MultimodalAnxietyAnalyzer(auto_train=True); init_db(DB_PATH); print('HAZIR')"

echo.
echo Kurulum tamamlandi! Yerel agda baslatiliyor (http://127.0.0.1:8000)...
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:8000"
".venv\Scripts\uvicorn.exe" backend.main:app --host 0.0.0.0 --port 8000
pause
