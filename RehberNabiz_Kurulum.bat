@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
echo ====================================================================
echo   RehberNabiz (SKET-AI) - Otomatik Kurulum ve Baslatma (TUBITAK 2204-A)
echo ====================================================================
echo.

where uv >nul 2>nul
if %errorlevel% neq 0 (
    if exist "%USERPROFILE%\.local\bin\uv.exe" (
        set "PATH=%USERPROFILE%\.local\bin;%PATH%"
    ) else (
        echo [1/4] uv paket yoneticisi indiriliyor...
        powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
        set "PATH=%USERPROFILE%\.local\bin;%PATH%"
    )
)

echo [2/4] Python 3.12 sanal ortami (.venv) hazirlaniyor...
uv venv --python 3.12 --allow-existing .venv
if %errorlevel% neq 0 (
    echo HATA: Python 3.12 sanal ortami olusturulamadi.
    pause
    exit /b 1
)

echo [3/4] Yapay zeka, ses ve web kutuphaneleri kuruluyor...
uv pip install --python ".venv\Scripts\python.exe" -r requirements.txt
if %errorlevel% neq 0 (
    echo HATA: Bagimliliklar kurulamadi.
    pause
    exit /b 1
)

echo [4/4] Yerel model ve sifir-PII demo veritabani hazirlaniyor...
".venv\Scripts\python.exe" -c "from ml.analyzer import MultimodalAnxietyAnalyzer; from backend.database import init_db, DB_PATH; MultimodalAnxietyAnalyzer(auto_train=True); init_db(DB_PATH); print('HAZIR')"

echo.
echo Kurulum tamamlandi! Web arayuzu aciliyor: http://127.0.0.1:8000
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:8000"
".venv\Scripts\uvicorn.exe" backend.main:app --host 127.0.0.1 --port 8000
pause
