@echo off
chcp 65001 >nul
title Du bao Thoi tiet Hue

echo.
echo ============================================================
echo   DU BAO THOI TIET HUE  |  CNN 1D+LSTM  |  HUTECH 2026
echo ============================================================
echo.

cd /d "%~dp0"
echo [OK] Thu muc: %CD%

python --version >nul 2>&1
if errorlevel 1 ( echo [LOI] Chua cai Python! & pause & exit /b 1 )
for /f "tokens=*" %%v in ('python --version 2^>^&1') do echo [OK] %%v

pip show streamlit >nul 2>&1
if errorlevel 1 (
    echo [*] Cai dependencies...
    pip install -r requirements.txt -q
    if errorlevel 1 ( echo [LOI] Cai dat that bai & pause & exit /b 1 )
)
echo [OK] Dependencies san sang.
echo.
echo ============================================================
echo [*] Chay: app.py   ^|   http://localhost:8501
echo [*] Nhan Ctrl+C de dung.
echo ============================================================
echo.
streamlit run app.py --server.port 8501 --browser.gatherUsageStats false
echo. & pause
