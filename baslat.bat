@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
chcp 65001 >nul
if not exist ".venv\Scripts\python.exe" (
 echo Ilk once kurulum.bat dosyasini calistirin.
 pause
 exit /b 1
)
".venv\Scripts\python.exe" -c "import sys; print(sys.version)" >nul 2>&1
if errorlevel 1 (
 echo Mevcut .venv Python yorumlayicisi acilamiyor.
 echo Python 3.11/3.12 kurulumunu ve kurulum.bat durumunu kontrol edin.
 pause
 exit /b 1
)
echo Tarayicida http://127.0.0.1:8501 adresini acin.
echo Kapatmak icin terminalde Ctrl+C.
".venv\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
pause
