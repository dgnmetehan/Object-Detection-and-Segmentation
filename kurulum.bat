@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
chcp 65001 >nul
echo ====================================================
echo YZM521 Computer Vision Lab - ilk kurulum
echo Internet baglantisi gerekir. Python 3.11 veya 3.12 x64.
echo ====================================================
if exist ".venv\Scripts\python.exe" goto haveenv
where py >nul 2>&1
if errorlevel 1 goto fallbackpython
py -3.11 -c "import sys; assert sys.maxsize>2**32" >nul 2>&1
if errorlevel 1 goto try312
py -3.11 -m venv .venv
if errorlevel 1 goto fail
goto haveenv
:try312
py -3.12 -c "import sys; assert sys.maxsize>2**32" >nul 2>&1
if errorlevel 1 goto fallbackpython
py -3.12 -m venv .venv
if errorlevel 1 goto fail
goto haveenv
:fallbackpython
python -c "import sys; assert sys.version_info[:2] in [(3,11),(3,12)] and sys.maxsize>2**32" >nul 2>&1
if errorlevel 1 (
 echo Python 3.11/3.12 64-bit bulunamadi. https://www.python.org/downloads/ adresinden kurun.
 goto fail
)
python -m venv .venv
if errorlevel 1 goto fail
:haveenv
set "PY=%~dp0.venv\Scripts\python.exe"
"%PY%" -c "import sys; assert sys.version_info[:2] in [(3,11),(3,12)] and sys.maxsize>2**32; print(sys.version)"
if errorlevel 1 goto fail
"%PY%" -m pip install --upgrade pip
if errorlevel 1 goto fail
set "INDEX=https://download.pytorch.org/whl/cpu"
if "%CVLAB_CPU%"=="1" goto torchinstall
if "%CVLAB_CUDA%"=="1" goto usecuda
where nvidia-smi >nul 2>&1
if errorlevel 1 goto torchinstall
nvidia-smi >nul 2>&1
if errorlevel 1 goto torchinstall
:usecuda
set "INDEX=https://download.pytorch.org/whl/cu128"
:torchinstall
echo PyTorch wheel index: %INDEX%
"%PY%" -m pip install torch==2.7.1 torchvision==0.22.1 --index-url "%INDEX%"
if not errorlevel 1 goto libraries
if "%INDEX%"=="https://download.pytorch.org/whl/cpu" goto fail
echo CUDA paket kurulumu basarisiz. CPU paketi deneniyor...
"%PY%" -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto fail
:libraries
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto fail
"%PY%" -m pip check
if errorlevel 1 goto fail
"%PY%" -c "import torch,torchvision,streamlit,ultralytics,cv2; print('torch:',torch.__version__,'torchvision:',torchvision.__version__,'CUDA:',torch.cuda.is_available())"
if errorlevel 1 goto fail
echo Matematik ve goruntu isleme kontrolleri calistiriliyor...
"%PY%" app.py --check
if errorlevel 1 goto partial
echo Model dosyalari ve kucuk etiketli veri hazirlaniyor...
"%PY%" app.py --prepare
if errorlevel 1 goto partial
"%PY%" app.py --smoke
if errorlevel 1 goto partial
echo ====================================================
echo Kurulum ve gercek model kontrolleri tamamlandi.
echo baslat.bat ile uygulamayi acabilirsiniz.
echo ====================================================
pause
exit /b 0
:partial
echo Model/veri hazirligi veya gercek cikarim testi tamamlanamadi.
echo Sayisal deneyler, klasik segmentasyon ve paketli U-Net kullanilabilir.
echo Ag baglantisini / surucuyu kontrol edip kurulum.bat dosyasini tekrar calistirin.
"%PY%" app.py --check
echo Ayrintilar README.md dosyasinda.
pause
exit /b 2
:fail
echo Kurulum tamamlanamadi. Yukaridaki hatayi kontrol edin.
echo README.md dosyasindaki manuel komutlari deneyebilirsiniz.
pause
exit /b 1
