@echo off
REM Egyszeri telepítés Windowson (Python 3.10+ szükséges: https://www.python.org/downloads/ - "Add to PATH" bepipálva)
cd /d "%~dp0"
python -m venv .venv || (echo Python nem talalhato & pause & exit /b 1)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements-mt5.txt
if not exist config.toml copy config.mt5.example.toml config.toml
echo.
echo Kesz. Nyisd meg az MT5 terminalt, jelentkezz be a DEMO szamladra,
echo engedelyezd az Algo Trading gombot, majd inditsd: start_mt5.bat
pause
