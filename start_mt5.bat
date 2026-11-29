@echo off
REM Indítás Windowson. Első futás előtt: telepitsd.bat
cd /d "%~dp0"
if not exist config.toml (
  echo Hianyzik a config.toml - masold le a config.mt5.example.toml fajlt config.toml neven.
  pause
  exit /b 1
)
call .venv\Scripts\activate.bat
python -m trader -c config.toml run
pause
