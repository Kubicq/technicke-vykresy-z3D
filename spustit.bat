@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Prvni spusteni: instaluji knihovny...
  py -3.10 -m venv .venv || python -m venv .venv
  .venv\Scripts\python -m pip install -r requirements.txt
)
.venv\Scripts\python -m vykres.app %*
pause
