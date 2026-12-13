@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Follow the Python 3.12 setup steps in README.md first.
  pause
  exit /b 1
)
if not exist "data\processed\expanded-16.23-jungler-v1.json" (
  echo Download the separate data folder and copy data into this project folder.
  echo See README.md.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m dragon_control.desktop
if errorlevel 1 pause
