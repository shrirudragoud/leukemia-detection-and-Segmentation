@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Not installed yet. Run install.bat first.
  pause
  exit /b 1
)
rem uses half of the CPU cores so that a running main model is not slowed down; set FBPTAT_THREADS=n to change
".venv\Scripts\python.exe" fbptat_gui.py %*
if errorlevel 1 (
  echo.
  echo The program stopped with an error. Run self_test.bat to check the installation.
  pause
)
