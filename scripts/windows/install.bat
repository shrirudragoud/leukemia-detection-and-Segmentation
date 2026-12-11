@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title FBPTAT installer
echo ===============================================================
echo  FBPTAT first-iteration model: installation (private environment)
echo  Creates the folder .venv here. Your other Python environments,
echo  including the one of the main model, are NOT changed.
echo ===============================================================

set "PYEXE="
if defined FBPTAT_PYTHON set "PYEXE=%FBPTAT_PYTHON%"
if not defined PYEXE for %%V in (3.12 3.11 3.13 3.10) do if not defined PYEXE (
  py -%%V -c "import tkinter" >nul 2>&1 && set "PYEXE=py -%%V"
)
if not defined PYEXE (
  python -c "import sys,tkinter;assert sys.version_info>=(3,10)" >nul 2>&1 && set "PYEXE=python"
)
if not defined PYEXE (
  echo.
  echo ERROR: no suitable Python found. Install Python 3.12 from https://www.python.org/downloads/windows/
  echo        and tick "tcl/tk and IDLE" and "Add python.exe to PATH" in the installer, then run this file again.
  goto :fail
)
echo Using: %PYEXE%
%PYEXE% --version

if exist ".venv\Scripts\python.exe" (
  echo Environment .venv already exists, reusing it.
) else (
  echo Creating environment .venv ...
  %PYEXE% -m venv .venv
  if errorlevel 1 goto :fail
)
set "VPY=%~dp0.venv\Scripts\python.exe"

echo.
echo [1/4] Updating pip ...
"%VPY%" -m pip install --upgrade pip
if errorlevel 1 goto :fail

echo.
echo [2/4] Installing PyTorch (CPU build, about 200 MB) ...
"%VPY%" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 (
  echo CPU index not reachable, trying the standard index ...
  "%VPY%" -m pip install torch
  if errorlevel 1 goto :fail
)

echo.
echo [3/4] Installing the other libraries ...
"%VPY%" -m pip install -r requirements.txt
if errorlevel 1 goto :fail

echo.
echo [4/4] Self test ...
"%VPY%" self_test.py
if errorlevel 1 goto :fail

echo.
echo ===============================================================
echo  Installation finished. Start the program with run_gui.bat
echo ===============================================================
pause
exit /b 0

:fail
echo.
echo INSTALLATION FAILED. Read the messages above. Common fixes are in README_WINDOWS.txt
pause
exit /b 1
