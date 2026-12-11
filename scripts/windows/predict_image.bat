@echo off
rem Drag one or more image files onto this file, or:  predict_image.bat C:\path\image.jpg
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Not installed yet. Run install.bat first.
  pause
  exit /b 1
)
if "%~1"=="" (
  echo Drag an image file onto predict_image.bat, or give the path as an argument.
  pause
  exit /b 1
)
set "PYTHONPATH=%~dp0src"
".venv\Scripts\python.exe" -m leukemia_ml.fbptat_infer models\fbptat_fbptt.pt %*
pause
