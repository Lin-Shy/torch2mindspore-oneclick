@echo off
setlocal EnableExtensions DisableDelayedExpansion

set "PROJECT_ROOT=%~dp0"
set "PYTHON=%PROJECT_ROOT%.venv\Scripts\python.exe"
set "INTERACTIVE="

if not exist "%PYTHON%" (
  echo [ERROR] Project virtual environment was not found:
  echo %PYTHON%
  echo Follow README.md or docs\usage instructions to install the environment first.
  exit /b 2
)

set "CHECKPOINT=%~1"
if not defined CHECKPOINT (
  set "INTERACTIVE=1"
  echo Enter the full path to checkpoint_best.pt and press Enter:
  set /p "CHECKPOINT=> "
)

if not defined CHECKPOINT (
  echo [ERROR] No checkpoint path was provided.
  exit /b 2
)

if not "%~2"=="" (
  echo [ERROR] Only one checkpoint path is accepted.
  exit /b 2
)

if not exist "%CHECKPOINT%" (
  echo [ERROR] File not found:
  echo %CHECKPOINT%
  if defined INTERACTIVE pause
  exit /b 10
)

pushd "%PROJECT_ROOT%" >nul
"%PYTHON%" -m torch2mindspore.runner "%CHECKPOINT%"
set "RESULT=%ERRORLEVEL%"
popd

if defined INTERACTIVE pause
exit /b %RESULT%
