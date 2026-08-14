@echo off
setlocal EnableExtensions DisableDelayedExpansion

set "PROJECT_ROOT=%~dp0"
set "PYTHON=%PROJECT_ROOT%.venv\Scripts\python.exe"

echo Setting up the model converter environment...
echo This can take several minutes on the first run.
echo.

if not exist "%PYTHON%" (
  py -3.11 -m venv "%PROJECT_ROOT%.venv"
  if errorlevel 1 goto :failed
)

"%PYTHON%" -m pip install --upgrade pip
if errorlevel 1 goto :failed

"%PYTHON%" -m pip install torch==2.6.* --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto :failed

"%PYTHON%" -m pip install mindspore==2.9.0 -i https://repo.mindspore.cn/pypi/simple --trusted-host repo.mindspore.cn --extra-index-url https://repo.huaweicloud.com/repository/pypi/simple
if errorlevel 1 goto :failed

"%PYTHON%" -m pip install -e "%PROJECT_ROOT%"
if errorlevel 1 goto :failed

"%PYTHON%" -c "import mindspore; mindspore.run_check()"
if errorlevel 1 goto :failed

echo.
echo Environment setup completed successfully.
echo You can now use convert_model.cmd.
pause
exit /b 0

:failed
echo.
echo [ERROR] Environment setup failed with exit code %ERRORLEVEL%.
echo Check the network connection and make sure Python 3.11 is installed.
pause
exit /b 1
