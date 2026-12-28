@echo off
setlocal
set "PYTHONPATH=%~dp0python"
set "PYTHONSAFEPATH=1"
python -m karyo_android %*
exit /b %errorlevel%
