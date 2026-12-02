@echo off
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0terrain.ps1" %*
exit /b %ERRORLEVEL%
