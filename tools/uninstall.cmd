@echo off
rem Removes Nunn (docs/install.md)
cd /d "%TEMP%"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" -Remove & pause & exit /b
