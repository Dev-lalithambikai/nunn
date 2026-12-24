@echo off
rem Removes Nunn (docs/install.md)
rem (goto) ends this file first: it is deleted while it runs
cd /d "%TEMP%"
(goto) 2>nul & powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" -Remove & pause
