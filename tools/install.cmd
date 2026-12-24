@echo off
rem Installs Nunn from this unpacked folder, for you alone (docs/install.md)
if not exist "%~dp0nunnc.exe" (
  echo Unpack the .zip file first: right-click it, Extract All. Then run install.cmd in the new folder.
) else (
  powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1"
)
pause
