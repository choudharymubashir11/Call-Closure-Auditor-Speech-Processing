@echo off
setlocal
cd /d "%~dp0"
echo Call Closure Auditor - checking setup...
python launcher.py setup
if errorlevel 1 echo Setup failed. Read the error above; keep this window open for diagnosis.
pause
