@echo off
setlocal
cd /d "%~dp0"
echo Call Closure Auditor - starting your project...
python launcher.py run
if errorlevel 1 echo See the error above. Run Setup_Project.bat if dependencies are missing.
pause
