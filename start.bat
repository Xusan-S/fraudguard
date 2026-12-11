@echo off
rem FraudGuard, Windows: install everything and start the app with one command.
rem   start.bat           the app at http://127.0.0.1:8000
rem   start.bat --demo    + the step-by-step demo presentation
rem Finds Python 3.11-3.13 (installs 3.11 with winget if there is none), then runs start.py.
setlocal
cd /d "%~dp0"
set "CHECK=import sys; sys.exit(0 if (3, 11) <= sys.version_info[:2] <= (3, 13) else 1)"
set "PY="

call :find
if defined PY goto :run

echo ==^> Python 3.11-3.13 not found, installing Python 3.11 with winget
where winget >nul 2>&1
if errorlevel 1 goto :manual
winget install -e --id Python.Python.3.11 --scope user --accept-package-agreements --accept-source-agreements
set "P311=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if exist "%P311%" set PY="%P311%"
if defined PY goto :run
call :find
if defined PY goto :run

:manual
echo Python 3.11, 3.12 or 3.13 is needed (3.14 is not supported by the pinned torch).
echo Install it from https://www.python.org/downloads/release/python-3119/
echo (tick "Add python.exe to PATH"), then run start.bat again.
exit /b 1

:run
%PY% start.py %*
exit /b %errorlevel%

:find
for %%V in (3.11 3.12 3.13) do if not defined PY py -%%V -c "%CHECK%" >nul 2>&1 && set "PY=py -%%V"
if defined PY exit /b 0
python -c "%CHECK%" >nul 2>&1 && set "PY=python"
exit /b 0
