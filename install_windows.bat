@echo off
REM ===== CladSim installer for Windows =====
REM Requires Python 3.10-3.13 from https://www.python.org (tick "Add python.exe to PATH" and keep "tcl/tk" selected).
setlocal
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
echo Creating virtual environment...
%PY% -m venv .venv || (echo Python not found. Install it from python.org first. & pause & exit /b 1)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt || (echo Package installation failed. & pause & exit /b 1)
echo Creating desktop shortcut...
python tools\make_shortcut.py
echo.
echo Installation finished. Start CladSim from the desktop shortcut or run_windows.bat
pause
