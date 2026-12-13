@echo off
REM Builds a standalone CladSim.exe folder (no Python needed on the target PC).
REM Run install_windows.bat first.
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python -m pip install pyinstaller
pyinstaller --noconfirm --windowed --name CladSim --icon cladsim\icon.ico ^
  --add-data "examples;examples" --collect-all pyamg --collect-submodules numba ^
  --hidden-import matplotlib.backends.backend_tkagg run_cladsim.py
echo.
echo Done: dist\CladSim\CladSim.exe  (zip the whole dist\CladSim folder to share)
pause
