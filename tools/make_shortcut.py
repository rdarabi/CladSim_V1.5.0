"""Create a desktop shortcut for CladSim (Windows)."""
import os
import subprocess
import sys

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pyw = os.path.join(root, ".venv", "Scripts", "pythonw.exe")
target = pyw if os.path.isfile(pyw) else sys.executable
script = os.path.join(root, "run_cladsim.py")
icon = os.path.join(root, "cladsim", "icon.ico")
ps = (
    "$d=[Environment]::GetFolderPath('Desktop');"
    "$s=(New-Object -ComObject WScript.Shell).CreateShortcut($d+'\\CladSim.lnk');"
    f"$s.TargetPath='{target}';"
    f"$s.Arguments='\"{script}\"';"
    f"$s.WorkingDirectory='{root}';"
    f"$s.IconLocation='{icon}';"
    "$s.Save()"
)
r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps])
print("Desktop shortcut created." if r.returncode == 0 else "Could not create shortcut (use run_windows.bat).")
