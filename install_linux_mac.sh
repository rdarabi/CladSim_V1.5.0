#!/usr/bin/env bash
# CladSim installer for Linux / macOS (needs python3 with tkinter: python3-tk on Ubuntu)
set -e
cd "$(dirname "$0")"
python3 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cat > run_cladsim.sh <<'EOS'
#!/usr/bin/env bash
cd "$(dirname "$0")" && ./.venv/bin/python run_cladsim.py "$@"
EOS
chmod +x run_cladsim.sh
echo "Installed. Start with ./run_cladsim.sh"
