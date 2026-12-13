"""Command line: python -m cladsim.cli project.json [--gcode file.nc] [--out folder]"""
import argparse
import json
import sys

from .simulation import Simulation, load_config, default_config


def main(argv=None):
    ap = argparse.ArgumentParser(description="CladSim batch run")
    ap.add_argument("config", nargs="?", help="project JSON (saved from the GUI)")
    ap.add_argument("--gcode", help="override G-code file")
    ap.add_argument("--out", help="output folder")
    ap.add_argument("--dx", type=float, help="cell size [mm]")
    ap.add_argument("--no-mech", action="store_true", help="thermal only")
    a = ap.parse_args(argv)
    cfg = load_config(a.config) if a.config else default_config()
    if a.gcode:
        cfg["gcode_file"] = a.gcode
    if a.out:
        cfg["output"]["folder"] = a.out
    if a.dx:
        cfg["numerics"]["dx_mm"] = a.dx
    if a.no_mech:
        cfg["numerics"]["enable_mechanics"] = False
    last = [0]

    def prog(f, msg=""):
        if int(f * 50) != last[0]:
            last[0] = int(f * 50)
            print(f"[{f*100:5.1f}%] {msg}", flush=True)

    sim = Simulation(cfg, progress=prog).run()
    sim.save()
    print(json.dumps(sim.summary, indent=2))


if __name__ == "__main__":
    sys.exit(main())
