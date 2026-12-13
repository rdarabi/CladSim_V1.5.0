import os as _os, sys as _sys
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
RUNS = _os.path.join(ROOT, "paper_runs") + "/"
_os.makedirs(RUNS, exist_ok=True)
_sys.path.insert(0, ROOT)
import sys, json
from cladsim.simulation import load_config, Simulation, apply_alloy, default_config
if __name__=="__main__":
    which=sys.argv[1]
    if which=="316L":
        c=load_config(ROOT+'/examples/plate_project.json')
        c["numerics"].update(dx_mm=0.5, mech_coarsen=2)
    elif which=="625":
        c=load_config(ROOT+'/examples/in625_on_S355_project.json')
        c["numerics"].update(dx_mm=0.5, mech_coarsen=2)
    elif which=="718":
        c=load_config(ROOT+'/examples/in718_project.json')
        c["numerics"].update(dx_mm=0.5, mech_coarsen=2)
    c["output"].update(folder=f"{RUNS}{which}", vtk_series=False)
    s=Simulation(c).run(); s.save()
    import numpy as np
    np.save(f"{RUNS}{which}/mech_history.npy", np.array(s.mech.history))
