import os as _os, sys as _sys
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
RUNS = _os.path.join(ROOT, "paper_runs") + "/"
_os.makedirs(RUNS, exist_ok=True)
_sys.path.insert(0, ROOT)
import sys, json
from cladsim.simulation import load_config, Simulation
if __name__=="__main__":
    c=load_config(ROOT+'/examples/plate_project.json')
    c["numerics"].update(dx_mm=1.0, mech_coarsen=1); c["output"].update(write_vtk=False)
    s=Simulation(c, log=lambda *a: None).run()
    ref=json.load(open(RUNS+'316L/summary.json'))
    json.dump({"dx1":s.summary["max_displacement_mm"],"dx05":ref["max_displacement_mm"],
               "vm1":s.summary["max_von_Mises_MPa"],"vm05":ref["max_von_Mises_MPa"],"wall1":s.summary["wall_time_s"]},
              open(RUNS+'dist_check.json','w'))
