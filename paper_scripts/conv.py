import os as _os, sys as _sys
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
RUNS = _os.path.join(ROOT, "paper_runs") + "/"
_os.makedirs(RUNS, exist_ok=True)
_sys.path.insert(0, ROOT)
import sys, json, time
from cladsim.simulation import load_config, Simulation
if __name__=="__main__":
    out={}
    for dx in [float(a) for a in sys.argv[1:]]:
        c=load_config(ROOT+'/examples/plate_project.json')
        c["numerics"].update(dx_mm=dx, enable_mechanics=False); c["output"].update(write_vtk=False)
        t0=time.time(); s=Simulation(c, log=lambda *a: None).run()
        sm=dict(s.summary); sm["wall"]=time.time()-t0
        import numpy as np
        sm["probe_t"]=list(map(float,s.probe_t)); sm["probe_T"]=np.array(s.probe_T).tolist(); sm["probe_names"]=s.probe_names
        out[str(dx)]=sm; print(dx, sm["wall"], flush=True)
        json.dump(out, open(f"{RUNS}conv_{'_'.join(sys.argv[1:])}.json","w"), default=float)
