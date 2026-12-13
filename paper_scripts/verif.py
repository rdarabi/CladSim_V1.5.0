import os as _os, sys as _sys
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
RUNS = _os.path.join(ROOT, "paper_runs") + "/"
_os.makedirs(RUNS, exist_ok=True)
_sys.path.insert(0, ROOT)
import sys, json, copy, numpy as np, time
from cladsim.simulation import default_config, Simulation, load_config
K0=273.15
def rosenthal(dx, out):
    L=["G21 G90","G0 X10 Y20 Z0","M3 S1000","G1 X50 F300","M5","M30"]
    open(RUNS+"ros.nc","w").write("\n".join(L)+"\n")
    c=default_config()
    c["gcode_file"]=RUNS+"ros.nc"
    c["substrate"].update(x0_mm=0,y0_mm=0,Lx_mm=80,Ly_mm=40,Lz_mm=20)
    m=c["material"]
    m.update(rho=8000.0, latent_heat=1.0, melt_k_factor=1.0, emissivity=0.0, T_solidus_C=3900.0, T_liquidus_C=3950.0)
    m["k"]=[[0,20.0],[4000,20.0]]; m["cp"]=[[0,500.0],[4000,500.0]]
    c["process"].update(power_W=600.0, absorptivity=0.5, beam_radius_mm=1.5, goldak_depth_mm=1.5,
                        goldak_front_mm=1.5, goldak_rear_mm=1.5, goldak_ff=1.0, bead_width_mm=0.1, layer_height_mm=0.1)
    c["environment"].update(h_conv=0.0, h_bottom=0.0)
    c["numerics"].update(dx_mm=dx, enable_mechanics=False, max_cool_time_s=0.0, snapshot_interval_s=1.0)
    c["output"].update(folder=out, write_vtk=False)
    t0=time.time(); s=Simulation(c, log=lambda *a: None).run(); w=time.time()-t0
    g=s.grid; T=s.T_end_deposition - K0
    j=g.index_of([0,20e-3,0])[1]; k=int(np.nonzero(g.zc<0)[0].max())
    x=g.xc*1e3; prof=T[:, j, k]
    kz=np.arange(g.shape[2]); i=g.index_of([45e-3,0,0])[0]
    depth=(0-g.zc)*1e3; dprof=T[i, j, :]
    np.save(out+"_Txz.npy", T[:, j, :]); np.save(out+"_zc.npy", g.zc); np.save(out+"_xc.npy", g.xc)
    return dict(x=x.tolist(), Tx=prof.tolist(), y=float(g.yc[j]*1e3), z=float(g.zc[k]*1e3), xs=float(g.xc[i]*1e3),
                depth=depth.tolist(), Tz=dprof.tolist(), wall=w, E_in=s.thermal.energy_in, E_st=s.thermal.internal_energy(),
                t_end=s.t_dep_end)
def adiabatic(dx):
    c=load_config(ROOT+'/examples/plate_project.json')
    c["environment"].update(h_conv=0.0, h_bottom=0.0); c["material"]["emissivity"]=0.0
    c["numerics"].update(dx_mm=dx, enable_mechanics=False, max_cool_time_s=0.0)
    c["output"].update(write_vtk=False)
    s=Simulation(c, log=lambda *a: None).run()
    return dict(E_in=s.thermal.energy_in, E_st=s.thermal.internal_energy())
if __name__=="__main__":
    res={}
    for dx in (1.0, 0.5):
        res[f"adi_{dx}"]=adiabatic(dx); print('adiabatic', dx, res[f"adi_{dx}"], flush=True)
    for dx in (1.0, 0.5, 0.25):
        res[f"ros_{dx}"]=rosenthal(dx, RUNS+f"ros_{dx}"); print('exact-solution test', dx, res[f"ros_{dx}"]["wall"], flush=True)
    json.dump(res, open(RUNS+"verif.json","w"))
