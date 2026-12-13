import os as _os, sys as _sys
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
RUNS = _os.path.join(ROOT, "paper_runs") + "/"
_os.makedirs(RUNS, exist_ok=True)
_sys.path.insert(0, ROOT)
import sys, json, time, numpy as np
from cladsim.simulation import load_config
from cladsim import surrogate as S
if __name__=="__main__":
    cfg=load_config(ROOT+'/examples/plate_project.json')
    keys=["power_W","speed_factor","absorptivity","preheat_C"]
    ranges={k:S.PARAMS[k][3] for k in keys}
    fid={"dx_mm":1.0,"enable_mechanics":False,"mech_coarsen":1}
    t0=time.time()
    k1,X=S.design(ranges,32,seed=0)
    res=S.run_design(cfg,keys,X,fid,workers=2,log=lambda m:None)
    ttrain=time.time()-t0
    k2,Xt=S.design(ranges,10,seed=123)
    rest=S.run_design(cfg,keys,Xt,fid,workers=2,log=lambda m:None)
    sur=S.Surrogate.from_runs(keys,ranges,X,res,fidelity=fid)
    sur.outputs=[o for o in sur.outputs if o in S.DEFAULT_OUTPUTS or o.startswith("phases.zones.clad.second")]
    t1=time.time(); sur.train(); tfit=time.time()-t1
    sur.save(RUNS+'sur.json')
    out={"ttrain":ttrain,"tfit":tfit,"n":len(X),"metrics":sur.metrics,"test":{}}
    t2=time.time(); 
    for o in sur.outputs:
        yt=np.array([r.get(o,np.nan) for r in rest]); 
        p=sur.predict(Xt,[o])[o]
        out["test"][o]={"y":yt.tolist(),"mu":p[0].tolist(),"sd":p[1].tolist()}
    out["tpred_per_point_ms"]=(time.time()-t2)/len(Xt)/len(sur.outputs)*1e3
    for o in ["peak_temperature_C","dilution_mid_section","solidification_G_median_K_per_mm"]:
        S1,ST=sur.sobol(o); out.setdefault("sobol",{})[o]={"S1":S1.tolist(),"ST":ST.tolist()}
    x,pred,feas=sur.optimize("cooling_rate_at_solidus_median_K_per_s","max",[("dilution_mid_section",">=",0.05),("dilution_mid_section","<=",0.15)])
    out["opt"]={"x":x.tolist(),"feas":bool(feas),"pred":{o:[float(v[0][0]),float(v[1][0])] for o,v in pred.items()}}
    json.dump(out,open(RUNS+'sur_out.json','w'))
    print('done',ttrain,tfit)
