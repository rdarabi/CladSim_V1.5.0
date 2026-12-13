import os as _os, sys as _sys
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
RUNS = _os.path.join(ROOT, "paper_runs") + "/"
_os.makedirs(RUNS, exist_ok=True)
_sys.path.insert(0, ROOT)
import json, numpy as np
k,rho,cp=20.,8000.,500.; a=k/(rho*cp); P=300.; v=5e-3
sig2=(1.5e-3)**2/6.0          # Goldak exp(-3x^2/a^2)  ->  Gaussian variance a^2/6
Lx,Ly,H=80e-3,40e-3,20e-3
t_on,t_off=0.2236,0.2236+8.0
def N(x,m,s2): return np.exp(-(x-m)**2/(2*s2))/np.sqrt(2*np.pi*s2)
def T_an(x,y,z,t,nt=6000):
    tp=np.linspace(t_on,min(t,t_off),nt)
    xs=10e-3+v*(tp-t_on); ys=20e-3
    s2=2*a*(t-tp)+sig2
    gx=sum(N(x[:,None],m,s2) for m in (xs,-xs,2*Lx-xs))
    gy=sum(N(y,m,s2) for m in (ys,-ys,2*Ly-ys))
    gz=2*(N(z,0.0,s2)+N(z,-2*H,s2))
    f=gx*gy*gz
    return 25+P/(rho*cp)*np.trapezoid(f,tp,axis=1)
if __name__=="__main__":
    d=json.load(open(RUNS+'verif.json')); out={}
    for dx in ("1.0","0.5","0.25"):
        r=d[f"ros_{dx}"]; x=np.array(r["x"])*1e-3; T=np.array(r["Tx"])
        Ta=T_an(x,r["y"]*1e-3,r["z"]*1e-3,r["t_end"])
        m=(x>12e-3)&(x<75e-3)&((Ta-25)>5)
        e=np.abs(T-Ta)[m]; rel=e/(Ta.max()-25)
        out[dx]={"x":(x*1e3).tolist(),"T":T.tolist(),"Ta":Ta.tolist(),"Linf":float(e.max()),"L2":float(np.sqrt(np.mean(e**2))),
                 "Linf_rel":float(rel.max()),"peak_num":float(T.max()),"peak_an":float(Ta.max()),"t":r["t_end"],"z":r["z"],"y":r["y"]}
        print(dx,'t',round(r["t_end"],3),'z',r["z"],'y',r["y"],'peak num/an %.1f %.1f'%(T.max(),Ta.max()),'Linf %.2f K  L2 %.2f K  Linf/peakrise %.4f'%(e.max(),np.sqrt(np.mean(e**2)),rel.max()))
    json.dump(out,open(RUNS+'analytic.json','w'))
