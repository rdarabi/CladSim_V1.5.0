"""Gaussian-process surrogate of CladSim over process parameters.

Workflow
  1. design: Latin-hypercube samples of the selected process parameters
  2. data:   run CladSim for every sample (in parallel) at a chosen fidelity
  3. train:  one GP per scalar output (ARD squared-exponential kernel + noise,
             hyper-parameters by maximum marginal likelihood), inputs scaled to
             [0,1], outputs standardised; leave-one-out (LOO) validation in closed form
  4. use:    instant prediction with uncertainty, 2-D process maps, Sobol
             sensitivity indices, constrained optimisation of the process window.

The surrogate is only valid for the geometry / toolpath / material of the base
project and inside the parameter ranges used for training.
"""
import copy
import json
import math
import os
import time
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import qmc

# parameter catalogue: key -> (config section, config key, label, default range)
PARAMS = {
    "power_W":        ("process", "power_W", "Laser power [W]", (600.0, 1400.0)),
    "speed_factor":   ("process", "feed_override", "Scan-speed factor (x G-code F) [-]", (0.6, 1.6)),
    "absorptivity":   ("process", "absorptivity", "Absorption efficiency [-]", (0.35, 0.55)),
    "preheat_C":      ("environment", "T_preheat_C", "Substrate preheat [C]", (25.0, 300.0)),
    "bead_width_mm":  ("process", "bead_width_mm", "Bead width [mm]", (1.8, 3.0)),
    "beam_radius_mm": ("process", "beam_radius_mm", "Beam radius [mm]", (0.8, 1.4)),
    "h_conv":         ("environment", "h_conv", "Convection h [W/m2K]", (10.0, 60.0)),
}

DEFAULT_OUTPUTS = [
    "peak_temperature_C", "melt_pool_mean_width_mm", "melt_pool_mean_depth_mm", "melt_pool_mean_length_mm",
    "max_penetration_into_substrate_mm", "mean_penetration_under_clad_mm", "dilution_mid_section", "unfused_deposit_fraction",
    "cooling_rate_at_solidus_median_K_per_s", "solidification_G_median_K_per_mm",
    "solidification_R_median_mm_per_s", "microstructure.primary_spacing_um_median",
    "max_displacement_mm", "max_von_Mises_MPa", "max_PEEQ",
    "cracking.Solidification (hot) cracking.max_index", "cracking.Ductility-dip cracking.max_index",
    "cracking.HAZ liquation cracking.max_index", "cracking.Residual stress (s1 / UTS).max_index",
]


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            out[key] = float(v)
    return out


# ---------------------------------------------------------------- design + runs
def design(ranges, n, seed=0):
    """Latin hypercube in the given {param: (lo, hi)} ranges -> (n, d) array."""
    keys = list(ranges)
    u = qmc.LatinHypercube(d=len(keys), seed=seed).random(n)
    lo = np.array([ranges[k][0] for k in keys]); hi = np.array([ranges[k][1] for k in keys])
    return keys, lo + u * (hi - lo)


def apply_params(cfg, keys, x):
    c = copy.deepcopy(cfg)
    for k, v in zip(keys, x):
        sec, key = PARAMS[k][0], PARAMS[k][1]
        c[sec][key] = float(v)
    return c


def _run_one(args):
    """Worker: run one simulation, return (index, flattened summary, wall s, error)."""
    i, cfg = args
    os.environ["NUMBA_NUM_THREADS"] = "1"          # one thread per worker process
    try:
        from .simulation import Simulation
        t0 = time.time()
        sim = Simulation(cfg, log=lambda *a: None).run()
        return i, flatten(sim.summary), time.time() - t0, None
    except Exception as e:  # pragma: no cover
        return i, {}, 0.0, f"{type(e).__name__}: {e}"


def run_design(base_cfg, keys, X, fidelity, workers=1, progress=None, cancel=None, log=print):
    """Run CladSim for every row of X. fidelity: dict(dx_mm, enable_mechanics, mech_coarsen)."""
    jobs = []
    for i, x in enumerate(X):
        c = apply_params(base_cfg, keys, x)
        c["numerics"].update(fidelity)
        c["output"]["write_vtk"] = False
        c["output"]["vtk_series"] = False
        jobs.append((i, c))
    results = [None] * len(jobs)
    old_env = os.environ.get("NUMBA_NUM_THREADS")
    done = 0
    t0 = time.time()
    if workers <= 1:
        it = map(_run_one, jobs)
        ex = None
    else:
        import concurrent.futures as cf
        import multiprocessing as mp
        # 'spawn' (the Windows default) everywhere: Numba's thread pool is not fork-safe
        # workers are started lazily: keep the variable set (inherited at spawn) for the whole design
        os.environ["NUMBA_NUM_THREADS"] = "1"
        ex = cf.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"))
        it = (f.result() for f in cf.as_completed([ex.submit(_run_one, j) for j in jobs]))
    try:
        for i, summ, wall, err in it:
            results[i] = summ
            done += 1
            if err:
                log(f"  run {i+1}: FAILED ({err})")
            else:
                log(f"  run {i+1}/{len(jobs)} done in {wall:.0f} s: " +
                    ", ".join(f"{k}={v:g}" for k, v in zip(keys, X[i])))
            if progress:
                el = time.time() - t0
                progress(done / len(jobs), f"training runs {done}/{len(jobs)}  (~{el/done*(len(jobs)-done)/60:.1f} min left)")
            if cancel and cancel():
                raise KeyboardInterrupt
    finally:
        if ex is not None:
            ex.shutdown(cancel_futures=True)
        if old_env is None:
            os.environ.pop("NUMBA_NUM_THREADS", None)
        else:
            os.environ["NUMBA_NUM_THREADS"] = old_env
    return results


# ---------------------------------------------------------------- Gaussian process
class GP:
    """Zero-mean GP on standardised data, ARD squared-exponential kernel."""

    def fit(self, X, y, restarts=4, seed=0):
        self.X = np.asarray(X, float)
        self.ym, self.ys = float(np.mean(y)), float(np.std(y) or 1.0)
        self.y = (np.asarray(y, float) - self.ym) / self.ys
        d = X.shape[1]
        rng = np.random.default_rng(seed)
        best = None
        starts = [np.r_[np.log(np.full(d, 0.4)), np.log(1.0), np.log(1e-2)]]
        starts += [np.r_[rng.uniform(-2.5, 1.0, d), rng.uniform(-1, 1), rng.uniform(-8, -2)] for _ in range(restarts)]
        bounds = [(-4.0, 3.0)] * d + [(-3.0, 3.0), (-12.0, 0.0)]
        for s in starts:
            try:
                r = minimize(self._nll, s, jac=True, method="L-BFGS-B", bounds=bounds)
                if best is None or r.fun < best.fun:
                    best = r
            except Exception:
                continue
        self.theta = best.x
        self._factor()
        return self

    def _K(self, A, B, theta):
        d = A.shape[1]
        ls, sf2 = np.exp(theta[:d]), np.exp(2 * theta[d])
        D = (A[:, None, :] - B[None, :, :]) / ls
        return sf2 * np.exp(-0.5 * (D ** 2).sum(-1)), D

    def _nll(self, theta):
        X, y = self.X, self.y
        n, d = X.shape
        K, D = self._K(X, X, theta)
        sn2 = np.exp(2 * theta[d + 1])
        Ky = K + (sn2 + 1e-8) * np.eye(n)
        try:
            L = cho_factor(Ky, lower=True)
        except np.linalg.LinAlgError:
            return 1e10, np.zeros_like(theta)
        a = cho_solve(L, y)
        nll = 0.5 * y @ a + np.log(np.diag(L[0])).sum() + 0.5 * n * np.log(2 * np.pi)
        W = np.outer(a, a) - cho_solve(L, np.eye(n))
        g = np.zeros_like(theta)
        for j in range(d):
            g[j] = -0.5 * np.sum(W * (K * D[:, :, j] ** 2))
        g[d] = -0.5 * np.sum(W * 2 * K)
        g[d + 1] = -0.5 * np.trace(W) * 2 * sn2
        return nll, g

    def _factor(self):
        n, d = self.X.shape
        K, _ = self._K(self.X, self.X, self.theta)
        self.sn2 = np.exp(2 * self.theta[d + 1])
        self.L = cho_factor(K + (self.sn2 + 1e-8) * np.eye(n), lower=True)
        self.alpha = cho_solve(self.L, self.y)

    def predict(self, Xs, return_std=True):
        Ks, _ = self._K(np.atleast_2d(Xs), self.X, self.theta)
        mu = Ks @ self.alpha * self.ys + self.ym
        if not return_std:
            return mu
        v = cho_solve(self.L, Ks.T)
        sf2 = np.exp(2 * self.theta[self.X.shape[1]])
        var = np.maximum(sf2 - np.einsum("ij,ji->i", Ks, v), 0.0)
        return mu, np.sqrt(var) * self.ys

    def loo(self):
        """Closed-form leave-one-out predictions (Rasmussen & Williams eq. 5.12)."""
        Kinv = cho_solve(self.L, np.eye(len(self.y)))
        mu = self.y - self.alpha / np.diag(Kinv)
        return mu * self.ys + self.ym

    def to_dict(self):
        return {"theta": self.theta.tolist(), "ym": self.ym, "ys": self.ys}

    @classmethod
    def from_dict(cls, X, y, d):
        g = cls()
        g.X = np.asarray(X, float)
        g.ym, g.ys = d["ym"], d["ys"]
        g.y = (np.asarray(y, float) - g.ym) / g.ys
        g.theta = np.asarray(d["theta"])
        g._factor()
        return g


class Surrogate:
    def __init__(self, keys, ranges, X, Y, outputs, base_project="", fidelity=None):
        self.keys = list(keys)
        self.lo = np.array([ranges[k][0] for k in keys], float)
        self.hi = np.array([ranges[k][1] for k in keys], float)
        self.X = np.asarray(X, float)
        self.Y = {o: np.asarray(v, float) for o, v in Y.items()}
        self.outputs = list(outputs)
        self.base_project = base_project
        self.fidelity = fidelity or {}
        self.gps = {}
        self.metrics = {}

    @classmethod
    def from_runs(cls, keys, ranges, X, results, outputs=None, **kw):
        ok = [i for i, r in enumerate(results) if r]
        X = np.asarray(X)[ok]
        results = [results[i] for i in ok]
        cand = outputs or sorted(set().union(*[r.keys() for r in results]))
        Y = {}
        for o in cand:
            v = np.array([r.get(o, np.nan) for r in results], float)
            if np.isfinite(v).all() and np.ptp(v) > 1e-12 * max(1.0, abs(v).max()):
                Y[o] = v
        return cls(keys, ranges, X, Y, list(Y), **kw)

    def u(self, X):
        return (np.atleast_2d(X) - self.lo) / (self.hi - self.lo)

    def train(self, log=print):
        U = self.u(self.X)
        for o in self.outputs:
            y = self.Y[o]
            g = GP().fit(U, y)
            self.gps[o] = g
            yl = g.loo()
            rmse = float(np.sqrt(np.mean((yl - y) ** 2)))
            q2 = float(1 - np.sum((yl - y) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-30))
            self.metrics[o] = {"LOO_RMSE": rmse, "LOO_Q2": q2, "range": [float(y.min()), float(y.max())]}
            log(f"  {o:55s} Q2(LOO) = {q2:6.3f}   RMSE = {rmse:.4g}")
        return self

    def predict(self, x, outputs=None):
        U = self.u(x)
        res = {}
        for o in outputs or self.outputs:
            m, s = self.gps[o].predict(U)
            if self.Y[o].min() >= 0:          # physically non-negative output
                m = np.maximum(m, 0.0)
            res[o] = (m, s)
        return res

    # ------------------------------------------------------------ analyses
    def sobol(self, output, n=4096, seed=1):
        """First-order and total Sobol indices (Saltelli/Jansen estimators) on the GP mean."""
        rng = np.random.default_rng(seed)
        d = len(self.keys)
        A = rng.random((n, d)); B = rng.random((n, d))
        g = self.gps[output]
        fA = g.predict(A, False); fB = g.predict(B, False)
        var = np.var(np.r_[fA, fB]) or 1e-30
        S1, ST = np.zeros(d), np.zeros(d)
        for i in range(d):
            ABi = A.copy(); ABi[:, i] = B[:, i]
            fAB = g.predict(ABi, False)
            S1[i] = np.mean(fB * (fAB - fA)) / var
            ST[i] = 0.5 * np.mean((fA - fAB) ** 2) / var
        return np.clip(S1, 0, 1), np.clip(ST, 0, 1)

    def grid2d(self, ix, iy, output, x0, n=60):
        gx = np.linspace(self.lo[ix], self.hi[ix], n)
        gy = np.linspace(self.lo[iy], self.hi[iy], n)
        GX, GY = np.meshgrid(gx, gy)
        P = np.tile(np.asarray(x0, float), (n * n, 1))
        P[:, ix] = GX.ravel(); P[:, iy] = GY.ravel()
        m, s = self.gps[output].predict(self.u(P))
        if self.Y[output].min() >= 0:
            m = np.maximum(m, 0.0)
        return GX, GY, m.reshape(n, n), s.reshape(n, n), P

    def optimize(self, objective, sense="min", constraints=(), n_starts=400, seed=0):
        """constraints: list of (output, op, value) with op in '<=', '>='.
        Penalised minimisation of the GP mean; returns best x and predictions."""
        rng = np.random.default_rng(seed)
        sign = 1.0 if sense == "min" else -1.0
        g = self.gps[objective]
        scale = max(np.ptp(self.Y[objective]), 1e-12)

        def viol(u):
            v = 0.0
            for o, op, val in constraints:
                pv = self.gps[o].predict(u[None], False)[0]
                sc = max(np.ptp(self.Y[o]), 1e-12)
                d = (pv - val) if op == "<=" else (val - pv)
                v += max(d / sc, 0.0)
            return v

        def f(u):
            u = np.clip(u, 0, 1)
            val = sign * g.predict(u[None], False)[0] / scale
            v = viol(u)
            return val + 1e2 * v + 1e4 * v * v

        U = rng.random((n_starts, len(self.keys)))
        vals = np.array([f(u) for u in U])
        best = None
        for u in U[np.argsort(vals)[:8]]:
            r = minimize(f, u, method="L-BFGS-B", bounds=[(0, 1)] * len(self.keys))
            if best is None or r.fun < best.fun:
                best = r
        ub = np.clip(best.x, 0, 1)
        if viol(ub) > 0:                       # fall back to the best feasible sample, if any
            feas_u = [u for u in U if viol(u) == 0]
            if feas_u:
                ub = min(feas_u, key=lambda u: sign * g.predict(u[None], False)[0])
        x = self.lo + ub * (self.hi - self.lo)
        pred = self.predict(x)
        feas = viol(ub) <= 1e-9
        return x, pred, feas

    # ------------------------------------------------------------ I/O
    def save(self, path):
        d = {"keys": self.keys, "lo": self.lo.tolist(), "hi": self.hi.tolist(), "X": self.X.tolist(),
             "Y": {o: v.tolist() for o, v in self.Y.items()}, "outputs": self.outputs,
             "gps": {o: g.to_dict() for o, g in self.gps.items()}, "metrics": self.metrics,
             "base_project": self.base_project, "fidelity": self.fidelity}
        with open(path, "w") as f:
            json.dump(d, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = json.load(f)
        ranges = {k: (lo, hi) for k, lo, hi in zip(d["keys"], d["lo"], d["hi"])}
        s = cls(d["keys"], ranges, d["X"], d["Y"], d["outputs"], d.get("base_project", ""), d.get("fidelity"))
        U = s.u(s.X)
        s.gps = {o: GP.from_dict(U, s.Y[o], gd) for o, gd in d["gps"].items()}
        s.metrics = d.get("metrics", {})
        return s

    def save_csv(self, path):
        with open(path, "w") as f:
            f.write(",".join(self.keys + self.outputs) + "\n")
            for i in range(len(self.X)):
                f.write(",".join([f"{v:.6g}" for v in self.X[i]] + [f"{self.Y[o][i]:.6g}" for o in self.outputs]) + "\n")
