"""Simulation driver: builds the model from geometry + G-code and runs it."""
import copy
import json
import math
import os
import time
import numpy as np

from .materials import Material, default_material, K0, preset, PRESETS
from .gcode import parse_gcode
from .geometry import Grid, read_stl, stl_bounds, voxelize_stl
from .thermal import ThermalModel, exposure, HAVE_NUMBA, MatSet
from .mechanics import MechModel, HAVE_AMG
from . import microstructure as micro
from . import cracking
from . import phases

VERSION = "1.5.0"

DEFAULT_CONFIG = {
    "gcode_file": "",
    "substrate": {"type": "box", "x0_mm": 0.0, "y0_mm": 0.0, "Lx_mm": 60.0, "Ly_mm": 30.0, "Lz_mm": 8.0,
                  "stl_file": "", "stl_scale_to_mm": 1.0},
    "process": {"power_mode": "fixed", "power_W": 900.0, "s_to_W": 1.0, "absorptivity": 0.45,
                "beam_radius_mm": 1.0, "bead_width_mm": 2.2, "layer_height_mm": 0.0,
                "goldak_depth_mm": 1.0, "goldak_front_mm": 1.0, "goldak_rear_mm": 2.0,
                "goldak_ff": 0.6, "laser_rule": "auto", "on_codes": "M3,M4", "off_codes": "M5",
                "feed_override": 1.0, "rapid_feed_mm_s": 100.0, "default_feed_mm_s": 10.0, "z_offset_mm": 0.0},
    "environment": {"T_ambient_C": 25.0, "T_preheat_C": 25.0, "T_powder_C": 25.0, "T_table_C": 25.0,
                    "h_conv": 20.0, "h_bottom": 150.0},
    "material": default_material(),
    "substrate_material_name": "same as clad",   # or a preset name
    "substrate_material": {},                     # full table set (filled from the preset if empty)
    "numerics": {"dx_mm": 0.5, "mech_coarsen": 2, "mech_interval_s": 0.0, "cool_to_C": 40.0,
                 "max_cool_time_s": 3600.0, "snapshot_interval_s": 0.0, "dt_safety": 0.9,
                 "enable_mechanics": True, "clamp": "bottom_fixed", "release_clamps": True,
                 "probes_mm": []},
    "output": {"folder": "results", "write_vtk": True, "vtk_series": True},
    "microstructure": micro.default_micro(),
    "cracking": cracking.default_crack(),
    "phases": phases.default_phases(),
}


def default_config():
    return copy.deepcopy(DEFAULT_CONFIG)


ALLOYS = ["AISI 316L", "Inconel 625", "Inconel 718"]
SUBSTRATES = ["same as clad", "AISI 316L", "Inconel 625", "Inconel 718", "S355 carbon steel"]


def apply_alloy(cfg, clad, substrate="same as clad"):
    """Load the material, microstructure, cracking and phase defaults of an alloy pair."""
    cfg["material"] = preset(clad)
    cfg["substrate_material_name"] = substrate
    cfg["substrate_material"] = preset(substrate) if substrate != "same as clad" else {}
    cfg["microstructure"] = micro.micro_for(clad, substrate)
    cfg["cracking"] = cracking.default_crack(clad)
    cfg["phases"] = phases.default_phases(clad)
    if substrate not in ("same as clad", clad):
        cfg["phases"]["substrate_initial_second_phase_pct"] = 0.0
    return cfg


def merge(base, upd):
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            merge(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path):
    """Load a project; relative file paths are resolved against the project folder."""
    with open(path) as f:
        cfg = merge(default_config(), json.load(f))
    base = os.path.dirname(os.path.abspath(path))
    def fix(p):
        return p if (not p or os.path.isabs(p)) else os.path.normpath(os.path.join(base, p))
    cfg["gcode_file"] = fix(cfg["gcode_file"])
    cfg["substrate"]["stl_file"] = fix(cfg["substrate"]["stl_file"])
    cfg["output"]["folder"] = fix(cfg["output"]["folder"])
    return cfg


def save_config(cfg, path):
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2)


class Cancelled(Exception):
    pass


def load_toolpath(cfg, text=None):
    pr = cfg["process"]
    if text is None:
        with open(cfg["gcode_file"], "r", errors="ignore") as f:
            text = f.read()
    return parse_gcode(text, power_mode=pr["power_mode"], fixed_power=pr["power_W"], s_to_watt=pr["s_to_W"],
                       laser_rule=pr["laser_rule"], on_codes=pr["on_codes"], off_codes=pr["off_codes"],
                       rapid_feed_mm_s=pr["rapid_feed_mm_s"], default_feed_mm_s=pr["default_feed_mm_s"],
                       feed_override=pr["feed_override"], z_offset_mm=pr["z_offset_mm"])


def substrate_bounds(cfg):
    s = cfg["substrate"]
    if s["type"] == "stl" and s["stl_file"]:
        tris = read_stl(s["stl_file"]) * s["stl_scale_to_mm"] * 1e-3
        lo, hi = stl_bounds(tris)
        return lo, hi, tris
    lo = np.array([s["x0_mm"], s["y0_mm"], -s["Lz_mm"]]) * 1e-3
    hi = lo + np.array([s["Lx_mm"], s["Ly_mm"], s["Lz_mm"]]) * 1e-3
    return lo, hi, None


class Simulation:
    def __init__(self, cfg, progress=None, log=None, cancel=None):
        self.cfg = cfg
        self.progress = progress or (lambda f, msg="": None)
        self.log = log or print
        self.cancel = cancel or (lambda: False)

    # ------------------------------------------------------------------
    def build(self):
        cfg = self.cfg
        pr, nu = cfg["process"], cfg["numerics"]
        self.mat = Material(cfg["material"])
        sname = cfg.get("substrate_material_name", "same as clad")
        if sname and sname != "same as clad":
            sd = cfg.get("substrate_material") or preset(sname)
            self.mat_sub = Material(sd)
            self.ms = MatSet([self.mat, self.mat_sub])
        else:
            self.mat_sub = self.mat
            self.ms = MatSet([self.mat])
        self.tp = load_toolpath(cfg)
        if len(self.tp.deposit_segments()) == 0:
            raise ValueError("No deposition moves found in the G-code (check the laser on/off rule).")
        lh = pr["layer_height_mm"] * 1e-3 or self.tp.layer_height() or 0.6e-3
        self.layer_h = lh
        self.bead_w = pr["bead_width_mm"] * 1e-3
        dx = nu["dx_mm"] * 1e-3
        c = int(nu["mech_coarsen"]) if nu["enable_mechanics"] else 1
        lo_s, hi_s, tris = substrate_bounds(cfg)
        dep = self.tp.deposit_segments()
        P = np.concatenate([self.tp.p0[dep], self.tp.p1[dep]])
        r = 0.5 * self.bead_w + 2 * dx
        lo = np.minimum(lo_s, P.min(0) - [r, r, 0])
        hi = np.maximum(hi_s, P.max(0) + [r, r, dx])
        lo[2] = lo_s[2]
        n = np.ceil((hi - lo) / dx - 1e-9).astype(int)
        n = (np.ceil(n / c) * c).astype(int)
        self.grid = g = Grid(lo, dx, n)
        self.log(f"Grid: {n[0]} x {n[1]} x {n[2]} = {g.ncell:,} cells, dx = {dx*1e3:.3f} mm")
        if tris is not None:
            sub = voxelize_stl(tris, g)
        else:
            sub = ((g.xc[:, None, None] >= lo_s[0]) & (g.xc[:, None, None] <= hi_s[0]) &
                   (g.yc[None, :, None] >= lo_s[1]) & (g.yc[None, :, None] <= hi_s[1]) &
                   (g.zc[None, None, :] >= lo_s[2]) & (g.zc[None, None, :] <= hi_s[2]))
        if not sub.any():
            raise ValueError("Substrate voxelisation is empty (check units / grid size).")
        self.sub = sub
        self.t_act = self._activation_map(sub)
        self.dep_mask = np.isfinite(self.t_act) & ~sub
        self.log(f"Substrate cells: {int(sub.sum()):,}; deposit cells: {int(self.dep_mask.sum()):,}; "
                 f"layer height {lh*1e3:.3f} mm; bead width {self.bead_w*1e3:.2f} mm")
        self.mid = sub.astype(np.uint8) if len(self.ms) > 1 else np.zeros(g.shape, np.uint8)
        self.log(f"Clad material: {self.mat.name};  substrate material: {self.mat_sub.name}")
        self.thermal = ThermalModel(g, self.ms, cfg["environment"], sub, self.t_act, self.mid)
        a = pr["beam_radius_mm"] * 1e-3
        ff = pr["goldak_ff"]
        self.gp = {"a": a, "b": pr["goldak_depth_mm"] * 1e-3, "cf": pr["goldak_front_mm"] * 1e-3,
                   "cr": pr["goldak_rear_mm"] * 1e-3, "ff": ff, "fr": 2.0 - ff}
        self.mech = None
        if nu["enable_mechanics"]:
            self.mech = MechModel(g, c, self.ms, sub, np.isfinite(self.t_act), clamp=nu["clamp"], log=self.log,
                                  mid_cells=self.mid)
            self.mech.crk_ranges = cracking.ranges_K(cfg["cracking"], self.mat.Ts, self.mat.Tl)
            self.log(f"Mechanical mesh: element size {self.mech.h*1e3:.2f} mm, {self.mech.nc:,} candidate elements"
                     f" (solver: {'AMG-CG' if HAVE_AMG else 'direct'})")
        self.log(f"Thermal kernel: {'numba (parallel)' if HAVE_NUMBA else 'numpy (install numba for ~10x speed)'}")
        self.phase = phases.PhaseTracker(g.shape, cfg["phases"], self.thermal.Ts_cell)
        self.log(f"Phases tracked: {cfg['phases']['matrix']}, {cfg['phases']['second_phase']}, "
                 + ", ".join(pr["name"] for pr in cfg["phases"]["precipitates"]))
        self._ph_acc = 0.0
        self._probes_setup()

    def _phase_update(self, dt, force=False):
        self._ph_acc += dt
        if force or self._ph_acc >= 0.02:
            th = self.thermal
            self.phase.update(th.T, self._ph_acc, th.active, th.t_sol)
            self._ph_acc = 0.0

    def _activation_map(self, sub):
        g, tp = self.grid, self.tp
        t_act = np.full(g.shape, np.inf)
        t_act[sub] = -np.inf
        r = 0.5 * self.bead_w
        h = self.layer_h
        ds = 0.5 * g.dx
        rr = int(math.ceil(r / g.dx)) + 1
        for s in tp.deposit_segments():
            p0, p1 = tp.p0[s], tp.p1[s]
            L = np.linalg.norm(p1 - p0)
            m = max(1, int(math.ceil(L / ds)))
            for q in range(m + 1):
                w = q / m
                p = p0 + w * (p1 - p0)
                t = tp.t0[s] + w * (tp.t1[s] - tp.t0[s])
                ci = g.index_of(p)
                i0, i1 = max(ci[0] - rr, 0), min(ci[0] + rr + 1, g.shape[0])
                j0, j1 = max(ci[1] - rr, 0), min(ci[1] + rr + 1, g.shape[1])
                ks = np.nonzero((g.zc > p[2] - h + 1e-9) & (g.zc <= p[2] + 1e-9))[0]
                if len(ks) == 0:
                    ks = np.array([min(max(int((p[2] - 0.5 * h - g.origin[2]) / g.dx), 0), g.shape[2] - 1)])
                X = g.xc[i0:i1, None] - p[0]
                Y = g.yc[None, j0:j1] - p[1]
                disk = (X ** 2 + Y ** 2) <= r ** 2
                sl = t_act[i0:i1, j0:j1, ks[0]:ks[-1] + 1]
                np.minimum(sl, np.where(disk[:, :, None], t, np.inf), out=sl)
        return t_act

    def _probes_setup(self):
        g, tp = self.grid, self.tp
        pts = [np.array(p, float) * 1e-3 for p in self.cfg["numerics"]["probes_mm"]]
        names = [f"P{i+1}" for i in range(len(pts))]
        if not pts:
            dep = tp.deposit_segments()
            z_first = min(tp.p0[dep, 2].min(), tp.p1[dep, 2].min())
            first = [s for s in dep if abs(tp.p0[s, 2] - z_first) < 1e-6]
            L = np.linalg.norm(tp.p1[first] - tp.p0[first], axis=1)
            s = first[int(np.argmax(L))]
            mid = 0.5 * (tp.p0[s] + tp.p1[s])
            ztop_sub = g.zc[np.nonzero(self.sub.any(axis=(0, 1)))[0].max()] + 0.5 * g.dx
            pts = [mid - [0, 0, 0.5 * self.layer_h],
                   np.array([mid[0], mid[1], ztop_sub - 1e-3]),
                   np.array([mid[0], mid[1], ztop_sub - 3e-3]),
                   np.array([mid[0], mid[1], g.origin[2] + 0.5 * g.dx])]
            names = ["clad L1 (mid)", "substrate -1 mm", "substrate -3 mm", "substrate bottom"]
        self.probe_names = names
        self.probe_pts = np.array(pts)
        self.probe_idx = tuple(np.array([g.index_of(p) for p in pts]).T)

    # ------------------------------------------------------------------
    def run(self):
        t_start = time.time()
        self.build()
        cfg, nu = self.cfg, self.cfg["numerics"]
        th, tp, g, mat = self.thermal, self.tp, self.grid, self.mat
        ab = self.cfg["process"]["absorptivity"]
        dep = tp.deposit_segments()
        t_dep_end = float(tp.t1[dep].max())
        vmax = max(1e-6, float(np.max(np.linalg.norm(tp.p1[dep] - tp.p0[dep], axis=1) /
                                      np.maximum(tp.t1[dep] - tp.t0[dep], 1e-12))))
        dt_ex = min(th.stable_dt(nu["dt_safety"]), 0.25 * self.gp["a"] / vmax)
        n_est = t_dep_end / dt_ex
        self.log(f"Process time {t_dep_end:.1f} s, max scan speed {vmax*1e3:.1f} mm/s, explicit dt = {dt_ex*1e3:.3f} ms "
                 f"(~{n_est:,.0f} steps)")
        mech_dt = nu["mech_interval_s"] or max(t_dep_end / 50.0, 0.25)
        snap_dt = nu["snapshot_interval_s"] or max(t_dep_end / 60.0, 0.05)
        # sorted activation list
        fin = np.isfinite(th.t_act) & ~th.active
        self._act_order = np.flatnonzero(fin)[np.argsort(th.t_act[fin], kind="stable")]
        self._act_times = th.t_act.ravel()[self._act_order]
        self._act_ptr = 0
        self.snap_t, self.snaps = [], []
        self.probe_t, self.probe_T = [], []
        self.mp = []  # t, length, width, depth, Tmax
        self.t = t = 0.0
        next_mech, next_snap = mech_dt, 0.0
        step = 0
        Ts = float(self.ms.Ts.min())
        if self.mech is not None:
            self._mech_update(0.0)
        # ---------------- phase 1: deposition ----------------
        off_dt = 0.02
        while True:
            if self.cancel():
                raise Cancelled()
            maxT = float(th.T[th.active].max())
            if t >= t_dep_end and maxT < Ts - 50.0:
                break
            p, d, Pw, on = tp.state(t)
            t_next_on = tp.next_on_time(t)
            long_off = (not on) and (t_next_on - t > 1.0) and maxT < Ts - 50.0
            if long_off:
                dt = min(off_dt, t_next_on - t if math.isfinite(t_next_on) else off_dt)
                off_dt = min(off_dt * 1.3, 1.0)
                th.time_now = t
                th.step_implicit(dt)
            else:
                off_dt = 0.02
                dt = dt_ex
                tm = t + 0.5 * dt
                p, d, Pw, on = tp.state(tm)
                self._activate(t + dt)
                th.set_source(p, d, ab * Pw, self.gp)
                th.time_now = t
                th.step_explicit(dt)
            t += dt
            step += 1
            self.t = t
            self._phase_update(dt, force=long_off)
            if step % 4 == 0 or long_off:
                self.probe_t.append(t)
                self.probe_T.append(th.T[self.probe_idx] - K0)
            if on and step % 10 == 0:
                self._melt_pool(t, p, d)
            if t >= next_snap:
                self._snapshot(t)
                next_snap += snap_dt
            if self.mech is not None and t >= next_mech:
                self._mech_update(t)
                next_mech = t + mech_dt
            if step % 200 == 0 or long_off:
                f = min(t / max(t_dep_end, 1e-9), 1.0) * 0.8
                self.progress(f, f"deposition t = {t:6.2f} / {t_dep_end:.2f} s   Tmax = {maxT-K0:7.0f} C")
        th.set_source(np.zeros(3), np.array([1.0, 0]), 0.0, self.gp)
        self._snapshot(t)
        if self.mech is not None:
            self._mech_update(t)
        self.T_end_deposition = th.T.copy()
        if th.Tpeak.max() > 3500.0:
            self.log(f"WARNING: peak temperature {th.Tpeak.max()-K0:.0f} C exceeds ~3200 C: evaporation / keyholing is "
                     "not modelled - reduce the power density or enlarge the heat source.")
        self.t_dep_end = t
        self.log(f"Deposition finished at t = {t:.2f} s ({step:,} steps, {time.time()-t_start:.0f} s wall). "
                 f"Absorbed energy {th.energy_in/1e3:.2f} kJ")
        # ---------------- phase 2: cooling ----------------
        T_cool = nu["cool_to_C"] + K0
        dt = 0.05
        t_cool0 = t
        k = 0
        while True:
            if self.cancel():
                raise Cancelled()
            maxT = float(th.T[th.active].max())
            if maxT <= T_cool or t - t_cool0 >= nu["max_cool_time_s"]:
                break
            th.time_now = t
            th.step_implicit(dt)
            self._phase_update(dt, force=True)
            t += dt
            k += 1
            self.t = t
            self.probe_t.append(t)
            self.probe_T.append(th.T[self.probe_idx] - K0)
            if k % 3 == 0:
                self._snapshot(t)
            if self.mech is not None:
                self._mech_update(t)
            dt = min(dt * 1.2, 30.0)
            fr = 1.0 - math.log(max(maxT - th.Tamb, 1.0)) / math.log(max(Ts - th.Tamb, 2.0))
            f = 0.8 + 0.18 * fr
            self.progress(max(0.8, min(f, 0.98)), f"cooling t = {t:7.1f} s   Tmax = {maxT-K0:6.1f} C")
        self._snapshot(t)
        self.t_end = t
        if self.mech is not None:
            if nu["clamp"] != "free" and nu["release_clamps"]:
                self.log("Releasing clamps (springback)...")
                self.mech.release(t)
            self.log(f"Mechanics: max |u| = {self.mech.history[-1][1]*1e3:.3f} mm")
        self.wall = time.time() - t_start
        self.summary = self._summary()
        self.micro_fields, self.micro_report = self.microstructure()
        self.summary["microstructure"] = {k: v for k, v in self.micro_report.items() if k != "thresholds"}
        self.log(micro.report_text(self.micro_report))
        self.phase_fields, self.phase_report = self.phases()
        self.summary["phases"] = self.phase_report
        self.log(phases.report_text(self.phase_report))
        self.crack_fields, self.crack_report = {}, None
        if self.mech is not None:
            self.crack_fields, self.crack_report = self.cracking()
            self.summary["cracking"] = {k: {"max_index": v["max_index"], "level": v["level"]}
                                        for k, v in self.crack_report["mechanisms"].items()}
            self.log(cracking.report_text(self.crack_report, self._mech_info()))
        self.progress(1.0, "done")
        self.log(f"Finished in {self.wall:.0f} s.")
        return self

    # ------------------------------------------------------------------
    def _activate(self, t):
        th = self.thermal
        j = int(np.searchsorted(self._act_times, t, side="right"))
        if j > self._act_ptr:
            idx = self._act_order[self._act_ptr:j]
            self._act_ptr = j
            th.activate_cells(idx)

    def _mech_update(self, t):
        th, me = self.thermal, self.mech
        if getattr(th, "_exposure_dirty", False):
            th.ne, th.nb = exposure(th.active)
            th._exposure_dirty = False
        Te, frac = me.block_reduce(th.T, th.active)
        Tpk = me.block_reduce(th.Tpeak, th.active, "max")
        Te = np.where(frac > 0, Te, th.Tamb)
        me.update(Te, Tpk, frac, t)

    def _snapshot(self, t):
        T = self.thermal.T.astype(np.float32) - np.float32(K0)
        T[~self.thermal.active] = np.nan
        self.snap_t.append(t)
        self.snaps.append(T)

    def _melt_pool(self, t, p, d):
        th, g = self.thermal, self.grid
        R = 6e-3
        lo = g.index_of(p - R); hi = g.index_of(p + R) + 1
        win = tuple(slice(lo[i], hi[i]) for i in range(3))
        m = th.T[win] >= self.mat.Tl
        if not m.any():
            self.mp.append((t, 0.0, 0.0, 0.0, float(th.T[win].max() - K0)))
            return
        I, J, Kk = np.nonzero(m)
        x = g.xc[win[0]][I] - p[0]; y = g.yc[win[1]][J] - p[1]; z = g.zc[win[2]][Kk]
        xl = x * d[0] + y * d[1]; yl = -x * d[1] + y * d[0]
        L = xl.max() - xl.min() + g.dx
        W = yl.max() - yl.min() + g.dx
        D = p[2] - (z.min() - 0.5 * g.dx)
        self.mp.append((t, L * 1e3, W * 1e3, D * 1e3, float(th.T[win].max() - K0)))

    def _summary(self):
        th, g, mat = self.thermal, self.grid, self.mat
        s = {"version": VERSION, "clad_alloy": self.mat.name, "substrate_material": self.mat_sub.name,
             "wall_time_s": round(self.wall, 1), "grid_cells": g.ncell,
             "dx_mm": g.dx * 1e3, "deposition_time_s": round(self.t_dep_end, 3), "end_time_s": round(self.t_end, 2),
             "absorbed_energy_kJ": round(th.energy_in / 1e3, 3),
             "peak_temperature_C": round(float(th.Tpeak.max() - K0), 1)}
        dep = self.dep_mask & th.active
        fused = dep & (th.Tpeak >= mat.Ts)
        s["deposited_volume_mm3"] = round(float(dep.sum()) * (g.dx * 1e3) ** 3, 2)
        s["unfused_deposit_fraction"] = round(float((dep & ~fused).sum()) / max(int(dep.sum()), 1), 4)
        melted_sub = self.sub & (th.Tpeak >= self.mat_sub.Tl)
        pen = self._penetration_map()            # continuous (sub-cell) fusion depth per column [m]
        s["max_penetration_into_substrate_mm"] = round(float(pen.max()) * 1e3, 4)
        cov = np.isfinite(th.t_act).any(axis=2) & self.dep_mask.any(axis=2)
        s["mean_penetration_under_clad_mm"] = round(float(pen[cov].mean()) * 1e3, 4) if cov.any() else 0.0
        # dilution on the mid cross-section perpendicular to the dominant scan direction
        tp = self.tp
        dd = np.abs(tp.p1[tp.deposit_segments()] - tp.p0[tp.deposit_segments()]).sum(0)
        ax = 0 if dd[0] >= dd[1] else 1
        I = np.nonzero(dep)
        if len(I[0]) == 0:          # nothing deposited (e.g. remelting / heat-source-only runs)
            I = np.nonzero(self.sub)
        mid = int(round(0.5 * (I[ax].min() + I[ax].max())))
        sl = [slice(None)] * 3
        sl[ax] = mid
        sl = tuple(sl)
        A_clad = float(fused[sl].sum())
        A_sm = float((pen[mid, :] if ax == 0 else pen[:, mid]).sum() / g.dx)   # in cell areas
        s["dilution_mid_section"] = round(A_sm / max(A_clad + A_sm, 1e-9), 5)
        if self.mp:
            mp = np.array(self.mp)
            q = mp[mp[:, 1] > 0]
            if len(q):
                s["melt_pool_mean_length_mm"] = round(float(np.median(q[:, 1])), 3)
                s["melt_pool_mean_width_mm"] = round(float(np.median(q[:, 2])), 3)
                s["melt_pool_mean_depth_mm"] = round(float(np.median(q[:, 3])), 3)
        G = th.G[np.isfinite(th.G)]
        if len(G):
            R = th.Rv[np.isfinite(th.Rv)]
            CR = th.cool[np.isfinite(th.cool)]
            s["solidification_G_median_K_per_mm"] = round(float(np.median(G)) / 1e3, 2)
            s["solidification_R_median_mm_per_s"] = round(float(np.median(R)) * 1e3, 3)
            s["cooling_rate_at_solidus_median_K_per_s"] = round(float(np.median(CR)), 1)
        if self.mech is not None:
            ef = self.mech.element_fields()
            s["max_displacement_mm"] = round(float(np.nanmax(ef["u_mag_mm"])), 4)
            s["max_uz_mm"] = round(float(np.nanmax(ef["uz_mm"])), 4)
            s["min_uz_mm"] = round(float(np.nanmin(ef["uz_mm"])), 4)
            s["max_von_Mises_MPa"] = round(float(np.nanmax(ef["von_Mises_MPa"])), 1)
            s["max_PEEQ"] = round(float(np.nanmax(ef["PEEQ"])), 5)
        return s

    # ------------------------------------------------------------------
    def save(self, folder=None):
        from . import io_vtk
        folder = folder or self.cfg["output"]["folder"]
        os.makedirs(folder, exist_ok=True)
        th, g = self.thermal, self.grid
        save_config(self.cfg, os.path.join(folder, "config_used.json"))
        with open(os.path.join(folder, "summary.json"), "w") as f:
            json.dump(self.summary, f, indent=2)
        pt = np.array(self.probe_t); pT = np.array(self.probe_T)
        hdr = "time_s," + ",".join(f"{n} @({p[0]*1e3:.2f} {p[1]*1e3:.2f} {p[2]*1e3:.2f} mm) T_C"
                                   for n, p in zip(self.probe_names, self.probe_pts))
        np.savetxt(os.path.join(folder, "probe_temperatures.csv"), np.column_stack([pt, pT]), delimiter=",",
                   header=hdr, comments="", fmt="%.6g")
        if self.mp:
            np.savetxt(os.path.join(folder, "melt_pool.csv"), np.array(self.mp), delimiter=",",
                       header="time_s,length_mm,width_mm,depth_mm,Tmax_window_C", comments="", fmt="%.5g")
        fields = self.thermal_fields()
        np.savez_compressed(os.path.join(folder, "results.npz"), grid=json.dumps(g.to_dict()),
                            snap_t=np.array(self.snap_t), snaps=np.array(self.snaps, np.float32),
                            probe_t=pt, probe_T=pT, probe_names=np.array(self.probe_names),
                            melt_pool=np.array(self.mp), summary=json.dumps(self.summary),
                            probe_pts=self.probe_pts,
                            mgrid=json.dumps({"origin": g.origin.tolist(), "dx": self.mech.h,
                                              "shape": list(self.mech.eshape)} if self.mech is not None else {}),
                            **{k: v.astype(np.float32) for k, v in fields.items()},
                            **({"mech_" + k: v.astype(np.float32) for k, v in self.mech_fields_all().items()}
                               if self.mech is not None else {}),
                            **({"mech_history": np.array(self.mech.history)} if self.mech is not None else {}))
        # solidification data for phase-field / microstructure models
        m = np.isfinite(th.G) & th.active
        I = np.nonzero(m)
        with open(os.path.join(folder, "solidification_GR.csv"), "w") as f:
            f.write("x_mm,y_mm,z_mm,t_solid_s,G_K_per_m,R_m_per_s,cooling_rate_K_per_s,GxR_K_per_s,"
                    "G_over_R_Ks_per_m2,primary_spacing_um,morphology,equiaxed_fraction,grain_structure\n")
            mf = self.micro_fields
            for i, j, k in zip(*I):
                G, R, cr = th.G[i, j, k], th.Rv[i, j, k], th.cool[i, j, k]
                mo, ce = mf["morphology_0planar_1cell_2dendr"][i, j, k], mf["CET_0col_1mixed_2equiax"][i, j, k]
                f.write(f"{g.xc[i]*1e3:.3f},{g.yc[j]*1e3:.3f},{g.zc[k]*1e3:.3f},{th.t_sol[i,j,k]:.4f},"
                        f"{G:.5g},{R:.5g},{cr:.5g},{G*R:.5g},{G/max(R,1e-12):.5g},"
                        f"{mf['primary_spacing_um'][i,j,k]:.4g},"
                        f"{micro.MORPH_NAMES.get(int(mo), '') if np.isfinite(mo) else ''},"
                        f"{mf['equiaxed_fraction_phi'][i,j,k]:.4g},"
                        f"{micro.CET_NAMES.get(int(ce), '') if np.isfinite(ce) else ''}\n")
        with open(os.path.join(folder, "microstructure_report.txt"), "w") as f:
            f.write(micro.report_text(self.micro_report) + "\n")
        with open(os.path.join(folder, "phases_report.txt"), "w") as f:
            f.write(phases.report_text(self.phase_report) + "\n")
        if self.crack_report is not None:
            with open(os.path.join(folder, "cracking_report.txt"), "w") as f:
                f.write(cracking.report_text(self.crack_report, self._mech_info()) + "\n")
        if self.cfg["output"]["write_vtk"]:
            io_vtk.write_image(os.path.join(folder, "thermal_final.vtk"), g, fields)
            if self.cfg["output"]["vtk_series"]:
                d = os.path.join(folder, "thermal_series")
                os.makedirs(d, exist_ok=True)
                for n, (t, T) in enumerate(zip(self.snap_t, self.snaps)):
                    io_vtk.write_image(os.path.join(d, f"T_{n:04d}.vtk"), g, {"T_C": T}, title=f"t={t:.4f}s")
                with open(os.path.join(d, "times.csv"), "w") as f:
                    f.write("index,time_s\n" + "".join(f"{n},{t:.5f}\n" for n, t in enumerate(self.snap_t)))
            if self.mech is not None:
                io_vtk.write_mech(os.path.join(folder, "mechanics_final.vtk"), self.mech, extra=self.crack_fields)
        self.log(f"Results written to {os.path.abspath(folder)}")
        return folder

    def clad_compositions(self):
        p = self.cfg["microstructure"]
        D = self.micro_report["dilution_used"]
        return micro.mix(p["powder"], p["substrate"], D), {e: float(p["substrate"].get(e, 0)) for e in micro.ELEMENTS}

    def phases(self, params=None):
        th = self.thermal
        cc, sc = self.clad_compositions()
        p = params or self.cfg["phases"]
        if self.mat.family == "nickel":
            sp0 = self.micro_fields.get("laves_pct_as_solidified", 0.0)
        else:
            sp0 = phases.schoefer(cc)
        return phases.compute(self.phase.Xd, self.phase.Xp, th.Tpeak - K0, self.sub, self.dep_mask, th.active, p,
                              sp0, cc, sc, self.mat_sub.Tl - K0,
                              substrate_modelled=(self.mat_sub.family == self.mat.family),
                              t85=self.phase.t85)

    def _penetration_map(self):
        """Depth of the fusion boundary (T_peak = liquidus) below the original substrate top,
        per (x, y) column, with linear interpolation between cell centres (sub-cell, smooth)."""
        th, g = self.thermal, self.grid
        Tl = self.mat_sub.Tl
        nx, ny, nz = g.shape
        has = self.sub.any(axis=2)
        ktop = np.where(has, nz - 1 - np.argmax(self.sub[:, :, ::-1], axis=2), -1)
        Tpk = th.Tpeak
        I, J = np.nonzero(has)
        kt = ktop[I, J]
        z_top = g.zc[kt] + 0.5 * g.dx
        T0 = Tpk[I, J, kt]
        above = np.minimum(kt + 1, nz - 1)
        Ta = np.where((kt + 1 < nz) & th.active[I, J, above], Tpk[I, J, above], np.nan)
        T1 = np.where(kt - 1 >= 0, Tpk[I, J, np.maximum(kt - 1, 0)], T0)
        Tsurf = np.where(np.isfinite(Ta), 0.5 * (Ta + T0), T0 + 0.5 * (T0 - T1))
        depth = np.zeros(len(I))
        prevT, prevz = Tsurf, z_top
        done = Tsurf < Tl
        for m in range(0, nz):
            k = kt - m
            valid = (k >= 0) & ~done
            if not valid.any():
                break
            kk = np.maximum(k, 0)
            Tm = np.where(valid, Tpk[I, J, kk], -np.inf)
            zm = g.zc[kk]
            cross = valid & (Tm < Tl) & (prevT >= Tl)
            w = np.where(cross, (prevT - Tl) / np.maximum(prevT - Tm, 1e-9), 0.0)
            zc = prevz + w * (zm - prevz)
            depth = np.where(cross, z_top - zc, depth)
            depth = np.where(valid & ~cross & (Tm >= Tl), z_top - zm, depth)
            done |= cross
            prevT = np.where(valid, Tm, prevT)
            prevz = np.where(valid, zm, prevz)
        pen = np.zeros((nx, ny))
        pen[I, J] = np.maximum(depth, 0.0)
        return pen

    def mgrid(self):
        return {"origin": self.grid.origin.tolist(), "dx": self.mech.h, "shape": list(self.mech.eshape)}

    def _mech_info(self):
        n = len(self.mech.history)
        return f"Mechanical increments: {n} (interval setting: {self.cfg['numerics']['mech_interval_s'] or 'auto'} s)"

    def cracking(self, params=None):
        p = params or self.cfg["cracking"]
        mode = (self.micro_report.get("composition", {}).get("clad (diluted)", {}).get("solidification_mode", "AF"))
        sy = float(self.mat.sy(self.thermal.Tamb)) / 1e6
        return cracking.compute(self.mech.element_fields(), p, mode, sy, self.mgrid(), family=self.mat.family)

    def mech_fields_all(self):
        f = self.mech.element_fields()
        f.update(self.crack_fields or {})
        return f

    def microstructure(self, params=None):
        th = self.thermal
        p = params or self.cfg["microstructure"]
        return micro.compute(th.G, th.Rv, th.cool, p, self.mat.Tl - self.mat.Ts,
                             self.summary.get("dilution_mid_section", 0.0), family=self.mat.family)

    def thermal_fields(self):
        th = self.thermal
        A = th.active
        f = {"T_final_C": np.where(A, th.T - K0, np.nan),
             "T_end_deposition_C": np.where(A, self.T_end_deposition - K0, np.nan),
             "T_peak_C": np.where(A, th.Tpeak - K0, np.nan),
             "G_K_per_mm": th.G / 1e3, "R_mm_per_s": th.Rv * 1e3, "cooling_rate_K_per_s": th.cool,
             "t_solid_s": th.t_sol, "deposited": self.dep_mask.astype(float), "substrate": self.sub.astype(float),
             "activation_time_s": np.where(np.isfinite(th.t_act) & (th.t_act > -1), th.t_act, np.nan)}
        f.update(getattr(self, "micro_fields", {}))
        f.update(getattr(self, "phase_fields", {}))
        if hasattr(self, "phase"):
            f["phase_Xd"] = self.phase.Xd.astype(float)
            for i in range(self.phase.Xp.shape[0]):
                f[f"phase_Xp{i}"] = self.phase.Xp[i].astype(float)
            f["phase_t85"] = self.phase.t85.astype(float)
        return f
