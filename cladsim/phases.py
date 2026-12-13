"""Phase evolution in the whole structure (clad, fusion zone, HAZ, base metal).

Generic model for any alloy (presets for 316L, Inconel 625, Inconel 718):
  * matrix: austenite (steels) / gamma (Ni alloys)
  * one solidification second phase that dissolves at high temperature:
      316L  delta-ferrite (as-solidified amount: Schoefer equation)
      Ni    Laves (as-solidified amount: Clyne-Kurz Nb segregation, tab 7)
    dissolution: Arrhenius t50(T) = t50_ref*exp(Q/R(1/T - 1/T_ref)), JMAK n = 1, T > T_min
  * a list of solid-state precipitates, each with a TTT C-curve
      ln t01(T) = ln t01_nose + ((T - T_nose)/W)^2 below the solvus, JMAK exponent n,
    and an amount basis:
      "second_phase": forms from the remaining second phase (e.g. sigma from delta-ferrite)
      "fixed":        max_pct at completion (e.g. gamma'', delta-Ni3Nb)
      "carbon":       carbide from max(C - C_sol, 0)/0.057 (M23C6 / M6C)
Progress variables are integrated with the additivity rule on every cell's own
T(t), reset by re-melting. A post-weld heat treatment can be applied afterwards.
Also recorded: t8/5 (cooling time 800 -> 500 C) for every cell, e.g. for the HAZ
of a carbon-steel substrate whose phase transformations are not modelled here.
"""
import copy
import re
import numpy as np

R_GAS = 8.314
K0 = 273.15

_BASE = {"substrate_initial_second_phase_pct": 0.5, "sensitization_X": 0.05,
         "pwht_enabled": False, "pwht_T_C": 850.0, "pwht_time_h": 2.0, "kinetics_T_min_C": 450.0,
         "carbon_solubility_wtpct": 0.005}

PRESET_PHASES = {
    "AISI 316L": {
        "matrix": "austenite", "second_phase": "delta-ferrite",
        "dissolution_t50_s": 30.0, "dissolution_Tref_C": 1250.0, "dissolution_Q_kJmol": 250.0,
        "dissolution_Tmin_C": 1000.0,
        "precipitates": [
            {"name": "sigma", "nose_C": 850, "t01_s": 600, "width_C": 100, "solvus_C": 1000, "n": 1.0,
             "basis": "second_phase", "amount": 0.5, "sensitizing": False},
            {"name": "M23C6", "nose_C": 800, "t01_s": 1800, "width_C": 120, "solvus_C": 950, "n": 1.0,
             "basis": "carbon", "amount": 1.0, "sensitizing": True}]},
    "Inconel 625": {
        "matrix": "gamma", "second_phase": "Laves", "substrate_initial_second_phase_pct": 0.0,
        "dissolution_t50_s": 600.0, "dissolution_Tref_C": 1150.0, "dissolution_Q_kJmol": 280.0,
        "dissolution_Tmin_C": 1000.0, "pwht_T_C": 870.0, "pwht_time_h": 1.0,
        "precipitates": [
            {"name": "gamma2prime", "nose_C": 700, "t01_s": 36000, "width_C": 100, "solvus_C": 900, "n": 1.5,
             "basis": "fixed", "amount": 10.0, "sensitizing": False},
            {"name": "delta_Ni3Nb", "nose_C": 870, "t01_s": 1800, "width_C": 80, "solvus_C": 1000, "n": 1.0,
             "basis": "fixed", "amount": 5.0, "sensitizing": False},
            {"name": "M6C_M23C6", "nose_C": 760, "t01_s": 36000, "width_C": 120, "solvus_C": 1000, "n": 1.0,
             "basis": "carbon", "amount": 1.0, "sensitizing": True}]},
    "Inconel 718": {
        "matrix": "gamma", "second_phase": "Laves", "substrate_initial_second_phase_pct": 0.0,
        "dissolution_t50_s": 900.0, "dissolution_Tref_C": 1100.0, "dissolution_Q_kJmol": 280.0,
        "dissolution_Tmin_C": 1000.0, "pwht_T_C": 720.0, "pwht_time_h": 8.0,
        "precipitates": [
            {"name": "gamma2prime", "nose_C": 760, "t01_s": 600, "width_C": 90, "solvus_C": 920, "n": 1.5,
             "basis": "fixed", "amount": 16.0, "sensitizing": False},
            {"name": "gamma_prime", "nose_C": 800, "t01_s": 1800, "width_C": 100, "solvus_C": 950, "n": 1.5,
             "basis": "fixed", "amount": 4.0, "sensitizing": False},
            {"name": "delta_Ni3Nb", "nose_C": 900, "t01_s": 3600, "width_C": 70, "solvus_C": 1010, "n": 1.0,
             "basis": "fixed", "amount": 8.0, "sensitizing": False}]},
}


def default_phases(alloy="AISI 316L"):
    p = copy.deepcopy(_BASE)
    p.update(copy.deepcopy(PRESET_PHASES.get(alloy, PRESET_PHASES["AISI 316L"])))
    return p


def pname(pr):
    return re.sub(r"[^A-Za-z0-9_]", "_", pr["name"])


def phase_field_names(p):
    return ([f"{p['matrix']}_pct", f"{p['second_phase']}_pct".replace("-", "_")] +
            [f"{pname(pr)}_pct" for pr in p["precipitates"]] + ["sensitized", "zone_0base_1HAZ_2FZ_3clad", "t85_s"])


def _jmak_step(X, k, n, dt):
    X = np.clip(X, 0.0, 1.0 - 1e-12)
    ok = k > 0
    Xn = X.copy()
    if ok.any():
        ts = (-np.log(1 - X[ok]) / k[ok]) ** (1.0 / n)
        Xn[ok] = 1 - np.exp(-k[ok] * (ts + dt) ** n)
    return Xn


def _k_ccurve(T, pr):
    Tc = T - K0
    lnt = np.log(pr["t01_s"]) + ((Tc - pr["nose_C"]) / pr["width_C"]) ** 2
    t01 = np.exp(np.minimum(lnt, 700.0))
    return np.where(Tc < pr["solvus_C"], -np.log(0.99) / t01 ** pr["n"], 0.0)


def advance(Xd, Xp, T, dt, p):
    """Xd: second-phase dissolution progress; Xp: (n_prec, N) precipitation progress."""
    t50 = p["dissolution_t50_s"] * np.exp(p["dissolution_Q_kJmol"] * 1e3 / R_GAS *
                                        (1.0 / T - 1.0 / (p["dissolution_Tref_C"] + K0)))
    kd = np.where(T - K0 >= p["dissolution_Tmin_C"], np.log(2) / t50, 0.0)
    Xd = _jmak_step(Xd, kd, 1.0, dt)
    Xp = Xp.copy()
    for i, pr in enumerate(p["precipitates"]):
        Xp[i] = _jmak_step(Xp[i], _k_ccurve(T, pr), pr["n"], dt)
    return Xd, Xp


class PhaseTracker:
    """Integrates the progress variables (and t8/5) during the thermal simulation."""

    def __init__(self, shape, p, Ts_cell):
        self.p = p
        self.Ts = Ts_cell
        self.Xd = np.zeros(shape, np.float32)
        self.Xp = np.zeros((len(p["precipitates"]),) + tuple(shape), np.float32)
        self.last_tsol = np.full(shape, np.nan, np.float32)
        self.Tmin = p["kinetics_T_min_C"] + K0
        self.Tprev = None
        self.t800 = np.full(shape, np.nan, np.float32)
        self.t85 = np.full(shape, np.nan, np.float32)
        self.t = 0.0

    def update(self, T, dt, active, t_sol):
        self.t += dt
        ch = np.isfinite(t_sol) & ~(t_sol == self.last_tsol)
        if ch.any():
            self.Xd[ch] = 0
            self.Xp[:, ch] = 0
            self.last_tsol[ch] = t_sol[ch]
        if self.Tprev is not None:
            c8 = active & (self.Tprev >= 1073.15) & (T < 1073.15)
            if c8.any():
                self.t800[c8] = self.t
            c5 = active & (self.Tprev >= 773.15) & (T < 773.15) & np.isfinite(self.t800)
            if c5.any():
                self.t85[c5] = self.t - self.t800[c5]
        self.Tprev = T.astype(np.float32)
        hot = active & (T >= self.Tmin) & (T < self.Ts)
        if not hot.any() or dt <= 0:
            return
        I = np.nonzero(hot)
        Xd, Xp = advance(self.Xd[I].astype(float), self.Xp[(slice(None),) + I].astype(float), T[I], dt, self.p)
        self.Xd[I] = Xd
        self.Xp[(slice(None),) + I] = Xp


def schoefer(c):
    creq = c["Cr"] + 1.5 * c["Si"] + 1.4 * c["Mo"] + c.get("Nb", 0) - 4.99
    nieq = c["Ni"] + 30 * c["C"] + 0.5 * c["Mn"] + 26 * (c["N"] - 0.02) + 2.77
    r = creq / nieq
    return float(np.clip(100.3 * r * r - 170.72 * r + 74.22, 0, 100))


def compute(Xd, Xp, Tpeak_C, substrate, deposited, active, p, sp0_fused, clad_comp, sub_comp, Tl_sub_C,
            substrate_modelled=True, t85=None, haz_C=600.0):
    """Phase fractions everywhere. sp0_fused: as-solidified second phase [%] (scalar or field).
    substrate_modelled=False: unmelted substrate is a different alloy family -> phases not computed."""
    Xd = np.asarray(Xd, float).copy()
    Xp = np.asarray(Xp, float).copy()
    Tpk = np.nan_to_num(np.asarray(Tpeak_C, float))
    sub = np.asarray(substrate) > 0.5
    dep = np.asarray(deposited) > 0.5
    act = np.asarray(active, bool)
    fused_sub = sub & (Tpk >= Tl_sub_C)
    fused = dep | fused_sub
    zone = np.full(Xd.shape, np.nan)
    zone[act & sub] = 0
    zone[act & sub & (Tpk >= haz_C)] = 1
    zone[act & fused_sub] = 2
    zone[act & dep] = 3
    if p.get("pwht_enabled"):
        I = np.nonzero(act)
        T = np.full(len(I[0]), p["pwht_T_C"] + K0)
        a, b = advance(Xd[I], Xp[(slice(None),) + I], T, p["pwht_time_h"] * 3600.0, p)
        Xd[I] = a
        Xp[(slice(None),) + I] = b
    sp0f = np.nan_to_num(np.broadcast_to(np.asarray(sp0_fused, float), Xd.shape), nan=0.0)
    sp0 = np.where(fused, sp0f, p["substrate_initial_second_phase_pct"])
    C = np.where(fused, clad_comp["C"], sub_comp["C"])
    sp_left = sp0 * (1 - Xd)
    total = np.zeros(Xd.shape)
    out = {}
    sens = np.zeros(Xd.shape, bool)
    for i, pr in enumerate(p["precipitates"]):
        if pr["basis"] == "second_phase":
            amt = pr["amount"] * sp_left * Xp[i]
            sp_left = sp_left * (1 - Xp[i])
        elif pr["basis"] == "carbon":
            amt = Xp[i] * np.maximum(C - p["carbon_solubility_wtpct"], 0) / 0.057 * pr["amount"]
        else:
            amt = Xp[i] * pr["amount"]
        if pr.get("sensitizing"):
            sens |= Xp[i] >= p["sensitization_X"]
        out[f"{pname(pr)}_pct"] = amt
        total += amt
    matrix = 100 - sp_left - total
    valid = act & (fused | substrate_modelled)
    nan = lambda a: np.where(valid, a, np.nan)
    sp_name = f"{p['second_phase']}_pct".replace("-", "_")
    fields = {f"{p['matrix']}_pct": nan(matrix), sp_name: nan(sp_left)}
    fields.update({k: nan(v) for k, v in out.items()})
    fields["sensitized"] = nan(sens.astype(float))
    fields["zone_0base_1HAZ_2FZ_3clad"] = zone
    if t85 is not None:
        fields["t85_s"] = np.where(act, np.asarray(t85, float), np.nan)
    rep = {"pwht": (f"{p['pwht_T_C']:.0f} C / {p['pwht_time_h']:g} h" if p.get("pwht_enabled") else "none"),
           "matrix": p["matrix"], "second_phase": p["second_phase"],
           "precipitates": [pname(pr) for pr in p["precipitates"]], "zones": {}}
    for zid, zn in ((3, "clad"), (2, "fusion zone (melted substrate)"), (1, f"HAZ (T_peak >= {haz_C:.0f} C)"),
                    (0, "base metal")):
        m = zone == zid
        if not m.any():
            continue
        z = {"cells": int(m.sum())}
        if t85 is not None:
            tt = np.asarray(t85, float)[m]
            tt = tt[np.isfinite(tt)]
            if len(tt):
                z["t85_s_median"] = round(float(np.median(tt)), 2)
        if not (valid & m).any():
            z["modelled"] = False
            rep["zones"][zn] = z
            continue
        z["modelled"] = True
        mm = valid & m
        z["matrix_pct"] = round(float(matrix[mm].mean()), 3)
        z["second_phase_pct"] = round(float(sp_left[mm].mean()), 3)
        z["second_phase_range"] = [round(float(sp_left[mm].min()), 3), round(float(sp_left[mm].max()), 3)]
        for k, v in out.items():
            z[k] = round(float(v[mm].mean()), 4)
        z["sensitized_fraction"] = round(float(sens[mm].mean()), 4)
        rep["zones"][zn] = z
    return fields, rep


def report_text(rep):
    sp = rep["second_phase"]
    precs = rep["precipitates"]
    L = ["PHASES IN THE WHOLE STRUCTURE", "=" * 86,
         f"Post-weld heat treatment: {rep['pwht']}", "",
         f"{'zone':30s}{rep['matrix']+'%':>9s}{sp+'%':>15s}{'(min-max)':>13s}" +
         "".join(f"{p[:11]+'%':>13s}" for p in precs) + f"{'sensit.':>8s}{'t8/5 s':>8s}"]
    for zn, z in rep["zones"].items():
        t85 = f"{z['t85_s_median']:8.2f}" if "t85_s_median" in z else f"{'-':>8s}"
        if not z.get("modelled", True):
            L.append(f"{zn:30s}{'different alloy: phases not modelled (use t8/5 with its CCT diagram)':>60s}{t85}")
            continue
        L.append(f"{zn:30s}{z['matrix_pct']:9.2f}{z['second_phase_pct']:15.3f}"
                 f"{z['second_phase_range'][0]:6.2f}-{z['second_phase_range'][1]:<6.2f}" +
                 "".join(f"{z[p+'_pct']:13.3f}" for p in precs) + f"{z['sensitized_fraction']*100:7.1f}%{t85}")
    L += ["", "All values in vol.% (carbides ~wt.%). t8/5 = cooling time from 800 to 500 C (median).",
          "Kinetic constants (TTT noses, dissolution) are indicative literature-based defaults: calibrate",
          "with ferritescope / EBSD / SEM / etching, especially before trusting precipitates after heat treatment.",
          "Competition between precipitates for the same solute (e.g. Nb for gamma'' and delta) is not modelled."]
    return "\n".join(L)
