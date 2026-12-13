"""Process-induced cracking risk (post-processing of the thermo-mechanical history).

Raw quantities are accumulated per mechanical element during the run
(mechanics.MechModel._accumulate_cracking):
  eps_BTR   tensile mechanical strain (max principal of total - free thermal
            contraction) accumulated while cooling through the brittle
            temperature range (BTR)                         -> solidification cracking
  rate_BTR  max strain rate per kelvin in the BTR (Prokhorov-type measure)
  PEEQ_DDC  equivalent plastic strain accumulated in the ductility-dip range
                                                           -> ductility-dip cracking
  eps_LIQ   tensile mechanical strain while cooling through the liquation range of
            material that was only partially melted (T_peak < liquidus)
                                                           -> HAZ liquation cracking
  s1        final max principal residual stress            -> residual-stress index (s1/UTS)

Risk index = accumulated quantity / critical value  (<0.5 low, 0.5-1 moderate, >1 high).
The reported level uses the 99th percentile of the index over the elements where the
mechanism is active (robust against single-element peaks); the maximum is also given.
Absolute strains depend on the mechanical mesh and update interval: compare cases at
the same numerical settings and calibrate the critical values with trial clads.
The critical values and temperature ranges are indicative defaults for austenitic
stainless steels: hot-cracking resistance depends strongly on the solidification
mode (FA >> AF > A). Calibrate them with Varestraint / PVR / trial-clad results.
"""
import copy
import numpy as np

DEFAULT_CRACK = {
    "btr_low_C": 1285.0, "btr_high_C": 1435.0,      # brittle temperature range
    "ddc_low_C": 600.0, "ddc_high_C": 1050.0,       # ductility-dip range (~0.5-0.8 Ts)
    "liq_range_C": 80.0,                            # liquation range below the solidus
    "crit_hot_A_pct": 1.0, "crit_hot_AF_pct": 1.5, "crit_hot_FA_pct": 3.0, "crit_hot_F_pct": 2.0,
    "crit_ddc_pct": 10.0,
    "crit_liq_pct": 1.0,
    "uts_MPa": 560.0,                               # room-temperature UTS of the clad
    "mode_override": "",                            # "", "A", "AF", "FA", "F"
}

INDEX_FIELDS = ["hot_cracking_index", "ddc_index", "liquation_index", "residual_stress_index", "max_crack_risk_index"]
MECHS = [("hot_cracking_index", "Solidification (hot) cracking"), ("ddc_index", "Ductility-dip cracking"),
         ("liquation_index", "HAZ liquation cracking"), ("residual_stress_index", "Residual stress (s1 / UTS)")]


NI_CRACK = {
    "Inconel 625": {"btr_low_C": 1150.0, "btr_high_C": 1340.0, "crit_hot_Ni_pct": 0.5, "ddc_low_C": 650.0,
                    "ddc_high_C": 1000.0, "crit_ddc_pct": 8.0, "liq_range_C": 120.0, "crit_liq_pct": 0.5,
                    "uts_MPa": 880.0},
    "Inconel 718": {"btr_low_C": 1150.0, "btr_high_C": 1320.0, "crit_hot_Ni_pct": 0.4, "ddc_low_C": 650.0,
                    "ddc_high_C": 1000.0, "crit_ddc_pct": 8.0, "liq_range_C": 150.0, "crit_liq_pct": 0.4,
                    "uts_MPa": 950.0},
}


def default_crack(alloy="AISI 316L"):
    p = copy.deepcopy(DEFAULT_CRACK)
    p["crit_hot_Ni_pct"] = 0.5
    p.update(NI_CRACK.get(alloy, {}))
    return p


def ranges_K(p, T_solidus_K, T_liquidus_K):
    return {"btr": (p["btr_low_C"] + 273.15, p["btr_high_C"] + 273.15),
            "ddc": (p["ddc_low_C"] + 273.15, p["ddc_high_C"] + 273.15),
            "liq": (T_solidus_K - p["liq_range_C"], T_solidus_K),
            "liq_w": p["liq_range_C"],
            "Tl": T_liquidus_K}


def compute(mech, p, mode, sy_rt_MPa, mgrid=None, family="steel"):
    """mech: dict of element fields (from MechModel.element_fields or results.npz)."""
    if "eps_BTR_pct" not in mech:
        raise KeyError("These results contain no cracking data: re-run the simulation with this version.")
    if family == "nickel":
        mode = "Ni (gamma + Laves)"
        crit_hot = p.get("crit_hot_Ni_pct", 0.5)
    else:
        mode = (p.get("mode_override") or mode or "AF").upper()
        crit_hot = p.get(f"crit_hot_{mode}_pct", p["crit_hot_AF_pct"])
    f = {"hot_cracking_index": np.asarray(mech["eps_BTR_pct"], float) / crit_hot,
         "ddc_index": np.asarray(mech["PEEQ_DDC_pct"], float) / p["crit_ddc_pct"],
         "liquation_index": np.asarray(mech["eps_LIQ_pct"], float) / p["crit_liq_pct"],
         "residual_stress_index": np.maximum(np.asarray(mech["s1_max_principal_MPa"], float), 0) / p["uts_MPa"]}
    f["max_crack_risk_index"] = np.fmax(np.fmax(f["hot_cracking_index"], f["ddc_index"]), f["liquation_index"])
    act = np.isfinite(f["hot_cracking_index"])
    rep = {"solidification_mode_used": mode, "critical_strain_hot_pct": crit_hot,
           "n_elements": int(act.sum()), "mechanisms": {}}
    for key, name in MECHS:
        v = f[key][act]
        if len(v) == 0:
            continue
        i = int(np.nanargmax(np.where(act, f[key], -np.inf)))
        loc = np.unravel_index(i, f[key].shape)
        vp = v[v > 0]
        p99 = float(np.percentile(vp, 99)) if len(vp) else 0.0
        entry = {"max_index": round(float(np.nanmax(v)), 3), "p99_index": round(p99, 3),
                 "fraction_moderate": round(float(((v >= 0.5) & (v < 1)).sum()) / len(v), 4),
                 "fraction_high": round(float((v >= 1).sum()) / len(v), 4)}
        if mgrid:
            o, h = np.array(mgrid["origin"]) * 1e3, mgrid["dx"] * 1e3
            entry["location_of_max_mm"] = [round(float(o[k] + (loc[k] + 0.5) * h), 2) for k in range(3)]
        entry["level"] = "HIGH" if p99 >= 1 else "moderate" if p99 >= 0.5 else "low"
        rep["mechanisms"][name] = entry
    return f, rep


def report_text(rep, mech_info=""):
    L = ["PROCESS CRACKING RISK", "=" * 66,
         f"Solidification mode used: {rep['solidification_mode_used']}   "
         f"critical BTR strain: {rep['critical_strain_hot_pct']} %",
         f"Elements analysed: {rep['n_elements']:,}", "",
         f"{'mechanism':31s}{'p99':>7s}{'max':>7s}{'level':>10s}{'%>0.5':>8s}{'%>1':>7s}"]
    for name, e in rep["mechanisms"].items():
        L.append(f"{name:31s}{e['p99_index']:7.2f}{e['max_index']:7.2f}{e['level']:>10s}"
                 f"{(e['fraction_moderate']+e['fraction_high'])*100:8.1f}{e['fraction_high']*100:7.1f}")
        if "location_of_max_mm" in e:
            L.append(f"{'':34s}  max at x,y,z = {e['location_of_max_mm']} mm")
    L += ["", "Index = accumulated strain / critical value (<0.5 low, 0.5-1 moderate, >1 high);",
          "level from the 99th percentile (p99) of the active elements.",
          "Residual-stress index = max principal residual stress / UTS.",
          "UNCALIBRATED DEFAULTS: absolute strains depend on mesh size and mechanical update",
          "interval. Use the indices to compare process variants at identical numerical",
          "settings, and calibrate the critical values with one cracked and one crack-free",
          "trial clad (or Varestraint/PVR data) before reading them as absolute predictions."]
    if mech_info:
        L.append(mech_info)
    return "\n".join(L)
