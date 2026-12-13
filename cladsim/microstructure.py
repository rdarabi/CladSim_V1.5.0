"""Solidification-microstructure maps from the thermal results (post-processing).

For every cell, the values at its LAST solidification (after re-melting by later
passes) are used:
  G   thermal gradient at the solidus crossing         [K/m]
  R   solidification rate = (dT/dt)/G                   [m/s]
  Tdot cooling rate at the solidus                      [K/s]

Models
------
* Primary cell / dendrite spacing:  lambda1 = A * Tdot^(-n)  [um]
  (default A = 80 um, n = 0.33: Katayama & Matsunawa, ICALEO 1984, austenitic stainless).
* Growth morphology from G/R (constitutional undercooling):
    planar        G/R >= dT0 / D_L               (dT0 = liquidus - solidus)
    cellular      r_cd * dT0/D_L <= G/R < dT0/D_L
    dendritic     G/R <  r_cd * dT0/D_L          (r_cd: calibration factor)
* Columnar-to-equiaxed transition: Hunt (1984) model in the form of
  Gaumann et al. (Acta Mater. 2001):
    dT_tip = (a R)^(1/n),
    phi = 1 - exp[-(4 pi N0 / 3) * (dT_tip / ((n+1) G))^3]
  columnar  phi < 0.0066, mixed 0.0066 <= phi < 0.49, equiaxed phi >= 0.49.
  a, n from Gaumann (2001); N0 lowered to 1e12 m^-3 (stainless clad without
  inoculants is mostly columnar/epitaxial); N0 is the main calibration knob.
* Solidification mode from WRC-1992 equivalents (Kotecki & Siewert 1992;
  Lippold & Kotecki 2005):
    Creq = Cr + Mo + 0.7 Nb,  Nieq = Ni + 35 C + 20 N + 0.25 Cu
    A < 1.25 <= AF < 1.48 <= FA < 1.95 <= F   (Creq/Nieq)
* Delta-ferrite estimate: Schoefer equation (ASTM A800):
    Creq = Cr + 1.5 Si + 1.4 Mo + Nb - 4.99
    Nieq = Ni + 30 C + 0.5 Mn + 26 (N - 0.02) + 2.77
    ferrite% = 100.3 r^2 - 170.72 r + 74.22,  r = Creq/Nieq
  (near-equilibrium estimate: the fast cooling in cladding usually gives LESS
  ferrite; FA can switch to fully austenitic at high growth rates.)
* Clad composition = (1 - D) * powder + D * substrate, D = dilution.
"""
import copy
import numpy as np

ELEMENTS = ["C", "Si", "Mn", "Cr", "Ni", "Mo", "N", "Cu", "Nb", "Fe", "Ti", "Al"]

COMPOSITIONS = {
    "AISI 316L":   {"C": 0.02, "Si": 0.60, "Mn": 1.50, "Cr": 17.0, "Ni": 12.0, "Mo": 2.50, "N": 0.08, "Cu": 0.0, "Nb": 0.0,
                    "Fe": 66.3, "Ti": 0.0, "Al": 0.0},
    "AISI 316L plate": {"C": 0.02, "Si": 0.50, "Mn": 1.40, "Cr": 16.8, "Ni": 10.2, "Mo": 2.05, "N": 0.05, "Cu": 0.3,
                        "Nb": 0.0, "Fe": 68.7, "Ti": 0.0, "Al": 0.0},
    "Inconel 625": {"C": 0.03, "Si": 0.20, "Mn": 0.20, "Cr": 21.5, "Ni": 64.0, "Mo": 9.0, "N": 0.01, "Cu": 0.0, "Nb": 3.6,
                    "Fe": 0.8, "Ti": 0.2, "Al": 0.2},
    "Inconel 718": {"C": 0.04, "Si": 0.10, "Mn": 0.10, "Cr": 19.0, "Ni": 52.5, "Mo": 3.05, "N": 0.01, "Cu": 0.0, "Nb": 5.1,
                    "Fe": 18.6, "Ti": 0.95, "Al": 0.5},
    "S355 carbon steel": {"C": 0.18, "Si": 0.40, "Mn": 1.40, "Cr": 0.10, "Ni": 0.10, "Mo": 0.02, "N": 0.008, "Cu": 0.2,
                          "Nb": 0.0, "Fe": 97.5, "Ti": 0.0, "Al": 0.03},
}

DEFAULT_MICRO = {
    "powder": None, "substrate": None,          # filled from COMPOSITIONS below
    "dilution_override": -1.0,          # <0: use the simulated dilution
    "spacing_A_um": 80.0,
    "spacing_n": 0.33,
    "D_liquid_m2_s": 3.0e-9,
    "cellular_dendritic_factor": 0.002,  # r_cd (calibrate with micrographs)
    "cet_a": 1.25e6,                    # K^n s/m   tip-undercooling law (Gaumann 2001)
    "cet_n": 3.4,
    "cet_N0_m3": 1.0e12,                # nucleation density: low, no grain refiner (calibrate)
    # nickel alloys: Nb segregation -> gamma/Laves eutectic (Scheil / Clyne-Kurz)
    "k_Nb": 0.48, "C_eutectic_Nb": 19.1, "laves_fraction_of_eutectic": 0.5, "D_s_Nb_m2_s": 1e-13,
    "fe_limit_pct": 5.0,
}
DEFAULT_MICRO["powder"] = dict(COMPOSITIONS["AISI 316L"])
DEFAULT_MICRO["substrate"] = dict(COMPOSITIONS["AISI 316L plate"])

NI_MICRO = {"Inconel 625": {"spacing_A_um": 97.0, "spacing_n": 0.36, "k_Nb": 0.50, "C_eutectic_Nb": 20.0},
            "Inconel 718": {"spacing_A_um": 97.0, "spacing_n": 0.36, "k_Nb": 0.48, "C_eutectic_Nb": 19.1,
                            "fe_limit_pct": -1.0}}


def micro_for(clad_name, sub_name=None):
    """Default microstructure parameters and compositions for a clad/substrate pair."""
    p = copy.deepcopy(DEFAULT_MICRO)
    p.update(NI_MICRO.get(clad_name, {}))
    p["powder"] = dict(COMPOSITIONS.get(clad_name, COMPOSITIONS["AISI 316L"]))
    if not sub_name or sub_name == "same as clad":
        sub_name = "AISI 316L plate" if clad_name == "AISI 316L" else clad_name
    p["substrate"] = dict(COMPOSITIONS.get(sub_name, COMPOSITIONS["AISI 316L plate"]))
    return p


def laves_fraction(C0, Tdot, lam_um, dT0, p):
    """Volume % of Laves from Nb segregation, Clyne-Kurz back-diffusion model.
    C0 wt.% Nb, Tdot K/s, lam_um primary spacing (diffusion length = lambda/2)."""
    k, CE = p["k_Nb"], p["C_eutectic_Nb"]
    C0 = np.maximum(np.asarray(C0, float), 1e-6)
    tf = dT0 / np.maximum(Tdot, 1e-6)
    L = np.maximum(lam_um, 1e-3) * 0.5e-6
    a = p["D_s_Nb_m2_s"] * tf / L ** 2
    a = np.maximum(a, 1e-12)
    om = a * (1 - np.exp(-1 / a)) - 0.5 * np.exp(-1 / (2 * a))
    b = np.clip(1 - 2 * om * k, 1e-6, None)
    ratio = np.maximum(CE / C0, 1.0)
    fs = (1 - ratio ** (b / (k - 1))) / b
    fE = np.clip(1 - fs, 0, 1)
    return 100 * p["laves_fraction_of_eutectic"] * fE

MORPH_NAMES = {0: "planar", 1: "cellular", 2: "dendritic"}
CET_NAMES = {0: "columnar", 1: "mixed", 2: "equiaxed"}
PHI_COL, PHI_EQ = 0.0066, 0.49


def default_micro():
    return copy.deepcopy(DEFAULT_MICRO)


def wrc1992(c):
    creq = c["Cr"] + c["Mo"] + 0.7 * c["Nb"]
    nieq = c["Ni"] + 35 * c["C"] + 20 * c["N"] + 0.25 * c["Cu"]
    r = creq / nieq
    mode = "A" if r < 1.25 else "AF" if r < 1.48 else "FA" if r < 1.95 else "F"
    return creq, nieq, r, mode


def schoefer_ferrite(c):
    creq = c["Cr"] + 1.5 * c["Si"] + 1.4 * c["Mo"] + c["Nb"] - 4.99
    nieq = c["Ni"] + 30 * c["C"] + 0.5 * c["Mn"] + 26 * (c["N"] - 0.02) + 2.77
    r = creq / nieq
    return float(np.clip(100.3 * r * r - 170.72 * r + 74.22, 0.0, 100.0)), r


def mix(powder, substrate, D):
    return {e: (1 - D) * float(powder.get(e, 0)) + D * float(substrate.get(e, 0)) for e in ELEMENTS}


def thresholds(p, dT0):
    planar = dT0 / p["D_liquid_m2_s"]
    return planar, p["cellular_dendritic_factor"] * planar


def equiaxed_fraction(G, R, p):
    a, n, N0 = p["cet_a"], p["cet_n"], p["cet_N0_m3"]
    dT = (a * np.maximum(R, 0)) ** (1.0 / n)
    x = dT / ((n + 1) * np.maximum(G, 1e-9))
    return 1.0 - np.exp(-(4 * np.pi * N0 / 3.0) * x ** 3)


def G_for_phi(R, phi, p):
    """Gradient at which the equiaxed fraction equals phi (CET line on the G-R map)."""
    a, n, N0 = p["cet_a"], p["cet_n"], p["cet_N0_m3"]
    dT = (a * R) ** (1.0 / n)
    return dT / (n + 1) * (4 * np.pi * N0 / (-3 * np.log(1 - phi))) ** (1.0 / 3.0)


def compute(G, R, Tdot, p, dT0, dilution=0.0, family="steel"):
    """G [K/m], R [m/s], Tdot [K/s] arrays (nan where not solidified).
    Returns (fields dict, report dict)."""
    G = np.asarray(G, float); R = np.asarray(R, float); Tdot = np.asarray(Tdot, float)
    ok = np.isfinite(G) & np.isfinite(R) & np.isfinite(Tdot) & (G > 0) & (R > 0) & (Tdot > 0)
    nan = np.full(G.shape, np.nan)
    lam = nan.copy(); lam[ok] = p["spacing_A_um"] * Tdot[ok] ** (-p["spacing_n"])
    GoR = nan.copy(); GoR[ok] = G[ok] / R[ok]
    GxR = nan.copy(); GxR[ok] = G[ok] * R[ok]
    th_pl, th_cd = thresholds(p, dT0)
    morph = nan.copy()
    morph[ok] = np.where(GoR[ok] >= th_pl, 0, np.where(GoR[ok] >= th_cd, 1, 2))
    phi = nan.copy(); phi[ok] = equiaxed_fraction(G[ok], R[ok], p)
    cet = nan.copy(); cet[ok] = np.where(phi[ok] < PHI_COL, 0, np.where(phi[ok] < PHI_EQ, 1, 2))
    fields = {"primary_spacing_um": lam, "G_over_R_Ks_per_mm2": GoR / 1e6, "GxR_K_per_s": GxR,
              "morphology_0planar_1cell_2dendr": morph, "equiaxed_fraction_phi": phi,
              "CET_0col_1mixed_2equiax": cet}
    D = p["dilution_override"] if p["dilution_override"] >= 0 else dilution
    rep = {"n_solidified_cells": int(ok.sum()), "dilution_used": round(float(D), 4), "family": family}
    if ok.any():
        n = ok.sum()
        rep["primary_spacing_um_median"] = round(float(np.median(lam[ok])), 3)
        rep["primary_spacing_um_p10_p90"] = [round(float(np.percentile(lam[ok], q)), 3) for q in (10, 90)]
        for k, nm in MORPH_NAMES.items():
            rep[f"fraction_{nm}"] = round(float((morph[ok] == k).sum()) / n, 4)
        for k, nm in CET_NAMES.items():
            rep[f"fraction_{nm}"] = round(float((cet[ok] == k).sum()) / n, 4)
    comps = {"powder": p["powder"], "substrate": p["substrate"], "clad (diluted)": mix(p["powder"], p["substrate"], D)}
    clad = comps["clad (diluted)"]
    rep["clad_chemistry"] = {e: round(v, 3) for e, v in clad.items()}
    if family == "nickel":
        lav = nan.copy()
        lav[ok] = laves_fraction(clad["Nb"], Tdot[ok], lam[ok], dT0, p)
        fields["laves_pct_as_solidified"] = lav
        rep["Fe_in_clad_pct"] = round(clad["Fe"], 2)
        rep["Fe_limit_pct"] = p["fe_limit_pct"]
        rep["Nb_in_clad_pct"] = round(clad["Nb"], 2)
        if ok.any():
            rep["laves_pct_median"] = round(float(np.median(lav[ok])), 3)
            rep["laves_pct_p10_p90"] = [round(float(np.percentile(lav[ok], q)), 3) for q in (10, 90)]
        rep["thresholds"] = {"G/R planar [K s/mm2]": round(th_pl / 1e6, 2),
                             "G/R cell-dendrite [K s/mm2]": round(th_cd / 1e6, 3)}
        return fields, rep
    rep["composition"] = {}
    for name, c in comps.items():
        c = {e: float(c.get(e, 0)) for e in ELEMENTS}
        creq, nieq, r, mode = wrc1992(c)
        fe, rs = schoefer_ferrite(c)
        rep["composition"][name] = {"WRC1992_Creq": round(creq, 2), "WRC1992_Nieq": round(nieq, 2),
                                   "Creq_Nieq": round(r, 3), "solidification_mode": mode,
                                   "ferrite_pct_Schoefer": round(fe, 1)}
    rep["thresholds"] = {"G/R planar [K s/mm2]": round(th_pl / 1e6, 2),
                         "G/R cell-dendrite [K s/mm2]": round(th_cd / 1e6, 3)}
    return fields, rep


MODE_TEXT = {"A": "fully austenitic (A): highest hot-cracking susceptibility",
             "AF": "austenite first, eutectic ferrite (AF)",
             "FA": "ferrite first, then austenite (FA): skeletal/lathy ferrite, good crack resistance",
             "F": "fully ferritic solidification (F)"}


def report_text(rep):
    L = ["SOLIDIFICATION MICROSTRUCTURE", "=" * 60]
    L.append(f"Solidified cells analysed : {rep['n_solidified_cells']:,}")
    if "primary_spacing_um_median" in rep:
        p10, p90 = rep["primary_spacing_um_p10_p90"]
        L.append(f"Primary cell/dendrite spacing : median {rep['primary_spacing_um_median']:.2f} um "
                 f"(10-90 %: {p10:.2f} - {p90:.2f} um)")
        L.append("Growth morphology : " + ", ".join(f"{nm} {rep['fraction_'+nm]*100:.1f} %" for nm in MORPH_NAMES.values()))
        L.append("Grain structure   : " + ", ".join(f"{nm} {rep['fraction_'+nm]*100:.1f} %" for nm in CET_NAMES.values()))
    t = rep["thresholds"]
    L.append(f"Thresholds: planar G/R >= {t['G/R planar [K s/mm2]']} K s/mm2, "
             f"cell/dendrite G/R = {t['G/R cell-dendrite [K s/mm2]']} K s/mm2")
    L.append("")
    L.append(f"Dilution used for clad chemistry : {rep['dilution_used']*100:.1f} %")
    if rep.get("family") == "nickel":
        fe, lim = rep["Fe_in_clad_pct"], rep["Fe_limit_pct"]
        if lim is not None and lim >= 0:
            L.append(f"Fe in clad (dilution) : {fe:.2f} %   limit {lim:g} %  ->  {'OK' if fe <= lim else 'EXCEEDS LIMIT'}")
        else:
            L.append(f"Fe in clad            : {fe:.2f} %   (no Fe limit set)")
        L.append(f"Nb in clad            : {rep['Nb_in_clad_pct']:.2f} %")
        if "laves_pct_median" in rep:
            a, b = rep["laves_pct_p10_p90"]
            L.append(f"Laves (gamma/Laves eutectic, Clyne-Kurz) : median {rep['laves_pct_median']:.2f} vol.% "
                     f"(10-90 %: {a:.2f} - {b:.2f})")
        L.append("Solidification: gamma dendrites + interdendritic Nb-rich gamma/Laves eutectic (+ NbC).")
        L.append("Laves raises solidification-cracking and liquation risk; homogenise above ~1080 C to dissolve.")
        L.append("Spacing, morphology, CET and segregation constants are literature defaults: calibrate.")
        return "\n".join(L)
    L.append(f"{'':16s}{'Creq':>7s}{'Nieq':>7s}{'Cr/Ni':>7s}{'mode':>6s}{'ferrite%':>10s}")
    for name, c in rep["composition"].items():
        L.append(f"{name:16s}{c['WRC1992_Creq']:7.2f}{c['WRC1992_Nieq']:7.2f}{c['Creq_Nieq']:7.3f}"
                 f"{c['solidification_mode']:>6s}{c['ferrite_pct_Schoefer']:10.1f}")
    m = rep["composition"]["clad (diluted)"]["solidification_mode"]
    L.append("")
    L.append(f"Clad solidification mode: {MODE_TEXT[m]}")
    L.append("Note: ferrite % is a near-equilibrium estimate (Schoefer); rapid cooling in cladding")
    L.append("usually lowers it, and FA may shift to A at high growth rates.")
    L.append("Spacing, morphology and CET constants are literature defaults: calibrate with micrographs.")
    return "\n".join(L)
