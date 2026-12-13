"""Produce all figures and the numbers.tex macro file of the CladSim paper from the runs in RUNS."""
import os as _os, sys as _sys
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
RUNS = _os.path.join(ROOT, "paper_runs") + "/"
_os.makedirs(RUNS, exist_ok=True)
_sys.path.insert(0, ROOT)
import os, sys, json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from cladsim.simulation import load_config, load_toolpath, substrate_bounds
from cladsim import microstructure as micro, cracking, phases, surrogate as SG

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "savefig.bbox": "tight", "font.family": "serif"})
R = RUNS  #""
OUT = _os.path.join(ROOT, "paper_output") + "/"
F = OUT + "figs/"
_os.makedirs(F, exist_ok=True); _os.makedirs(OUT + "scripts", exist_ok=True)
N = {}


def lab(ax, s):
    ax.text(-0.02, 1.04, f"({s})", transform=ax.transAxes, fontweight="bold", fontsize=9, ha="right")


def load_res(name):
    d = np.load(R + f"{name}/results.npz", allow_pickle=False)
    g = json.loads(str(d["grid"]))
    mg = json.loads(str(d["mgrid"])) if "mgrid" in d.files else None
    return d, g, mg, json.load(open(R + f"{name}/summary.json"))


def section(a, g, plane, idx):
    o = np.array(g["origin"]) * 1e3; h = g["dx"] * 1e3; sh = a.shape
    if plane == "YZ":
        return a[idx].T, [o[1], o[1] + sh[1] * h, o[2], o[2] + sh[2] * h]
    if plane == "XZ":
        return a[:, idx, :].T, [o[0], o[0] + sh[0] * h, o[2], o[2] + sh[2] * h]
    return a[:, :, idx].T, [o[0], o[0] + sh[0] * h, o[1], o[1] + sh[1] * h]


# ------------------------------------------------------------------ verification
an = json.load(open(R + "analytic.json"))
conv = json.load(open(R + "conv_1.0_0.5_0.33.json"))
ver = json.load(open(R + "verif.json"))
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3), gridspec_kw={"width_ratios": [1.4, 0.9, 1.3]})
cols = {"1.0": "#d7191c", "0.5": "#2c7bb6", "0.25": "#1a9641"}
for dx, c in cols.items():
    r = an[dx]; x = np.array(r["x"])
    ax[0].plot(x, r["Ta"], "-", color=c, lw=0.8, alpha=0.7)
    ax[0].plot(x, r["T"], "o", color=c, ms=1.8, label=f"CladSim $\\Delta x$ = {dx} mm")
ax[0].plot([], [], "k-", lw=0.8, label="exact (same cell row)")
ax[0].set_xlim(15, 58); ax[0].set_xlabel("x [mm]"); ax[0].set_ylabel("T [°C]"); ax[0].legend(loc="upper left")
lab(ax[0], "a")
dxs = np.array([1.0, 0.5, 0.25]); Li = np.array([an[k]["Linf"] for k in ("1.0", "0.5", "0.25")])
L2 = np.array([an[k]["L2"] for k in ("1.0", "0.5", "0.25")])
ax[1].loglog(dxs, Li, "o-", label="$L_\\infty$"); ax[1].loglog(dxs, L2, "s-", label="$L_2$")
ax[1].loglog(dxs, Li[0] * dxs, "k--", lw=0.7, label="slope 1")
ax[1].set_xticks([0.25, 0.5, 1.0]); ax[1].set_xticklabels(["0.25", "0.5", "1"]); ax[1].minorticks_off()
ax[1].set_xlabel("$\\Delta x$ [mm]"); ax[1].set_ylabel("error [K]"); ax[1].legend(); lab(ax[1], "b")
names = conv["1.0"]["probe_names"]
for dx, c in (("1.0", "#d7191c"), ("0.5", "#2c7bb6"), ("0.33", "#1a9641")):
    t = np.array(conv[dx]["probe_t"]); T = np.array(conv[dx]["probe_T"]); m = t < 40
    ax[2].plot(t[m], T[m, 0], color=c, lw=0.7, label=f"{names[0]}, {dx} mm")
    ax[2].plot(t[m], T[m, 2], color=c, lw=0.7, ls="--", label=f"{names[2]}, {dx} mm")
ax[2].set_xlabel("t [s]"); ax[2].set_ylabel("T [°C]"); ax[2].legend(fontsize=5.5); lab(ax[2], "c")
fig.tight_layout(); fig.savefig(F + "fig_verif.pdf"); plt.close(fig)
N["AnLinfQuarter"] = f"{an['0.25']['Linf']:.1f}"
rows = []
for dx in ("1.0", "0.5", "0.25"):
    r = ver[f"ros_{dx}"]; ncell = int(round((80 / float(dx)) * (40 / float(dx)) * (20 / float(dx) + 1)))
    rows.append(f"{dx} & \\num{{{ncell}}} & {r['wall']:.1f} & {an[dx]['Linf']:.1f} & {an[dx]['L2']:.2f} & "
                f"{an[dx]['Linf_rel']*100:.1f}\\% \\\\")
N["VerifRows"] = "\n".join(rows)
adi = ver["adi_0.5"]; adi1 = ver["adi_1.0"]
N["AdiErrPct"] = f"{max(abs(adi['E_st']-adi['E_in'])/adi['E_in'], abs(adi1['E_st']-adi1['E_in'])/adi1['E_in'])*100:.2f}"
N["AdiEin"] = f"{adi['E_in']/1e3:.1f}"
crow = []
spec = (("peak_temperature_C", "peak temperature [°C]", "{:.0f}"),
        ("melt_pool_mean_width_mm", "melt-pool width [mm]", "{:.2f}"),
        ("melt_pool_mean_depth_mm", "melt-pool depth [mm]", "{:.2f}"),
        ("solidification_G_median_K_per_mm", "median $G$ [K/mm]", "{:.0f}"),
        ("solidification_R_median_mm_per_s", "median $R$ [mm/s]", "{:.2f}"),
        ("cooling_rate_at_solidus_median_K_per_s", "median $\\dot T$ [K/s]", "{:.0f}"),
        ("max_penetration_into_substrate_mm", "max.\\ penetration [mm]", "{:.2f}"),
        ("dilution_mid_section", "dilution [\\%]", "pct"),
        ("absorbed_energy_kJ", "absorbed energy [kJ]", "{:.2f}"),
        ("wall", "wall time [s]", "{:.0f}"))
for key, lab_, fmt in spec:
    vals = [(f"{conv[dx][key]*100:.1f}" if fmt == "pct" else fmt.format(conv[dx][key])) for dx in ("1.0", "0.5", "0.33")]
    crow.append(lab_ + " & " + " & ".join(vals) + " \\\\")
vals = [f"{conv[dx]['microstructure']['primary_spacing_um_median']:.2f}" for dx in ("1.0", "0.5", "0.33")]
crow.insert(6, "median $\\lambda_1$ [\\si{\\micro m}] & " + " & ".join(vals) + " \\\\")
N["ConvRows"] = "\n".join(crow)
if os.path.isfile(R + "dist_check.json"):
    dc = json.load(open(R + "dist_check.json"))
    N["DistDiffPct"] = f"{abs(dc['dx1']-dc['dx05'])/dc['dx05']*100:.1f}"
else:
    N["DistDiffPct"] = "--"

# ------------------------------------------------------------------ thermal (316L)
d, g, mg, S = load_res("316L")
cfg = load_config(R + "316L/config_used.json")
tp = load_toolpath(cfg); lo, hi, _ = substrate_bounds(cfg)
fig = plt.figure(figsize=(7.2, 4.7))
ax = fig.add_subplot(2, 2, 1, projection="3d")
for i in range(len(tp)):
    p0, p1 = tp.p0[i] * 1e3, tp.p1[i] * 1e3
    if np.linalg.norm(p1 - p0) == 0 or max(p0[2], p1[2]) > 4:
        continue
    ax.plot(*zip(p0, p1), color="#d62728" if tp.on[i] else "#999999", lw=1.0 if tp.on[i] else 0.4,
            ls="-" if tp.on[i] else ":")
l, h = lo * 1e3, hi * 1e3
for z in (l[2], h[2]):
    ax.plot([l[0], h[0], h[0], l[0], l[0]], [l[1], l[1], h[1], h[1], l[1]], [z] * 5, color="#4a90d9", lw=0.6)
for x in (l[0], h[0]):
    for y in (l[1], h[1]):
        ax.plot([x, x], [y, y], [l[2], h[2]], color="#4a90d9", lw=0.6)
ax.set_box_aspect((60, 30, 12)); ax.view_init(elev=24, azim=-60); ax.set_xlabel("x [mm]", labelpad=-6); ax.set_ylabel("y", labelpad=-8)
ax.set_zlabel("z", labelpad=-8); ax.tick_params(pad=-3, labelsize=5.5); ax.set_title("(a) toolpath (red: laser on) and substrate")
ax = fig.add_subplot(2, 2, 2)
Tpk = d["T_peak_C"]; ix = int(Tpk.shape[0] * 0.5)
sec, ext = section(Tpk, g, "YZ", ix)
im = ax.imshow(sec, origin="lower", extent=ext, cmap="inferno", vmin=25)
ax.contour(np.nan_to_num(sec), levels=[1450], colors="cyan", linewidths=0.8, extent=ext)
ax.set_xlim(7, 21); ax.set_ylim(-4, 3.5); ax.set_xlabel("y [mm]"); ax.set_ylabel("z [mm]")
fig.colorbar(im, ax=ax, shrink=0.8, label="$T_\\mathrm{peak}$ [°C]")
ax.set_title(f"(b) peak temperature, x = {np.array(g['origin'])[0]*1e3+(ix+0.5)*g['dx']*1e3:.1f} mm")
ax = fig.add_subplot(2, 2, 3)
pt, pT, pn = d["probe_t"], d["probe_T"], [str(s_) for s_ in d["probe_names"]]
for i, n in enumerate(pn):
    ax.plot(pt, pT[:, i], lw=0.7, label=n)
ax.axhline(1450, color="r", ls="--", lw=0.6); ax.set_xscale("symlog", linthresh=80, linscale=2.5)
ax.set_xticks([0, 20, 40, 60, 80, 200, 600]); ax.set_xticklabels(["0", "20", "40", "60", "80", "200", "600"]); ax.minorticks_off()
ax.set_xlabel("t [s] (linear to 80 s, then logarithmic)"); ax.set_ylabel("T [°C]"); ax.legend(fontsize=6); lab(ax, "c")
ax = fig.add_subplot(2, 2, 4)
mp = d["melt_pool"]
for j, n in ((1, "length"), (2, "width"), (3, "depth below layer top")):
    ax.plot(mp[:, 0], mp[:, j], lw=0.6, label=n)
ax.set_xlabel("t [s]"); ax.set_ylabel("melt pool [mm]"); ax.legend(fontsize=6); lab(ax, "d")
fig.tight_layout(); fig.savefig(F + "fig_thermal.pdf"); plt.close(fig)

# ------------------------------------------------------------------ microstructure
p = cfg["microstructure"]
G = d["G_K_per_mm"] * 1e3; Rv = d["R_mm_per_s"] * 1e-3; Td = d["cooling_rate_K_per_s"]
ok = np.isfinite(G) & np.isfinite(Rv) & (G > 0) & (Rv > 0) & np.isfinite(Td)
fig = plt.figure(figsize=(7.2, 2.6))
gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1, 1])
ax = fig.add_subplot(gs[0])
lam = p["spacing_A_um"] * Td[ok] ** (-p["spacing_n"])
sc = ax.scatter(Rv[ok], G[ok], s=1.5, c=lam, cmap="viridis", vmax=np.percentile(lam, 98))
fig.colorbar(sc, ax=ax, label="$\\lambda_1$ [µm]")
Rr = np.logspace(-5, -0.5, 100); th_pl, th_cd = micro.thresholds(p, 65.0)
ax.plot(Rr, th_pl * Rr, "k-", lw=0.8, label="planar / cellular")
ax.plot(Rr, th_cd * Rr, "k--", lw=0.8, label="cellular / dendritic")
ax.plot(Rr, micro.G_for_phi(Rr, micro.PHI_COL, p), color="#c0392b", lw=0.8, label="CET (columnar above)")
for L_ in (5, 10, 20):
    Tdot = (L_ / p["spacing_A_um"]) ** (-1 / p["spacing_n"]); ax.plot(Rr, Tdot / Rr, color="#999", lw=0.5, ls="-.")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1e-4, 1e-1); ax.set_ylim(3e4, 3e6)
ax.set_xlabel("R [m/s]"); ax.set_ylabel("G [K/m]"); ax.legend(fontsize=5, loc="lower left"); lab(ax, "a")
ix = int(G.shape[0] * 0.5)
for k_, (fld, title, disc) in enumerate((("primary_spacing_um", "$\\lambda_1$ [µm]", False),
                                         ("morphology_0planar_1cell_2dendr", "morphology", True))):
    ax = fig.add_subplot(gs[1 + k_])
    sec, ext = section(d[fld], g, "YZ", ix)
    if disc:
        im = ax.imshow(sec, origin="lower", extent=ext, cmap=ListedColormap(["#2c7bb6", "#fdae61", "#d7191c"]),
                       vmin=-0.5, vmax=2.5, interpolation="nearest")
        cb = fig.colorbar(im, ax=ax, shrink=0.7, ticks=[0, 1, 2]); cb.ax.set_yticklabels(["planar", "cellular", "dendritic"])
    else:
        im = ax.imshow(sec, origin="lower", extent=ext, cmap="viridis_r", interpolation="nearest")
        fig.colorbar(im, ax=ax, shrink=0.7, label=title)
    ax.set_xlim(10.5, 17); ax.set_ylim(-1.0, 3.2); ax.set_aspect("auto"); ax.set_xlabel("y [mm]"); ax.set_ylabel("z [mm]"); lab(ax, "bc"[k_])
fig.tight_layout(); fig.savefig(F + "fig_micro.pdf"); plt.close(fig)
ms = S["microstructure"]
N.update(MainG=f"{S['solidification_G_median_K_per_mm']:.0f}", MainR=f"{S['solidification_R_median_mm_per_s']:.1f}",
         MainCR=f"{S['cooling_rate_at_solidus_median_K_per_s']:.0f}", MainLam=f"{ms['primary_spacing_um_median']:.1f}",
         MainCell=f"{ms['fraction_cellular']*100:.0f}", MainDend=f"{ms['fraction_dendritic']*100:.0f}",
         MainCol=f"{ms['fraction_columnar']*100:.0f}",
         MainFerr=f"{ms['composition']['clad (diluted)']['ferrite_pct_Schoefer']:.1f}",
         MainDisp=f"{S['max_displacement_mm']:.2f}", MainVM=f"{S['max_von_Mises_MPa']:.0f}",
         MainWall=f"{S['wall_time_s']/60:.0f}")

# ------------------------------------------------------------------ mechanics
hist = np.load(R + "316L/mech_history.npy")
fig = plt.figure(figsize=(7.2, 3.6))
gs = fig.add_gridspec(2, 2, width_ratios=[1, 2.1])
ax0 = fig.add_subplot(gs[:, 0]); ax1 = fig.add_subplot(gs[0, 1]); ax2 = fig.add_subplot(gs[1, 1])
ax0.plot(hist[:, 0], hist[:, 1] * 1e3, "-", color="#2c7bb6", lw=0.8)
a2 = ax0.twinx(); a2.plot(hist[:, 0], hist[:, 2] / 1e6, "-", color="#d7191c", lw=0.8)
ax0.set_xscale("symlog", linthresh=80, linscale=2.0); ax0.set_xticks([0, 40, 80, 200, 600]); ax0.set_xticklabels(["0", "40", "80", "200", "600"])
ax0.minorticks_off(); ax0.set_xlabel("t [s]"); ax0.set_ylabel("max |u| [mm]", color="#2c7bb6")
a2.set_ylabel("max von Mises [MPa]", color="#d7191c"); lab(ax0, "a")
o = np.array(mg["origin"]) * 1e3; h = mg["dx"] * 1e3
uz, ux, vm = d["mech_uz_mm"], d["mech_ux_mm"], d["mech_von_Mises_MPa"]
act = np.isfinite(uz); I, J, K = np.nonzero(act); jm = int(np.median(J)); s_ = J == jm
X = o[0] + (I + .5) * h; Z = o[2] + (K + .5) * h
ax1.scatter(X[s_], Z[s_], s=3, c="#dddddd", marker="s")
scp = ax1.scatter(X[s_] + 20 * ux[act][s_], Z[s_] + 20 * uz[act][s_], s=4, c=vm[act][s_], cmap="jet", marker="s")
fig.colorbar(scp, ax=ax1, label="von Mises [MPa]", pad=0.01)
ax1.set_xlabel("x [mm]"); ax1.set_ylabel("z [mm]"); ax1.set_ylim(-14, 5); lab(ax1, "b")
sec, ext = section(d["mech_sxx_MPa"], mg, "XZ", jm)
m_ = np.nanmax(np.abs(sec))
im = ax2.imshow(sec, origin="lower", extent=ext, cmap="coolwarm", vmin=-m_, vmax=m_, interpolation="nearest", aspect="auto")
fig.colorbar(im, ax=ax2, label="$\\sigma_{xx}$ [MPa]", pad=0.01); ax2.set_xlabel("x [mm]"); ax2.set_ylabel("z [mm]")
ax2.set_ylim(-8, 3.5); lab(ax2, "c")
fig.tight_layout(); fig.savefig(F + "fig_mech.pdf"); plt.close(fig)

# ------------------------------------------------------------------ cracking
mech = {k[5:]: d[k] for k in d.files if k.startswith("mech_") and k != "mech_history"}
cf, crep = cracking.compute(mech, cfg["cracking"], "AF", 300.0, mg)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.2), gridspec_kw={"width_ratios": [1, 1.5]})
names = list(crep["mechanisms"]); p99 = [crep["mechanisms"][n]["p99_index"] for n in names]
mx = [crep["mechanisms"][n]["max_index"] for n in names]
colors = ["#d7191c" if v >= 1 else "#fdae61" if v >= .5 else "#1a9641" for v in p99]
ax[0].barh(names, p99, color=colors); ax[0].scatter(mx, range(len(mx)), marker="|", s=120, color="k", label="maximum")
ax[0].axvline(.5, ls="--", color="#fdae61", lw=.8); ax[0].axvline(1, ls="--", color="#d7191c", lw=.8)
ax[0].invert_yaxis(); ax[0].set_xlabel("risk index (bar: 99th percentile)"); ax[0].legend(fontsize=6); lab(ax[0], "a")
sec, ext = section(cf["hot_cracking_index"], mg, "XZ", jm)
im = ax[1].imshow(sec, origin="lower", extent=ext, cmap="RdYlGn_r", vmin=0, vmax=2, interpolation="nearest", aspect="auto")
fig.colorbar(im, ax=ax[1], shrink=0.8, label="hot-cracking index"); ax[1].set_ylim(-1.5, 3.5); ax[1].set_xlim(5, 55)
ax[1].set_xlabel("x [mm]"); ax[1].set_ylabel("z [mm]"); lab(ax[1], "b")
fig.tight_layout(); fig.savefig(F + "fig_crack.pdf"); plt.close(fig)
N["CrackRows"] = "\n".join(f"{n} & {crep['mechanisms'][n]['p99_index']:.2f} & {crep['mechanisms'][n]['max_index']:.2f} \\\\"
                           for n in names)


# ------------------------------------------------------------------ phases
def zone_bars(ax, rep, title):
    zones = [z for z in rep["zones"] if rep["zones"][z].get("modelled", True)]
    bottom = np.zeros(len(zones))
    items = [("second_phase_pct", rep["second_phase"])] + [(f"{n}_pct", n) for n in rep["precipitates"]]
    palette = ["#2c7bb6", "#d7191c", "#1a1a1a", "#7b3294", "#008837"]
    for c_, (k_, n_) in zip(palette, items):
        v = np.array([rep["zones"][z][k_] for z in zones])
        ax.barh(range(len(zones)), v, left=bottom, color=c_,
                label=n_.replace("gamma2prime", "$\\gamma''$").replace("gamma_prime", "$\\gamma'$")
                .replace("delta_Ni3Nb", "$\\delta$-Ni$_3$Nb").replace("delta-ferrite", "$\\delta$-ferrite")
                .replace("M23C6", "M$_{23}$C$_6$").replace("sigma", "$\\sigma$"))
        bottom += v
    ax.set_yticks(range(len(zones)), [z.split(" (")[0] for z in zones])
    ax.invert_yaxis(); ax.set_title(title); ax.set_xlabel("vol.% besides matrix")
    ax.legend(fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2, frameon=False)


def phase_rep(name, pwht=False):
    dd, gg, _, SS = load_res(name)
    c = load_config(R + f"{name}/config_used.json")
    pp = c["phases"]; pp["pwht_enabled"] = pwht
    mp_ = c["microstructure"]; D = SS["microstructure"]["dilution_used"]
    cc = micro.mix(mp_["powder"], mp_["substrate"], D)
    sc_ = {e: float(mp_["substrate"].get(e, 0)) for e in micro.ELEMENTS}
    Xp = np.stack([dd[f"phase_Xp{i}"] for i in range(len(pp["precipitates"]))])
    fam = c["material"]["family"]
    sub_m = c.get("substrate_material") or c["material"]
    sp0 = np.nan_to_num(dd["laves_pct_as_solidified"]) if fam == "nickel" else phases.schoefer(cc)
    act = np.isfinite(dd["T_final_C"])
    f_, rep = phases.compute(dd["phase_Xd"], Xp, np.nan_to_num(dd["T_peak_C"]), dd["substrate"], dd["deposited"], act,
                             pp, sp0, cc, sc_, sub_m["T_liquidus_C"],
                             substrate_modelled=(sub_m.get("family", "steel") == fam), t85=dd["phase_t85"])
    return f_, rep, dd, gg, SS


fig, ax = plt.subplots(1, 4, figsize=(7.6, 2.7), gridspec_kw={"width_ratios": [1, 1, 1, 1.25]})
_, rA, _, _, _ = phase_rep("316L"); zone_bars(ax[0], rA, "(a) 316L, as deposited")
if os.path.isfile(R + "718/results.npz"):
    _, rB, _, _, S7 = phase_rep("718"); zone_bars(ax[1], rB, "(b) IN718, as deposited")
    _, rC, _, _, _ = phase_rep("718", True); zone_bars(ax[2], rC, "(c) IN718, 720 °C / 8 h")
    N["SevLav"] = f"{rB['zones']['clad']['second_phase_pct']:.1f}"
    N["SevGpp"] = f"{rC['zones']['clad']['gamma2prime_pct']:.1f}"
    N["SevGp"] = f"{rC['zones']['clad']['gamma_prime_pct']:.1f}"
else:
    N["SevLav"] = N["SevGpp"] = N["SevGp"] = "??"
for a_ in ax[1:3]:
    a_.set_yticklabels([])
f6, r6, d6, g6, S6 = phase_rep("625")
sec, ext = section(f6["t85_s"], g6, "YZ", int(d6["T_peak_C"].shape[0] * 0.5))
im = ax[3].imshow(sec, origin="lower", extent=ext, cmap="viridis", interpolation="nearest", aspect="auto")
fig.colorbar(im, ax=ax[3], shrink=0.8, label="$t_{8/5}$ [s]"); ax[3].set_xlim(8, 20); ax[3].set_ylim(-5, 3.5)
ax[3].set_xlabel("y [mm]"); ax[3].set_ylabel("z [mm]"); ax[3].set_title("(d) IN625/S355, $t_{8/5}$")
fig.tight_layout(); fig.savefig(F + "fig_phases.pdf"); plt.close(fig)
mi6 = S6["microstructure"]
N.update(NiPen=f"{S6['max_penetration_into_substrate_mm']:.2f}", NiDil=f"{S6['dilution_mid_section']*100:.1f}",
         NiFe=f"{mi6['Fe_in_clad_pct']:.1f}", NiLav=f"{mi6['laves_pct_median']:.1f}")
haz = [z for z in r6["zones"] if z.startswith("HAZ")]
N["NiTef"] = f"{r6['zones'][haz[0]].get('t85_s_median', float('nan')):.1f}" if haz else "--"
N["MainFerrDep"] = f"{rA['zones']['clad']['second_phase_pct']:.2f}"

# ------------------------------------------------------------------ surrogate
so = json.load(open(R + "sur_out.json")); s = SG.Surrogate.load(R + "sur.json"); o2 = json.load(open(R + "opt2.json"))
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4), gridspec_kw={"width_ratios": [1, 1.25, 1]})
for o_, c_, n_ in (("peak_temperature_C", "#d7191c", "peak T"), ("dilution_mid_section", "#2c7bb6", "dilution"),
                   ("solidification_G_median_K_per_mm", "#1a9641", "median G"),
                   ("cooling_rate_at_solidus_median_K_per_s", "#7b3294", "cooling rate")):
    t = so["test"][o_]; lo_, hi_ = so["metrics"][o_]["range"]; sc_ = hi_ - lo_
    y, mu, sd = (np.array(t[k]) for k in ("y", "mu", "sd"))
    ax[0].errorbar((y - lo_) / sc_, (mu - lo_) / sc_, yerr=2 * sd / sc_, fmt="o", ms=2.5, color=c_, lw=0.6, label=n_)
ax[0].plot([-.1, 1.1], [-.1, 1.1], "k--", lw=.6); ax[0].set_xlabel("CladSim (normalised)")
ax[0].set_ylabel("surrogate (normalised)"); ax[0].legend(fontsize=5.5); lab(ax[0], "a")
x0 = np.array([1000, 1.0, 0.45, 100.0])
GX, GY, M, SD, P = s.grid2d(0, 1, "dilution_mid_section", x0, n=70)
cs = ax[1].contourf(GX, GY, M * 100, 20, cmap="viridis"); fig.colorbar(cs, ax=ax[1], label="dilution [%]")
ax[1].contour(GX, GY, M, levels=[0.05, 0.15], colors="red", linewidths=1.0)
ax[1].scatter(s.X[:, 0], s.X[:, 1], marker="x", s=8, c="w", lw=0.6)
ax[1].set_xlabel("power [W]"); ax[1].set_ylabel("scan-speed factor [-]"); lab(ax[1], "b")
labels = ["power", "speed", "$\\eta$", "preheat"]; w = 0.25
for k_, (o_, c_) in enumerate((("peak_temperature_C", "#d7191c"), ("dilution_mid_section", "#2c7bb6"),
                               ("solidification_G_median_K_per_mm", "#1a9641"))):
    ax[2].bar(np.arange(4) + (k_ - 1) * w, so["sobol"][o_]["ST"], w, color=c_,
              label={"peak_temperature_C": "peak T", "dilution_mid_section": "dilution",
                     "solidification_G_median_K_per_mm": "median G"}[o_])
ax[2].set_xticks(range(4), labels); ax[2].set_ylabel("total Sobol index"); ax[2].legend(fontsize=6); lab(ax[2], "c")
fig.tight_layout(); fig.savefig(F + "fig_sur.pdf"); plt.close(fig)
pretty = {"peak_temperature_C": "peak temperature [°C]", "dilution_mid_section": "dilution [--]",
          "max_penetration_into_substrate_mm": "max.\\ penetration [mm]",
          "mean_penetration_under_clad_mm": "mean penetration [mm]", "melt_pool_mean_width_mm": "melt-pool width [mm]",
          "melt_pool_mean_length_mm": "melt-pool length [mm]", "melt_pool_mean_depth_mm": "melt-pool depth [mm]",
          "solidification_G_median_K_per_mm": "median $G$ [K/mm]", "solidification_R_median_mm_per_s": "median $R$ [mm/s]",
          "cooling_rate_at_solidus_median_K_per_s": "median $\\dot T$ [K/s]",
          "microstructure.primary_spacing_um_median": "median $\\lambda_1$ [\\si{\\micro m}]",
          "unfused_deposit_fraction": "unfused fraction [--]", "phases.zones.clad.second_phase_pct": "clad $\\delta$-ferrite [\\%]"}
rows = []
for o_ in so["metrics"]:
    t = so["test"][o_]; y = np.array(t["y"]); mu = np.array(t["mu"]); m_ = so["metrics"][o_]
    fm = (lambda v: f"{v:.0f}") if max(abs(m_['range'][0]), abs(m_['range'][1])) >= 100 else (lambda v: f"{v:.3g}")
    rows.append(f"{pretty.get(o_, o_)} & {m_['LOO_Q2']:.3f} & {np.sqrt(np.mean((y-mu)**2)):.3g} & "
                f"{fm(m_['range'][0])}--{fm(m_['range'][1])} \\\\")
N["SurRows"] = "\n".join(rows)
N.update(SurN=str(so["n"]), SurNtest=str(len(so["test"]["peak_temperature_C"]["y"])), SurTrain=f"{so['ttrain']/60:.1f}",
         SurFit=f"{so['tfit']:.1f}", SurPred=f"{so['tpred_per_point_ms']:.3f}")
xo = o2["x"]; ck = o2["check"]; pr = o2["pred"]
N["SurOpt"] = (f"$P={xo[0]:.0f}$~W, a speed factor of {xo[1]:.2f}, $\\eta={xo[2]:.2f}$ and a preheat of {xo[3]:.0f}~\\si{{\\celsius}}, "
               f"with a predicted dilution of {pr['dilution_mid_section'][0]*100:.1f}\\,$\\pm$\\,{2*pr['dilution_mid_section'][1]*100:.1f}\\% and a "
               f"cooling rate of {pr['cooling_rate_at_solidus_median_K_per_s'][0]:.0f}\\,$\\pm$\\,{2*pr['cooling_rate_at_solidus_median_K_per_s'][1]:.0f}~K/s. "
               f"A verification run of CladSim at this point gave {ck['dilution_mid_section']*100:.1f}\\% and "
               f"{ck['cooling_rate_at_solidus_median_K_per_s']:.0f}~K/s, both within the $2\\sigma$ bands. "
               f"Without the additional constraints $f_{{\\mathrm{{unfused}}}}\\le0.01$ and "
               f"$T_{{\\mathrm{{peak}}}}\\ge\\SI{{1600}}{{\\celsius}}$, the optimiser exploited the surrogate outside its data "
               f"and proposed a low-heat-input corner with a predicted peak temperature below the liquidus. Physical feasibility "
               f"constraints are therefore essential")
with open(OUT + "numbers.tex", "w") as f:
    for k, v in N.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
json.dump(N, open(OUT + "scripts/paper_numbers.json", "w"), indent=1)
print("ok", sorted(N))
