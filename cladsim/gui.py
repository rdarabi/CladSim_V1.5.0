"""CladSim desktop GUI (Tkinter + Matplotlib)."""
import copy
import json
import os
import queue
import subprocess
import sys
import threading
import traceback

import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from .simulation import (Simulation, default_config, merge, save_config, load_config, apply_alloy, ALLOYS,
                         SUBSTRATES, load_toolpath, substrate_bounds,
                         Cancelled, VERSION)
from .materials import default_material, Material, K0, preset
from . import microstructure as micro
from . import cracking
from . import phases
from . import surrogate as SG

APP = f"CladSim {VERSION}"

# (section, key, label, kind, extra)
GEOM_FIELDS = [
    ("substrate", "type", "Substrate type", "choice", ["box", "stl"]),
    ("substrate", "x0_mm", "Box x min [mm]", "float", None),
    ("substrate", "y0_mm", "Box y min [mm]", "float", None),
    ("substrate", "Lx_mm", "Box length X [mm]", "float", None),
    ("substrate", "Ly_mm", "Box width Y [mm]", "float", None),
    ("substrate", "Lz_mm", "Box thickness Z [mm] (top at Z=0)", "float", None),
    ("substrate", "stl_file", "STL file", "file", [("STL", "*.stl"), ("All", "*.*")]),
    ("substrate", "stl_scale_to_mm", "STL scale to mm", "float", None),
    ("process", "laser_rule", "Laser-on rule", "choice", ["auto", "mcode", "extrusion", "all_g1"]),
    ("process", "on_codes", "Laser-on M-codes", "str", None),
    ("process", "off_codes", "Laser-off M-codes", "str", None),
    ("process", "z_offset_mm", "Z offset added to G-code [mm]", "float", None),
    ("process", "feed_override", "Feed override factor", "float", None),
    ("process", "rapid_feed_mm_s", "Rapid (G0) speed [mm/s]", "float", None),
    ("process", "default_feed_mm_s", "Default feed if no F [mm/s]", "float", None),
]
PROC_FIELDS = [
    ("process", "power_mode", "Power from", "choice", ["fixed", "S"]),
    ("process", "power_W", "Laser power (fixed) [W]", "float", None),
    ("process", "s_to_W", "S-word to W factor", "float", None),
    ("process", "absorptivity", "Absorption efficiency eta [-]", "float", None),
    ("process", "beam_radius_mm", "Beam radius a [mm]", "float", None),
    ("process", "bead_width_mm", "Bead width [mm]", "float", None),
    ("process", "layer_height_mm", "Layer height [mm] (0 = from G-code)", "float", None),
    ("process", "goldak_depth_mm", "Goldak depth b [mm]", "float", None),
    ("process", "goldak_front_mm", "Goldak front length cf [mm]", "float", None),
    ("process", "goldak_rear_mm", "Goldak rear length cr [mm]", "float", None),
    ("process", "goldak_ff", "Goldak front fraction ff (fr = 2-ff)", "float", None),
    ("environment", "T_ambient_C", "Ambient temperature [C]", "float", None),
    ("environment", "T_preheat_C", "Substrate preheat [C]", "float", None),
    ("environment", "T_powder_C", "Powder temperature [C]", "float", None),
    ("environment", "T_table_C", "Table / fixture temperature [C]", "float", None),
    ("environment", "h_conv", "Convection h (shield gas) [W/m2K]", "float", None),
    ("environment", "h_bottom", "Bottom contact h [W/m2K]", "float", None),
]
MAT_SCALARS = [
    ("material", "rho", "Density [kg/m3]", "float", None),
    ("material", "T_solidus_C", "Solidus [C]", "float", None),
    ("material", "T_liquidus_C", "Liquidus [C]", "float", None),
    ("material", "latent_heat", "Latent heat [J/kg]", "float", None),
    ("material", "melt_k_factor", "Melt conductivity factor [-]", "float", None),
    ("material", "emissivity", "Emissivity [-]", "float", None),
    ("material", "T_anneal_C", "Annealing / stress-free temp. [C]", "float", None),
    ("material", "nu", "Poisson ratio [-]", "float", None),
]
MAT_TABLES = [("k", "k [W/mK]"), ("cp", "cp [J/kgK]"), ("E_GPa", "E [GPa]"), ("sy_MPa", "Yield [MPa]"),
              ("H_MPa", "Hardening H [MPa]"), ("alpha_1e6", "CTE [1e-6/K]")]
NUM_FIELDS = [
    ("numerics", "dx_mm", "Thermal cell size dx [mm]", "float", None),
    ("numerics", "dt_safety", "Explicit time-step safety [-]", "float", None),
    ("numerics", "snapshot_interval_s", "Snapshot interval [s] (0 = auto)", "float", None),
    ("numerics", "cool_to_C", "Cool down until max T below [C]", "float", None),
    ("numerics", "max_cool_time_s", "Max. cooling time [s]", "float", None),
    ("numerics", "enable_mechanics", "Compute deformation / residual stress", "bool", None),
    ("numerics", "mech_coarsen", "Mechanical element = n x dx", "int", None),
    ("numerics", "mech_interval_s", "Mechanical update interval [s] (0 = auto)", "float", None),
    ("numerics", "clamp", "Clamping during process", "choice", ["bottom_fixed", "clamp_xmin", "free"]),
    ("numerics", "release_clamps", "Release clamps at the end (springback)", "bool", None),
    ("output", "folder", "Output folder", "dir", None),
    ("output", "write_vtk", "Write VTK (ParaView)", "bool", None),
    ("output", "vtk_series", "Write temperature time series (VTK)", "bool", None),
]

THERMAL_FIELDS = ["T (snapshot) [C]", "T_peak_C", "T_final_C", "T_end_deposition_C", "G_K_per_mm", "R_mm_per_s",
                  "cooling_rate_K_per_s", "t_solid_s", "activation_time_s", "deposited"]
MICRO_FIELDS = ["primary_spacing_um", "morphology_0planar_1cell_2dendr", "CET_0col_1mixed_2equiax",
                "equiaxed_fraction_phi", "G_over_R_Ks_per_mm2", "GxR_K_per_s"]
MICRO_PARAMS = [
    ("microstructure", "dilution_override", "Dilution for clad chemistry (<0 = simulated)", "float", None),
    ("microstructure", "spacing_A_um", "Spacing law  lambda1 = A * Tdot^-n :  A [um]", "float", None),
    ("microstructure", "spacing_n", "Spacing exponent n [-]", "float", None),
    ("microstructure", "D_liquid_m2_s", "Liquid diffusivity D_L [m2/s]", "float", None),
    ("microstructure", "cellular_dendritic_factor", "Cell/dendrite factor r_cd (x planar G/R)", "float", None),
    ("microstructure", "cet_a", "CET tip undercooling a  (dT = (aR)^(1/n))", "float", None),
    ("microstructure", "cet_n", "CET exponent n [-]", "float", None),
    ("microstructure", "cet_N0_m3", "Nucleation density N0 [1/m3]", "float", None),
    ("microstructure", "k_Nb", "Ni alloys: partition coefficient k_Nb", "float", None),
    ("microstructure", "C_eutectic_Nb", "Ni alloys: gamma/Laves eutectic Nb [wt.%]", "float", None),
    ("microstructure", "laves_fraction_of_eutectic", "Ni alloys: Laves fraction of eutectic", "float", None),
    ("microstructure", "D_s_Nb_m2_s", "Ni alloys: Nb diffusivity in solid [m2/s]", "float", None),
    ("microstructure", "fe_limit_pct", "Fe limit in clad [%] (<0 = none)", "float", None),
]
CRACK_PARAMS = [
    ("cracking", "btr_low_C", "Brittle temp. range: lower [C]", "float", None),
    ("cracking", "btr_high_C", "Brittle temp. range: upper [C]", "float", None),
    ("cracking", "crit_hot_A_pct", "Critical BTR strain, mode A [%]", "float", None),
    ("cracking", "crit_hot_AF_pct", "Critical BTR strain, mode AF [%]", "float", None),
    ("cracking", "crit_hot_FA_pct", "Critical BTR strain, mode FA [%]", "float", None),
    ("cracking", "crit_hot_F_pct", "Critical BTR strain, mode F [%]", "float", None),
    ("cracking", "crit_hot_Ni_pct", "Critical BTR strain, Ni alloys [%]", "float", None),
    ("cracking", "mode_override", "Solidification mode override (blank = from chemistry)", "choice", ["", "A", "AF", "FA", "F"]),
    ("cracking", "ddc_low_C", "Ductility-dip range: lower [C]", "float", None),
    ("cracking", "ddc_high_C", "Ductility-dip range: upper [C]", "float", None),
    ("cracking", "crit_ddc_pct", "Critical plastic strain, ductility dip [%]", "float", None),
    ("cracking", "liq_range_C", "Liquation range below solidus [C]", "float", None),
    ("cracking", "crit_liq_pct", "Critical strain, liquation [%]", "float", None),
    ("cracking", "uts_MPa", "Clad UTS for residual-stress index [MPa]", "float", None),
]
PHASE_PARAMS = [
    ("phases", "substrate_initial_second_phase_pct", "Second phase in unmelted plate [%]", "float", None),
    ("phases", "dissolution_t50_s", "Second-phase dissolution: t50 at Tref [s]", "float", None),
    ("phases", "dissolution_Tref_C", "Second-phase dissolution: Tref [C]", "float", None),
    ("phases", "dissolution_Q_kJmol", "Second-phase dissolution: Q [kJ/mol]", "float", None),
    ("phases", "dissolution_Tmin_C", "Second-phase dissolution: min. T [C]", "float", None),
    ("phases", "sensitization_X", "Sensitization at carbide progress >=", "float", None),
    ("phases", "pwht_enabled", "Apply post-weld heat treatment (what-if)", "bool", None),
    ("phases", "pwht_T_C", "PWHT temperature [C]", "float", None),
    ("phases", "pwht_time_h", "PWHT holding time [h]", "float", None),
]
PREC_KEYS = ["name", "nose_C", "t01_s", "width_C", "solvus_C", "n", "basis", "amount", "sensitizing"]
MECH_FIELDS = ["von_Mises_MPa", "sxx_MPa", "syy_MPa", "szz_MPa", "sxy_MPa", "PEEQ", "uz_mm", "ux_mm", "uy_mm",
               "u_mag_mm"]

NOTES = """CladSim — model summary

THERMAL: 3-D transient conduction on a voxel grid (finite volume, enthalpy method
-> latent heat of fusion handled exactly). Temperature-dependent k and cp; k is
multiplied in the melt to mimic Marangoni convection. Moving Goldak double-
ellipsoid heat source following the G-code (position, speed, power), discretely
normalised so that the absorbed power equals eta*P. Powder/clad is added by
element birth along the toolpath (bead width x layer height). Convection +
radiation on every exposed face, contact conductance at the substrate bottom.
Explicit stepping while the laser is on, implicit (CG) during long pauses and
final cooling to the target temperature.

Outputs: temperature history, peak temperature (fusion zone), melt-pool size,
penetration/dilution, and at the solidus crossing: thermal gradient G,
solidification rate R = (dT/dt)/G, cooling rate, G*R, G/R (CSV for phase-field
and microstructure models).

MECHANICS: sequentially coupled, quasi-static, small-strain thermo-elasto-
plastic FE (hex8, 2x2x2 Gauss) on a coarsened grid. J2 plasticity with
T-dependent E, yield and linear hardening; Newton with consistent tangent;
AMG-preconditioned CG. Fused material is born stress-free; above the annealing
temperature stresses/plastic strain are relaxed. Clamps can be released at the
end to obtain the final distortion (springback).

MICROSTRUCTURE (tab 7, post-processing of G, R, cooling rate at the last
solidification of every cell): primary cell/dendrite spacing
lambda1 = A*Tdot^-n; planar/cellular/dendritic morphology from G/R;
columnar-to-equiaxed transition (Hunt / Gaumann); solidification mode
(WRC-1992 Creq/Nieq) and delta-ferrite estimate (Schoefer, ASTM A800) for
powder, substrate and diluted clad chemistry.

CRACKING RISK (tab 8): tensile mechanical strain accumulated while cooling
through the brittle temperature range (solidification cracking; critical
strain depends on solidification mode), plastic strain in the ductility-dip
range, tensile strain in partially melted material (liquation), and max
principal residual stress / yield. Index = value / critical value.

PHASES (tab 9): austenite, delta-ferrite, sigma and M23C6 in every cell,
from its own thermal history (additivity rule on TTT C-curves and an
Arrhenius ferrite-dissolution law; reset on re-melting), plus an optional
post-weld heat treatment what-if. Zones: clad, fusion zone, HAZ, base metal.

SURROGATE (tab 10): Latin-hypercube design of process parameters, CladSim
runs in parallel at a chosen fidelity, one Gaussian process per output (ARD
kernel, max. likelihood), leave-one-out validation (Q2), instant prediction
with uncertainty, process maps with constraints, Sobol sensitivity and
constrained optimisation. Valid only for the base project's geometry,
toolpath and alloy and inside the trained ranges.

LIMITS: no fluid flow / free-surface shape (bead shape prescribed), no powder
attenuation model, no phase transformations (316L is austenitic, which is why
this is acceptable), no creep. Calibrate eta, Goldak size and h with a
thermocouple or melt-pool measurement before using results quantitatively.
"""


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP)
        self.geometry("1500x900")
        self.minsize(1000, 700)
        self.cfg = default_config()
        self.vars = {}
        self.tables = {}
        self.q = queue.Queue()
        self.sim = None
        self.thread = None
        self.cancel_flag = False
        self.res = None
        self.project_path = None
        self._style()
        try:
            self._icon = tk.PhotoImage(file=os.path.join(os.path.dirname(__file__), "icon.png"))
            self.iconphoto(True, self._icon)
        except Exception:
            pass
        self._menu()
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True)
        self.nb = nb
        self._tab_geometry(nb)
        self._tab_form(nb, "2  Process & environment", PROC_FIELDS)
        self._tab_material(nb)
        self._tab_form(nb, "4  Numerics & mechanics", NUM_FIELDS, probes=True)
        self._tab_run(nb)
        self._tab_results(nb)
        self._tab_micro(nb)
        self._tab_crack(nb)
        self._tab_phases(nb)
        self._tab_surrogate(nb)
        self.set_config(self.cfg)
        self.after(100, self._poll)

    # ---------------------------------------------------------------- UI
    def _style(self):
        st = ttk.Style(self)
        try:
            st.theme_use("clam")
        except tk.TclError:
            pass
        st.configure("TNotebook.Tab", padding=(12, 5))
        st.configure("Accent.TButton", font=("Segoe UI", 10, "bold"))

    def _menu(self):
        m = tk.Menu(self)
        f = tk.Menu(m, tearoff=0)
        f.add_command(label="New project", command=self.new_project)
        f.add_command(label="Open project...", command=self.open_project)
        f.add_command(label="Save project", command=self.save_project)
        f.add_command(label="Save project as...", command=lambda: self.save_project(True))
        f.add_separator()
        f.add_command(label="Load results (.npz)...", command=self.load_results_dialog)
        f.add_separator()
        f.add_command(label="Exit", command=self.destroy)
        m.add_cascade(label="File", menu=f)
        h = tk.Menu(m, tearoff=0)
        h.add_command(label="Model notes", command=lambda: self._text_window("Model notes", NOTES))
        h.add_command(label="About", command=lambda: messagebox.showinfo(
            "About", f"{APP}\nThermal and thermo-mechanical simulation of laser cladding / DED\n"
                     "of AISI 316L from substrate geometry and G-code."))
        m.add_cascade(label="Help", menu=h)
        self.config(menu=m)

    def _form(self, parent, fields, start_row=0):
        for r, (sec, key, label, kind, extra) in enumerate(fields, start=start_row):
            ttk.Label(parent, text=label).grid(row=r, column=0, sticky="w", padx=6, pady=2)
            if kind == "bool":
                v = tk.BooleanVar()
                w = ttk.Checkbutton(parent, variable=v)
            elif kind == "choice":
                v = tk.StringVar()
                w = ttk.Combobox(parent, textvariable=v, values=extra, state="readonly", width=22)
            else:
                v = tk.StringVar()
                w = ttk.Entry(parent, textvariable=v, width=24)
            w.grid(row=r, column=1, sticky="we", padx=6, pady=2)
            if kind in ("file", "dir"):
                ttk.Button(parent, text="...", width=3,
                           command=lambda v=v, k=kind, e=extra: self._browse(v, k, e)).grid(row=r, column=2)
            self.vars[(sec, key)] = (v, kind)
        parent.columnconfigure(1, weight=1)

    def _browse(self, var, kind, types):
        if kind == "dir":
            p = filedialog.askdirectory()
        else:
            p = filedialog.askopenfilename(filetypes=types or [("All", "*.*")])
        if p:
            var.set(p)

    def _tab_geometry(self, nb):
        fr = ttk.Frame(nb)
        nb.add(fr, text="1  Geometry & G-code")
        left = ttk.Frame(fr, padding=8)
        left.pack(side="left", fill="y")
        g = ttk.LabelFrame(left, text="G-code", padding=6)
        g.pack(fill="x")
        self.gcode_var = tk.StringVar()
        ttk.Entry(g, textvariable=self.gcode_var, width=38).grid(row=0, column=0, sticky="we")
        ttk.Button(g, text="Browse...", command=self._browse_gcode).grid(row=0, column=1, padx=4)
        s = ttk.LabelFrame(left, text="Substrate & toolpath interpretation", padding=6)
        s.pack(fill="x", pady=6)
        self._form(s, GEOM_FIELDS)
        ttk.Button(left, text="Load / preview toolpath", style="Accent.TButton",
                   command=self.preview).pack(fill="x", pady=4)
        self.tp_info = tk.Text(left, height=11, width=48, font=("Consolas", 9), relief="flat", bg="#f4f4f4")
        self.tp_info.pack(fill="x")
        right = ttk.Frame(fr)
        right.pack(side="left", fill="both", expand=True)
        self.fig_tp = Figure(figsize=(7, 6), dpi=100)
        self.can_tp = FigureCanvasTkAgg(self.fig_tp, right)
        NavigationToolbar2Tk(self.can_tp, right).update()
        self.can_tp.get_tk_widget().pack(fill="both", expand=True)

    def _browse_gcode(self):
        p = filedialog.askopenfilename(filetypes=[("G-code", "*.nc *.gcode *.gc *.ngc *.tap *.txt *.cnc *.mpf"),
                                                  ("All", "*.*")])
        if p:
            self.gcode_var.set(p)
            self.preview()

    def _tab_form(self, nb, title, fields, probes=False):
        fr = ttk.Frame(nb, padding=10)
        nb.add(fr, text=title)
        box = ttk.Frame(fr)
        box.pack(side="left", fill="y", anchor="n")
        self._form(box, fields)
        if probes:
            p = ttk.LabelFrame(fr, text="Temperature probes  (x y z in mm, one per line; empty = automatic)",
                               padding=6)
            p.pack(side="left", fill="both", expand=True, padx=12, anchor="n")
            self.probe_txt = tk.Text(p, height=10, width=40, font=("Consolas", 10))
            self.probe_txt.pack(fill="both", expand=True)
            self.cost_lbl = ttk.Label(p, text="", justify="left")
            self.cost_lbl.pack(anchor="w", pady=6)
            ttk.Button(p, text="Estimate model size", command=self.estimate).pack(anchor="w")
        else:
            ttk.Label(fr, text=("Tips:\n"
                                " • eta: 0.30-0.45 for DED/cladding of steel (calibrate!)\n"
                                " • Goldak a ≈ beam radius, b ≈ melt depth, cf ≈ a, cr ≈ 2a\n"
                                " • Bead width / layer height define the deposited volume\n"
                                " • h_conv 10-30 W/m²K (gas shroud ~ 20-50)\n"
                                " • 'S' power mode: P = S x factor (e.g. S0-1000 -> 0-2000 W: 2.0)"),
                      justify="left", foreground="#444").pack(side="left", anchor="n", padx=20)

    def _tab_material(self, nb):
        fr = ttk.Frame(nb, padding=10)
        nb.add(fr, text="3  Material")
        al = ttk.LabelFrame(fr, text="Alloys", padding=6)
        al.pack(fill="x", pady=(0, 6))
        ttk.Label(al, text="Clad / powder alloy").grid(row=0, column=0, padx=4)
        self.alloy_var = tk.StringVar(value=ALLOYS[0])
        ttk.Combobox(al, textvariable=self.alloy_var, values=ALLOYS, state="readonly", width=18).grid(row=0, column=1)
        ttk.Label(al, text="Substrate material").grid(row=0, column=2, padx=(16, 4))
        self.sub_var = tk.StringVar(value=SUBSTRATES[0])
        ttk.Combobox(al, textvariable=self.sub_var, values=SUBSTRATES, state="readonly", width=20).grid(row=0, column=3)
        ttk.Button(al, text="Load alloy defaults (material, chemistry, phases, cracking)",
                   command=self.load_alloy).grid(row=0, column=4, padx=12)
        ttk.Label(al, foreground="#555", text=("Tables below = clad alloy. A different substrate uses its preset "
                                                "tables (editable in the project .json).")).grid(
            row=1, column=0, columnspan=5, sticky="w", pady=(4, 0))
        top = ttk.Frame(fr)
        top.pack(fill="x")
        sc = ttk.LabelFrame(top, text="Constants", padding=6)
        sc.pack(side="left", anchor="n")
        self._form(sc, MAT_SCALARS)
        ttk.Button(sc, text="Reset tables to preset", command=self.reset_material).grid(row=20, column=0, pady=8)
        ttk.Button(sc, text="Plot properties", command=self.plot_material).grid(row=20, column=1, pady=8)
        tb = ttk.LabelFrame(top, text="Temperature tables: one 'T[C] value' pair per line", padding=6)
        tb.pack(side="left", fill="both", expand=True, padx=10)
        for i, (key, lab) in enumerate(MAT_TABLES):
            c = ttk.Frame(tb)
            c.grid(row=i // 3, column=i % 3, padx=4, pady=4, sticky="nsew")
            ttk.Label(c, text=lab).pack(anchor="w")
            t = tk.Text(c, width=22, height=10, font=("Consolas", 9))
            t.pack(fill="both", expand=True)
            self.tables[key] = t
        self.fig_mat = Figure(figsize=(9, 2.6), dpi=100)
        self.can_mat = FigureCanvasTkAgg(self.fig_mat, fr)
        self.can_mat.get_tk_widget().pack(fill="both", expand=True, pady=6)

    def _tab_run(self, nb):
        fr = ttk.Frame(nb, padding=10)
        nb.add(fr, text="5  Run")
        b = ttk.Frame(fr)
        b.pack(fill="x")
        self.run_btn = ttk.Button(b, text="▶  Run simulation", style="Accent.TButton", command=self.run)
        self.run_btn.pack(side="left")
        self.stop_btn = ttk.Button(b, text="■  Stop", command=self.stop, state="disabled")
        self.stop_btn.pack(side="left", padx=6)
        ttk.Button(b, text="Open output folder", command=self.open_folder).pack(side="left", padx=6)
        self.pbar = ttk.Progressbar(fr, maximum=1000)
        self.pbar.pack(fill="x", pady=8)
        self.status = ttk.Label(fr, text="ready")
        self.status.pack(anchor="w")
        self.log_txt = tk.Text(fr, font=("Consolas", 9), bg="#111", fg="#ddd", insertbackground="#ddd")
        self.log_txt.pack(fill="both", expand=True, pady=6)

    def _tab_results(self, nb):
        fr = ttk.Frame(nb)
        nb.add(fr, text="6  Results")
        ctl = ttk.Frame(fr, padding=6)
        ctl.pack(side="left", fill="y")
        ttk.Label(ctl, text="Field").pack(anchor="w")
        self.field_var = tk.StringVar(value=THERMAL_FIELDS[0])
        self.field_cb = ttk.Combobox(ctl, textvariable=self.field_var, values=THERMAL_FIELDS, state="readonly",
                                     width=24)
        self.field_cb.pack(anchor="w")
        self.field_cb.bind("<<ComboboxSelected>>", lambda e: self.draw_slice())
        ttk.Label(ctl, text="Section plane").pack(anchor="w", pady=(8, 0))
        self.plane_var = tk.StringVar(value="XZ")
        for p in ("XY", "XZ", "YZ"):
            ttk.Radiobutton(ctl, text=p, value=p, variable=self.plane_var,
                            command=self._plane_changed).pack(anchor="w")
        ttk.Label(ctl, text="Section position").pack(anchor="w", pady=(8, 0))
        self.pos_scale = tk.Scale(ctl, from_=0, to=1, orient="horizontal", resolution=0.001, length=220,
                                  showvalue=False, command=lambda v: self.draw_slice())
        self.pos_scale.pack(anchor="w")
        self.pos_lbl = ttk.Label(ctl, text="")
        self.pos_lbl.pack(anchor="w")
        ttk.Label(ctl, text="Time (snapshots)").pack(anchor="w", pady=(8, 0))
        self.time_scale = tk.Scale(ctl, from_=0, to=1, orient="horizontal", resolution=1, length=220,
                                   showvalue=False, command=lambda v: self.draw_slice())
        self.time_scale.pack(anchor="w")
        self.time_lbl = ttk.Label(ctl, text="")
        self.time_lbl.pack(anchor="w")
        ttk.Separator(ctl).pack(fill="x", pady=8)
        for txt, cmd in (("Section view", self.draw_slice), ("Thermal histories (probes)", self.draw_probes),
                         ("Melt pool vs time", self.draw_meltpool), ("Distortion (deformed shape)", self.draw_distortion),
                         ("G-R solidification map", self.draw_GR), ("Summary", self.show_summary),
                         ("Load results (.npz)...", self.load_results_dialog), ("Open output folder", self.open_folder)):
            ttk.Button(ctl, text=txt, command=cmd).pack(fill="x", pady=2)
        ttk.Label(ctl, text="Deformation scale").pack(anchor="w", pady=(8, 0))
        self.scale_var = tk.StringVar(value="20")
        ttk.Entry(ctl, textvariable=self.scale_var, width=8).pack(anchor="w")
        right = ttk.Frame(fr)
        right.pack(side="left", fill="both", expand=True)
        self.fig = Figure(figsize=(8, 6), dpi=100)
        self.can = FigureCanvasTkAgg(self.fig, right)
        NavigationToolbar2Tk(self.can, right).update()
        self.can.get_tk_widget().pack(fill="both", expand=True)

    def _tab_micro(self, nb):
        fr = ttk.Frame(nb)
        nb.add(fr, text="7  Microstructure")
        left = ttk.Frame(fr, padding=8)
        left.pack(side="left", fill="y")
        cf = ttk.LabelFrame(left, text="Composition [wt.%]", padding=6)
        cf.pack(fill="x")
        ttk.Label(cf, text="").grid(row=0, column=0)
        ttk.Label(cf, text="powder").grid(row=0, column=1)
        ttk.Label(cf, text="substrate").grid(row=0, column=2)
        self.comp_vars = {}
        for r, e in enumerate(micro.ELEMENTS, start=1):
            ttk.Label(cf, text=e).grid(row=r, column=0, sticky="w", padx=4)
            for c, part in enumerate(("powder", "substrate"), start=1):
                v = tk.StringVar()
                ttk.Entry(cf, textvariable=v, width=9).grid(row=r, column=c, padx=3, pady=1)
                self.comp_vars[(part, e)] = v
        pf = ttk.LabelFrame(left, text="Model constants (calibrate with micrographs)", padding=6)
        pf.pack(fill="x", pady=6)
        self._form(pf, MICRO_PARAMS)
        b = ttk.Frame(left)
        b.pack(fill="x")
        ttk.Button(b, text="Compute / update maps", style="Accent.TButton",
                   command=self.compute_micro).pack(side="left", fill="x", expand=True)
        ttk.Button(b, text="Defaults", command=self.reset_micro).pack(side="left", padx=4)
        ttk.Label(left, text=("Works on the current results (no re-run needed).\n"
                              "Maps are added to the Results tab field list."),
                  foreground="#555").pack(anchor="w", pady=4)
        right = ttk.Frame(fr)
        right.pack(side="left", fill="both", expand=True)
        self.fig_mi = Figure(figsize=(7, 4.6), dpi=100)
        self.can_mi = FigureCanvasTkAgg(self.fig_mi, right)
        NavigationToolbar2Tk(self.can_mi, right).update()
        self.can_mi.get_tk_widget().pack(fill="both", expand=True)
        self.mi_txt = tk.Text(right, wrap="none", height=17, font=("Consolas", 9))
        self.mi_txt.pack(fill="x")

    def reset_micro(self):
        cfg = self.get_config()
        cfg["microstructure"] = micro.default_micro()
        self.set_config(cfg)

    def compute_micro(self):
        if not self.res:
            messagebox.showinfo("Microstructure", "Run a simulation or load results (.npz) first.")
            return
        try:
            cfg = self.get_config()
        except Exception as e:
            messagebox.showerror("Input error", str(e))
            return
        p = cfg["microstructure"]
        m = cfg["material"]
        f = self.res["fields"]
        if "G_K_per_mm" not in f:
            messagebox.showinfo("Microstructure", "These results contain no solidification data.")
            return
        G = np.asarray(f["G_K_per_mm"], float) * 1e3
        R = np.asarray(f["R_mm_per_s"], float) * 1e-3
        Td = np.asarray(f["cooling_rate_K_per_s"], float)
        dT0 = m["T_liquidus_C"] - m["T_solidus_C"]
        fields, rep = micro.compute(G, R, Td, p, dT0, self.res["summary"].get("dilution_mid_section", 0.0),
                                    family=m.get("family", "steel"))
        f.update(fields)
        self.res["micro_report"] = rep
        self.mi_txt.delete("1.0", "end")
        self.mi_txt.insert("1.0", micro.report_text(rep))
        self._update_field_list()
        self.draw_solid_map(G, R, Td, p, dT0)
        folder = self.res.get("folder")
        if folder and os.path.isdir(folder):
            try:
                with open(os.path.join(folder, "microstructure_report.txt"), "w") as fh:
                    fh.write(micro.report_text(rep) + "\n")
            except OSError:
                pass

    def draw_solid_map(self, G, R, Td, p, dT0):
        ok = np.isfinite(G) & np.isfinite(R) & np.isfinite(Td) & (G > 0) & (R > 0) & (Td > 0)
        fig = self.fig_mi
        fig.clear()
        ax = fig.add_subplot(111)
        if not ok.any():
            self.can_mi.draw()
            return
        g, r = G[ok], R[ok]
        lam = p["spacing_A_um"] * Td[ok] ** (-p["spacing_n"])
        sc = ax.scatter(r, g, s=4, c=lam, cmap="viridis", alpha=0.6)
        fig.colorbar(sc, ax=ax, label="primary spacing [um]")
        Rr = np.logspace(np.log10(r.min()) - 1, np.log10(r.max()) + 1, 100)
        th_pl, th_cd = micro.thresholds(p, dT0)
        ax.plot(Rr, th_pl * Rr, "k-", lw=1.2)
        ax.plot(Rr, th_cd * Rr, "k--", lw=1.0)
        for phi, ls in ((micro.PHI_COL, "-"), (micro.PHI_EQ, ":")):
            ax.plot(Rr, micro.G_for_phi(Rr, phi, p), color="#c0392b", ls=ls, lw=1.2)
        for l in (2, 5, 10, 20, 50):
            Tdot = (l / p["spacing_A_um"]) ** (-1.0 / p["spacing_n"])
            ax.plot(Rr, Tdot / Rr, color="#888", lw=0.6, ls="-.")
            ax.text(Rr[-12], Tdot / Rr[-12], f"{l} um", fontsize=7, color="#555")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(Rr[0] * 3, Rr[-1] / 3)
        ax.set_ylim(g.min() / 5, g.max() * 5)
        ax.set_xlabel("solidification rate R [m/s]")
        ax.set_ylabel("thermal gradient G [K/m]")
        ax.set_title("Solidification map (each solidified cell)", fontsize=10)
        from matplotlib.lines import Line2D
        h = [Line2D([], [], color="k", lw=1.2, label="planar / cellular (G/R = dT0/D)"),
             Line2D([], [], color="k", ls="--", label="cellular / dendritic"),
             Line2D([], [], color="#c0392b", label="CET: fully columnar above"),
             Line2D([], [], color="#c0392b", ls=":", label="CET: equiaxed below"),
             Line2D([], [], color="#888", ls="-.", label="iso-spacing (G.R = const)")]
        ax.legend(handles=h, fontsize=7, loc="lower left")
        ax.grid(alpha=0.25, which="both")
        fig.tight_layout()
        self.can_mi.draw()

    def _update_field_list(self):
        vals = list(THERMAL_FIELDS)
        extra = MICRO_FIELDS + ["laves_pct_as_solidified"] + phases.phase_field_names(self.get_config()["phases"])
        vals += [k for k in extra if k in self.res["fields"] and k not in vals]
        if self.res.get("mech"):
            vals += MECH_FIELDS + [k for k in cracking.INDEX_FIELDS if k in self.res["mech"]]
            vals += [k for k in self.res["mech"] if k not in vals]
        self.field_cb.config(values=vals)

    def _tab_crack(self, nb):
        fr = ttk.Frame(nb)
        nb.add(fr, text="8  Cracking risk")
        left = ttk.Frame(fr, padding=8)
        left.pack(side="left", fill="y")
        pf = ttk.LabelFrame(left, text="Ranges and critical values (indicative: calibrate)", padding=6)
        pf.pack(fill="x")
        self._form(pf, CRACK_PARAMS)
        b = ttk.Frame(left)
        b.pack(fill="x", pady=6)
        ttk.Button(b, text="Compute / update risk", style="Accent.TButton",
                   command=self.compute_crack).pack(side="left", fill="x", expand=True)
        ttk.Button(b, text="Defaults", command=self.reset_crack).pack(side="left", padx=4)
        ttk.Label(left, foreground="#555", justify="left", text=(
            "Critical values and the ductility-dip / liquation ranges can be\n"
            "re-evaluated without re-running. The BTR limits are used during\n"
            "the run: re-run after changing them.\n"
            "For crack studies set a short mechanical update interval\n"
            "(tab 4, e.g. 0.1-0.2 s): the BTR is crossed in ~0.1 s.")).pack(anchor="w")
        right = ttk.Frame(fr)
        right.pack(side="left", fill="both", expand=True)
        self.fig_cr = Figure(figsize=(7, 3.6), dpi=100)
        self.can_cr = FigureCanvasTkAgg(self.fig_cr, right)
        self.can_cr.get_tk_widget().pack(fill="both", expand=True)
        self.cr_txt = tk.Text(right, wrap="none", height=20, font=("Consolas", 9))
        self.cr_txt.pack(fill="x")

    def reset_crack(self):
        cfg = self.get_config()
        cfg["cracking"] = cracking.default_crack()
        self.set_config(cfg)

    def compute_crack(self, quiet=False):
        r = self.res
        if not r or not r.get("mech"):
            if not quiet:
                messagebox.showinfo("Cracking risk", "Needs thermo-mechanical results (enable mechanics in tab 4).")
            return
        try:
            cfg = self.get_config()
            rep_m = r.get("micro_report")
            mode = (rep_m or {}).get("composition", {}).get("clad (diluted)", {}).get("solidification_mode", "AF")
            sy = float(Material(cfg["material"]).sy(cfg["environment"]["T_ambient_C"] + K0)) / 1e6
            fields, rep = cracking.compute(r["mech"], cfg["cracking"], mode, sy, r.get("mgrid"),
                                           family=cfg["material"].get("family", "steel"))
        except Exception as e:
            if not quiet:
                messagebox.showerror("Cracking risk", str(e))
            return
        r["mech"].update(fields)
        self._update_field_list()
        self.cr_txt.delete("1.0", "end")
        self.cr_txt.insert("1.0", cracking.report_text(rep))
        fig = self.fig_cr
        fig.clear()
        ax = fig.add_subplot(111)
        names = list(rep["mechanisms"].keys())
        vals = [rep["mechanisms"][n]["p99_index"] for n in names]
        vmax = [rep["mechanisms"][n]["max_index"] for n in names]
        cols = ["#d7191c" if v >= 1 else "#fdae61" if v >= 0.5 else "#1a9641" for v in vals]
        ax.barh(names, vals, color=cols)
        ax.axvline(0.5, color="#fdae61", ls="--", lw=1)
        ax.axvline(1.0, color="#d7191c", ls="--", lw=1)
        ax.scatter(vmax, range(len(vmax)), marker="|", s=300, color="k", zorder=3, label="maximum")
        for i, v in enumerate(vals):
            ax.text(v, i, f" {v:.2f}", va="center", fontsize=9)
        ax.legend(fontsize=8, loc="lower right")
        ax.set_xlabel("risk index: bar = 99th percentile, | = maximum   (<0.5 low, 0.5-1 moderate, >1 high)", fontsize=8)
        ax.set_title("Process cracking risk", fontsize=10)
        ax.invert_yaxis()
        ax.set_xlim(0, max(1.3, max(vmax) * 1.15))
        fig.tight_layout()
        self.can_cr.draw()
        folder = r.get("folder")
        if folder and os.path.isdir(folder):
            try:
                with open(os.path.join(folder, "cracking_report.txt"), "w") as fh:
                    fh.write(cracking.report_text(rep) + "\n")
            except OSError:
                pass

    def _tab_phases(self, nb):
        fr = ttk.Frame(nb)
        nb.add(fr, text="9  Phases")
        left = ttk.Frame(fr, padding=8)
        left.pack(side="left", fill="y")
        pf = ttk.LabelFrame(left, text="Phase kinetics (indicative presets: calibrate)", padding=6)
        pf.pack(fill="x")
        self._form(pf, PHASE_PARAMS)
        qf = ttk.LabelFrame(left, text=("Precipitates (one per line): name nose_C t01_s width_C solvus_C "
                                         "n basis amount sensitizing"), padding=4)
        qf.pack(fill="x", pady=4)
        self.prec_txt = tk.Text(qf, height=5, width=60, font=("Consolas", 9))
        self.prec_txt.pack(fill="x")
        ttk.Label(qf, foreground="#555", text=("basis: fixed (amount = max %), second_phase (amount = conversion "
                                               "per unit), carbon (from C)")).pack(anchor="w")
        b = ttk.Frame(left)
        b.pack(fill="x", pady=6)
        ttk.Button(b, text="Compute / update phases", style="Accent.TButton",
                   command=self.compute_phases).pack(side="left", fill="x", expand=True)
        ttk.Button(b, text="Defaults", command=self.reset_phases).pack(side="left", padx=4)
        ttk.Label(left, foreground="#555", justify="left", text=(
            "Matrix / second phase / precipitates follow the alloy (tab 3).\n"
            "Chemistry comes from tab 7. Kinetic constants and the heat\n"
            "treatment can be changed without re-running; the thermal history\n"
            "of every cell is already integrated in the results.\n"
            "Maps: Results tab -> <phase>_pct, sensitized, zone_..., t85_s\n"
            "(t8/5 = cooling time 800->500 C, e.g. for a carbon-steel HAZ).")).pack(anchor="w")
        right = ttk.Frame(fr)
        right.pack(side="left", fill="both", expand=True)
        self.fig_ph = Figure(figsize=(7, 3.4), dpi=100)
        self.can_ph = FigureCanvasTkAgg(self.fig_ph, right)
        self.can_ph.get_tk_widget().pack(fill="both", expand=True)
        self.ph_txt = tk.Text(right, wrap="none", height=18, font=("Consolas", 9))
        self.ph_txt.pack(fill="x")

    def reset_phases(self):
        cfg = self.get_config()
        cfg["phases"] = phases.default_phases()
        self.set_config(cfg)

    def compute_phases(self, quiet=False):
        r = self.res
        f = (r or {}).get("fields", {})
        if not r or "phase_Xd" not in f:
            if not quiet:
                messagebox.showinfo("Phases", "Needs results from version 1.3 or later (re-run the simulation).")
            return
        try:
            cfg = self.get_config()
            mp = cfg["microstructure"]
            D = (r.get("micro_report") or {}).get("dilution_used", 0.0)
            cc = micro.mix(mp["powder"], mp["substrate"], D)
            sc = {e: float(mp["substrate"].get(e, 0)) for e in micro.ELEMENTS}
            act = np.isfinite(np.asarray(f["T_final_C"], float))
            pp = cfg["phases"]
            nprec = len(pp["precipitates"])
            if any(f"phase_Xp{i}" not in f for i in range(nprec)):
                raise ValueError("The precipitate list differs from the one used in the run: re-run the simulation.")
            Xp = np.stack([np.asarray(f[f"phase_Xp{i}"], float) for i in range(nprec)]) if nprec else \
                np.zeros((0,) + np.shape(f["phase_Xd"]))
            fam = cfg["material"].get("family", "steel")
            sub_mat = cfg.get("substrate_material") or cfg["material"]
            sp0 = (np.nan_to_num(f.get("laves_pct_as_solidified", 0.0)) if fam == "nickel" else phases.schoefer(cc))
            fields, rep = phases.compute(f["phase_Xd"], Xp, np.nan_to_num(f["T_peak_C"]), f["substrate"],
                                         f["deposited"], act, pp, sp0, cc, sc, sub_mat["T_liquidus_C"],
                                         substrate_modelled=(sub_mat.get("family", "steel") == fam),
                                         t85=f.get("phase_t85"))
        except Exception as e:
            if not quiet:
                messagebox.showerror("Phases", str(e))
            return
        f.update(fields)
        self._update_field_list()
        self.ph_txt.delete("1.0", "end")
        self.ph_txt.insert("1.0", phases.report_text(rep))
        fig = self.fig_ph
        fig.clear()
        ax = fig.add_subplot(111)
        zones = list(rep["zones"].keys())
        bottom = np.zeros(len(zones))
        zones = [z for z in zones if rep["zones"][z].get("modelled", True)]
        bottom = np.zeros(len(zones))
        cols = ["#d7191c", "#1a1a1a", "#7b3294", "#008837", "#fdae61"]
        items = [("second_phase_pct", rep["second_phase"], "#2c7bb6")] + \
            [(f"{n}_pct", n, cols[i % len(cols)]) for i, n in enumerate(rep["precipitates"])]
        for key, lab, col in items:
            v = np.array([rep["zones"][z][key] for z in zones])
            ax.barh(zones, v, left=bottom, color=col, label=lab)
            bottom += v
        for i, z in enumerate(zones):
            ax.text(bottom[i], i, f"  {rep['zones'][z]['matrix_pct']:.2f} % {rep['matrix']}", va="center", fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, max((bottom.max() if len(bottom) else 0) * 1.6, 1.0))
        ax.set_xlabel("mean phase fraction other than the matrix [%]")
        ax.set_title("Phases per zone" + ("" if rep["pwht"] == "none" else f"  (after PWHT {rep['pwht']})"), fontsize=10)
        ax.legend(fontsize=8, loc="lower right")
        fig.tight_layout()
        self.can_ph.draw()
        folder = r.get("folder")
        if folder and os.path.isdir(folder):
            try:
                with open(os.path.join(folder, "phases_report.txt"), "w") as fh:
                    fh.write(phases.report_text(rep) + "\n")
            except OSError:
                pass

    # ================================================================ surrogate
    def _tab_surrogate(self, nb):
        fr = ttk.Frame(nb)
        nb.add(fr, text="10  Surrogate")
        self.sur = None
        left = ttk.Frame(fr, padding=6)
        left.pack(side="left", fill="y")
        pf = ttk.LabelFrame(left, text="1  Parameters and ranges", padding=4)
        pf.pack(fill="x")
        self.sp_vars = {}
        ttk.Label(pf, text="use").grid(row=0, column=0)
        ttk.Label(pf, text="min").grid(row=0, column=2)
        ttk.Label(pf, text="max").grid(row=0, column=3)
        for r, (k, (sec, key, lab, rng)) in enumerate(SG.PARAMS.items(), start=1):
            u = tk.BooleanVar(value=k in ("power_W", "speed_factor", "absorptivity", "preheat_C"))
            lo, hi = tk.StringVar(value=f"{rng[0]:g}"), tk.StringVar(value=f"{rng[1]:g}")
            ttk.Checkbutton(pf, variable=u).grid(row=r, column=0)
            ttk.Label(pf, text=lab).grid(row=r, column=1, sticky="w")
            ttk.Entry(pf, textvariable=lo, width=7).grid(row=r, column=2, padx=2)
            ttk.Entry(pf, textvariable=hi, width=7).grid(row=r, column=3, padx=2)
            self.sp_vars[k] = (u, lo, hi)
        ff = ttk.LabelFrame(left, text="2  Training runs (fidelity)", padding=4)
        ff.pack(fill="x", pady=4)
        self.sg_n = tk.StringVar(value="24")
        self.sg_dx = tk.StringVar(value="1.0")
        self.sg_mech = tk.BooleanVar(value=False)
        self.sg_workers = tk.StringVar(value=str(max(1, min(4, (os.cpu_count() or 2) // 2))))
        for r, (lab, var) in enumerate((("Number of runs (8-10 x parameters)", self.sg_n),
                                        ("Cell size dx for training [mm]", self.sg_dx),
                                        ("Parallel workers", self.sg_workers))):
            ttk.Label(ff, text=lab).grid(row=r, column=0, sticky="w")
            ttk.Entry(ff, textvariable=var, width=8).grid(row=r, column=1)
        ttk.Checkbutton(ff, text="include mechanics (distortion, stress, cracking)", variable=self.sg_mech).grid(
            row=3, column=0, columnspan=2, sticky="w")
        bf = ttk.Frame(left)
        bf.pack(fill="x", pady=2)
        self.sg_run_btn = ttk.Button(bf, text="Run training + train surrogate", style="Accent.TButton",
                                     command=self.sg_run)
        self.sg_run_btn.pack(fill="x")
        b2 = ttk.Frame(left)
        b2.pack(fill="x", pady=2)
        ttk.Button(b2, text="Stop", command=self.stop).pack(side="left")
        ttk.Button(b2, text="Load model...", command=self.sg_load).pack(side="left", padx=2)
        ttk.Button(b2, text="Save model...", command=self.sg_save).pack(side="left", padx=2)
        ttk.Button(b2, text="Export CSV...", command=self.sg_csv).pack(side="left", padx=2)
        self.sg_bar = ttk.Progressbar(left, maximum=1000)
        self.sg_bar.pack(fill="x", pady=2)
        self.sg_status = ttk.Label(left, text="no surrogate", foreground="#555", wraplength=330, justify="left")
        self.sg_status.pack(anchor="w")
        # ---- prediction panel
        mid = ttk.LabelFrame(fr, text="3  Instant prediction (mean +/- 2 sigma)", padding=4)
        mid.pack(side="left", fill="y", padx=4)
        self.sg_sliders = ttk.Frame(mid)
        self.sg_sliders.pack(fill="x")
        self.sg_tree = ttk.Treeview(mid, columns=("v", "u", "q"), show="tree headings", height=24)
        self.sg_tree.heading("#0", text="output")
        self.sg_tree.heading("v", text="predicted")
        self.sg_tree.heading("u", text="+/- 2 sigma")
        self.sg_tree.heading("q", text="Q2 (LOO)")
        self.sg_tree.column("#0", width=215)
        for c in ("v", "u", "q"):
            self.sg_tree.column(c, width=62, anchor="e")
        self.sg_tree.pack(fill="both", expand=True, pady=4)
        # ---- analysis panel
        right = ttk.Frame(fr)
        right.pack(side="left", fill="both", expand=True)
        cf = ttk.Frame(right, padding=2)
        cf.pack(fill="x")
        self.sg_out = tk.StringVar(); self.sg_px = tk.StringVar(); self.sg_py = tk.StringVar()
        ttk.Label(cf, text="output").grid(row=0, column=0, sticky="w")
        self.sg_out_cb = ttk.Combobox(cf, textvariable=self.sg_out, width=40, state="readonly")
        self.sg_out_cb.grid(row=0, column=1, columnspan=3, sticky="w")
        ttk.Label(cf, text="x").grid(row=1, column=0, sticky="w")
        self.sg_px_cb = ttk.Combobox(cf, textvariable=self.sg_px, width=15, state="readonly")
        self.sg_px_cb.grid(row=1, column=1, sticky="w")
        ttk.Label(cf, text="y").grid(row=1, column=2)
        self.sg_py_cb = ttk.Combobox(cf, textvariable=self.sg_py, width=15, state="readonly")
        self.sg_py_cb.grid(row=1, column=3, sticky="w")
        bb = ttk.Frame(cf)
        bb.grid(row=2, column=0, columnspan=4, sticky="w", pady=2)
        for i, (t, c) in enumerate((("Process map", self.sg_map), ("Sensitivity", self.sg_sobol),
                                    ("Parity (LOO)", self.sg_parity), ("Optimize", self.sg_opt))):
            ttk.Button(bb, text=t, command=c).grid(row=0, column=i, padx=1)
        ttk.Label(cf, foreground="#555", text=("Constraints / objective (one per line):  output <= value,  "
                                               "output >= value,  min|max output")).grid(
            row=3, column=0, columnspan=4, sticky="w")
        self.sg_con = tk.Text(cf, width=60, height=3, font=("Consolas", 9))
        self.sg_con.grid(row=4, column=0, columnspan=4, sticky="w")
        self.sg_con.insert("1.0", "dilution_mid_section >= 0.05\ndilution_mid_section <= 0.15\n"
                                  "max cooling_rate_at_solidus_median_K_per_s")
        self.fig_sg = Figure(figsize=(6, 4.5), dpi=100)
        self.can_sg = FigureCanvasTkAgg(self.fig_sg, right)
        self.can_sg.get_tk_widget().pack(fill="both", expand=True)

    def _sg_ranges(self):
        rng = {}
        for k, (u, lo, hi) in self.sp_vars.items():
            if u.get():
                a, b = float(lo.get()), float(hi.get())
                if b <= a:
                    raise ValueError(f"Range of {k}: max must be > min")
                rng[k] = (a, b)
        if not rng:
            raise ValueError("Select at least one parameter.")
        return rng

    def sg_run(self):
        if self.thread and self.thread.is_alive():
            return
        try:
            cfg = self.get_config()
            if not cfg["gcode_file"] or not os.path.isfile(cfg["gcode_file"]):
                raise ValueError("Select a G-code file first (tab 1).")
            rng = self._sg_ranges()
            n = int(self.sg_n.get()); dx = float(self.sg_dx.get()); w = int(self.sg_workers.get())
        except Exception as e:
            messagebox.showerror("Surrogate", str(e))
            return
        fid = {"dx_mm": dx, "enable_mechanics": bool(self.sg_mech.get()),
               "mech_coarsen": 1 if dx >= 0.9 else cfg["numerics"]["mech_coarsen"]}
        self.cancel_flag = False
        self.sg_run_btn.config(state="disabled")
        proj = self.project_path or ""

        def work():
            try:
                keys, X = SG.design(rng, n, seed=0)
                self.q.put(("log", f"Surrogate: {n} runs of {', '.join(keys)} at dx = {dx} mm, mechanics "
                                   f"{'on' if fid['enable_mechanics'] else 'off'}, {w} workers"))
                res = SG.run_design(cfg, keys, X, fid, workers=w,
                                    progress=lambda f, m: self.q.put(("sgprog", f * 0.9, m)),
                                    cancel=lambda: self.cancel_flag, log=lambda m: self.q.put(("log", m)))
                self.q.put(("sgprog", 0.92, "training Gaussian processes..."))
                sur = SG.Surrogate.from_runs(keys, rng, X, res, base_project=proj, fidelity=fid)
                keep = [o for o in sur.outputs if o in SG.DEFAULT_OUTPUTS or o.startswith(
                    ("phases.zones.clad.", "microstructure.laves", "microstructure.Fe_in"))]
                sur.outputs = keep
                sur.train(log=lambda m: self.q.put(("log", m)))
                self.q.put(("sgdone", sur))
            except KeyboardInterrupt:
                self.q.put(("sgerr", "stopped by user"))
            except Exception as e:
                self.q.put(("sgerr", f"{e}\n{traceback.format_exc()}"))

        self.thread = threading.Thread(target=work, daemon=True)
        self.thread.start()

    def _sg_ready(self, sur):
        self.sur = sur
        self.sg_run_btn.config(state="normal")
        self.sg_bar["value"] = 1000
        good = sum(1 for o in sur.outputs if sur.metrics[o]["LOO_Q2"] >= 0.8)
        self.sg_status.config(text=f"surrogate: {len(sur.X)} runs, {len(sur.keys)} parameters, {len(sur.outputs)} "
                                   f"outputs ({good} with Q2 >= 0.8). Fidelity: {sur.fidelity}")
        self.sg_out_cb.config(values=sur.outputs)
        self.sg_px_cb.config(values=sur.keys)
        self.sg_py_cb.config(values=sur.keys)
        self.sg_out.set("dilution_mid_section" if "dilution_mid_section" in sur.outputs else sur.outputs[0])
        self.sg_px.set(sur.keys[0])
        self.sg_py.set(sur.keys[1] if len(sur.keys) > 1 else sur.keys[0])
        for w_ in self.sg_sliders.winfo_children():
            w_.destroy()
        self.sg_x = []
        for i, k in enumerate(sur.keys):
            ttk.Label(self.sg_sliders, text=SG.PARAMS[k][2]).grid(row=i, column=0, sticky="w")
            v = tk.DoubleVar(value=0.5 * (sur.lo[i] + sur.hi[i]))
            sc = tk.Scale(self.sg_sliders, from_=sur.lo[i], to=sur.hi[i], variable=v, orient="horizontal",
                          resolution=(sur.hi[i] - sur.lo[i]) / 200, length=150, command=lambda e: self.sg_predict())
            sc.grid(row=i, column=1)
            self.sg_x.append(v)
        self.sg_predict()
        self.sg_parity()

    def sg_predict(self):
        if not self.sur:
            return
        x = np.array([v.get() for v in self.sg_x])
        pred = self.sur.predict(x)
        self.sg_tree.delete(*self.sg_tree.get_children())
        for o in self.sur.outputs:
            m, s = pred[o]
            q = self.sur.metrics[o]["LOO_Q2"]
            tag = "bad" if q < 0.5 else ""
            self.sg_tree.insert("", "end", text=o, values=(f"{m[0]:.4g}", f"{2*s[0]:.3g}", f"{q:.2f}"), tags=(tag,))
        self.sg_tree.tag_configure("bad", foreground="#b00")

    def _sg_x0(self):
        return np.array([v.get() for v in self.sg_x])

    def sg_map(self):
        if not self.sur:
            return
        s = self.sur
        ix, iy = s.keys.index(self.sg_px.get()), s.keys.index(self.sg_py.get())
        if ix == iy:
            messagebox.showinfo("Process map", "Choose two different parameters for x and y.")
            return
        o = self.sg_out.get()
        GX, GY, M, SD, P = s.grid2d(ix, iy, o, self._sg_x0())
        fig = self.fig_sg
        fig.clear()
        ax = fig.add_subplot(111)
        cs = ax.contourf(GX, GY, M, 20, cmap="viridis")
        fig.colorbar(cs, ax=ax, label=o)
        cons, _ = self._sg_parse()
        ok = np.ones(len(P), bool)
        for oc, op, v in cons:
            pv = s.gps[oc].predict(s.u(P), False)
            ok &= (pv <= v) if op == "<=" else (pv >= v)
        if cons:
            ax.contourf(GX, GY, (~ok).reshape(M.shape).astype(float), levels=[0.5, 1.5], colors="white", alpha=0.55)
            ax.contour(GX, GY, ok.reshape(M.shape).astype(float), levels=[0.5], colors="red", linewidths=1.5)
        ax.scatter(s.X[:, ix], s.X[:, iy], c="k", s=10, marker="x", label="training runs")
        ax.set_xlabel(SG.PARAMS[s.keys[ix]][2]); ax.set_ylabel(SG.PARAMS[s.keys[iy]][2])
        ax.set_title(f"{o}  (other parameters at slider values)" +
                     ("\nred line / unshaded = feasible window for the constraints" if cons else ""), fontsize=9)
        ax.legend(fontsize=7, loc="upper right")
        fig.tight_layout()
        self.can_sg.draw()

    def sg_sobol(self):
        if not self.sur:
            return
        o = self.sg_out.get()
        S1, ST = self.sur.sobol(o)
        fig = self.fig_sg
        fig.clear()
        ax = fig.add_subplot(111)
        yk = np.arange(len(self.sur.keys))
        ax.barh(yk - 0.2, S1, 0.4, label="first order S1", color="#2c7bb6")
        ax.barh(yk + 0.2, ST, 0.4, label="total ST", color="#fdae61")
        ax.set_yticks(yk, [SG.PARAMS[k][2] for k in self.sur.keys], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xlabel("Sobol sensitivity index")
        ax.set_title(f"Global sensitivity of {o}", fontsize=10)
        ax.legend(fontsize=8)
        fig.tight_layout()
        self.can_sg.draw()

    def sg_parity(self):
        if not self.sur:
            return
        o = self.sg_out.get()
        y = self.sur.Y[o]
        yl = self.sur.gps[o].loo()
        fig = self.fig_sg
        fig.clear()
        ax = fig.add_subplot(111)
        ax.scatter(y, yl, s=18, color="#2c7bb6")
        lo, hi = min(y.min(), yl.min()), max(y.max(), yl.max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
        m = self.sur.metrics[o]
        ax.set_xlabel(f"CladSim: {o}"); ax.set_ylabel("surrogate (leave-one-out)")
        ax.set_title(f"Validation: Q2 = {m['LOO_Q2']:.3f}, RMSE = {m['LOO_RMSE']:.3g}", fontsize=10)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        self.can_sg.draw()

    def _sg_parse(self):
        cons, obj = [], None
        for line in self.sg_con.get("1.0", "end").splitlines():
            q = line.split()
            if len(q) == 3 and q[1] in ("<=", ">="):
                if q[0] not in self.sur.outputs:
                    raise ValueError(f"Unknown output in constraint: {q[0]}")
                cons.append((q[0], q[1], float(q[2])))
            elif len(q) == 2 and q[0] in ("min", "max"):
                if q[1] not in self.sur.outputs:
                    raise ValueError(f"Unknown output in objective: {q[1]}")
                obj = (q[1], q[0])
        return cons, obj

    def sg_opt(self):
        if not self.sur:
            return
        try:
            cons, obj = self._sg_parse()
        except Exception as e:
            messagebox.showerror("Optimize", str(e))
            return
        if obj is None:
            obj = (self.sg_out.get(), "min")
        x, pred, feas = self.sur.optimize(obj[0], obj[1], cons)
        for v, xi in zip(self.sg_x, x):
            v.set(float(xi))
        self.sg_predict()
        self.sg_map()
        msg = ("Optimum (" + ("feasible" if feas else "NOT feasible: constraints cannot all be met in the ranges") +
               f") for {obj[1]} {obj[0]}:\n" + "\n".join(f"  {SG.PARAMS[k][2]} = {xi:.4g}" for k, xi in
                                                          zip(self.sur.keys, x)) +
               f"\n\npredicted {obj[0]} = {pred[obj[0]][0][0]:.4g} +/- {2*pred[obj[0]][1][0]:.2g}\n\n"
               "Sliders set to the optimum. Verify with a full CladSim run (tabs 2 and 5).")
        self.q.put(("log", msg))
        messagebox.showinfo("Optimize", msg)

    def sg_save(self):
        if not self.sur:
            return
        p = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("CladSim surrogate", "*.json")])
        if p:
            self.sur.save(p)

    def sg_load(self):
        p = filedialog.askopenfilename(filetypes=[("CladSim surrogate", "*.json")])
        if p:
            try:
                self._sg_ready(SG.Surrogate.load(p))
            except Exception as e:
                messagebox.showerror("Surrogate", str(e))

    def sg_csv(self):
        if not self.sur:
            return
        p = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if p:
            self.sur.save_csv(p)

    def _text_window(self, title, txt):
        w = tk.Toplevel(self)
        w.title(title)
        t = tk.Text(w, width=90, height=40, font=("Consolas", 10))
        t.insert("1.0", txt)
        t.config(state="disabled")
        t.pack(fill="both", expand=True)

    # ------------------------------------------------------------ config
    def set_config(self, cfg):
        self.cfg = copy.deepcopy(cfg)
        self.gcode_var.set(cfg.get("gcode_file", ""))
        name = cfg["material"].get("name", "AISI 316L")
        self.alloy_var.set(name if name in ALLOYS else ALLOYS[0])
        self.sub_var.set(cfg.get("substrate_material_name", "same as clad"))
        self.prec_txt.delete("1.0", "end")
        self.prec_txt.insert("1.0", "\n".join(" ".join(str(int(pr[k]) if k == "sensitizing" else pr[k])
                                                        for k in PREC_KEYS) for pr in cfg["phases"]["precipitates"]))
        for (sec, key), (v, kind) in self.vars.items():
            val = cfg[sec][key]
            v.set(bool(val) if kind == "bool" else str(val))
        for key, t in self.tables.items():
            t.delete("1.0", "end")
            t.insert("1.0", "\n".join(f"{a:g}  {b:g}" for a, b in cfg["material"][key]))
        for (part, e), v in self.comp_vars.items():
            v.set(f"{cfg['microstructure'][part].get(e, 0.0):g}")
        self.probe_txt.delete("1.0", "end")
        self.probe_txt.insert("1.0", "\n".join(" ".join(f"{c:g}" for c in p) for p in cfg["numerics"]["probes_mm"]))

    def get_config(self):
        cfg = merge(default_config(), copy.deepcopy(self.cfg))
        cfg["gcode_file"] = self.gcode_var.get().strip()
        sname = self.sub_var.get()
        if sname != cfg.get("substrate_material_name"):
            cfg["substrate_material"] = preset(sname) if sname != "same as clad" else {}
        cfg["substrate_material_name"] = sname
        precs = []
        for line in self.prec_txt.get("1.0", "end").splitlines():
            q = line.split()
            if len(q) >= 9:
                precs.append({"name": q[0], "nose_C": float(q[1]), "t01_s": float(q[2]), "width_C": float(q[3]),
                              "solvus_C": float(q[4]), "n": float(q[5]), "basis": q[6], "amount": float(q[7]),
                              "sensitizing": q[8] in ("1", "True", "true", "yes")})
            elif q:
                raise ValueError(f"Precipitate line needs 9 values: {line!r}")
        cfg["phases"]["precipitates"] = precs
        for (sec, key), (v, kind) in self.vars.items():
            val = v.get()
            try:
                if kind == "float":
                    val = float(val)
                elif kind == "int":
                    val = int(float(val))
                elif kind == "bool":
                    val = bool(val)
            except ValueError:
                raise ValueError(f"Invalid number for '{key}': {val!r}")
            cfg[sec][key] = val
        for key, t in self.tables.items():
            rows = []
            for line in t.get("1.0", "end").splitlines():
                parts = line.replace(",", " ").replace(";", " ").split()
                if len(parts) >= 2:
                    rows.append([float(parts[0]), float(parts[1])])
            if len(rows) < 1:
                raise ValueError(f"Material table '{key}' is empty")
            cfg["material"][key] = rows
        for (part, e), v in self.comp_vars.items():
            try:
                cfg["microstructure"][part][e] = float(v.get() or 0)
            except ValueError:
                raise ValueError(f"Invalid {part} content for {e}: {v.get()!r}")
        pr = []
        for line in self.probe_txt.get("1.0", "end").splitlines():
            parts = line.replace(",", " ").split()
            if len(parts) >= 3:
                pr.append([float(x) for x in parts[:3]])
        cfg["numerics"]["probes_mm"] = pr
        return cfg

    def new_project(self):
        self.project_path = None
        self.set_config(default_config())

    def open_project(self):
        p = filedialog.askopenfilename(filetypes=[("CladSim project", "*.json")])
        if p:
            self.set_config(load_config(p))
            self.project_path = p
            self.title(f"{APP} — {os.path.basename(p)}")

    def save_project(self, as_new=False):
        try:
            cfg = self.get_config()
        except Exception as e:
            messagebox.showerror("Input error", str(e))
            return
        if as_new or not self.project_path:
            p = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("CladSim project", "*.json")])
            if not p:
                return
            self.project_path = p
        save_config(cfg, self.project_path)
        self.title(f"{APP} — {os.path.basename(self.project_path)}")

    def reset_material(self):
        cfg = self.get_config()
        cfg["material"] = preset(self.alloy_var.get())
        self.set_config(cfg)

    def load_alloy(self):
        try:
            cfg = self.get_config()
        except Exception:
            cfg = default_config()
        cfg = apply_alloy(cfg, self.alloy_var.get(), self.sub_var.get())
        self.set_config(cfg)
        self.status.config(text=f"loaded defaults: {self.alloy_var.get()} on {self.sub_var.get()}")

    def plot_material(self):
        try:
            mat = Material(self.get_config()["material"])
        except Exception as e:
            messagebox.showerror("Material", str(e))
            return
        T = np.linspace(293, 1800, 300)
        self.fig_mat.clear()
        items = [("k [W/mK]", mat.k(T)), ("cp [J/kgK]", mat.cp(T)), ("E [GPa]", mat.E(T) / 1e9),
                 ("Yield [MPa]", mat.sy(T) / 1e6), ("CTE [1e-6/K]", mat.alpha(T) * 1e6)]
        for i, (lab, y) in enumerate(items):
            ax = self.fig_mat.add_subplot(1, 5, i + 1)
            ax.plot(T - K0, y, color="#c0392b")
            ax.set_title(lab, fontsize=9)
            ax.set_xlabel("T [C]", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.3)
        self.fig_mat.tight_layout()
        self.can_mat.draw()

    # ----------------------------------------------------------- preview
    def preview(self):
        try:
            cfg = self.get_config()
            tp = load_toolpath(cfg)
            lo, hi, tris = substrate_bounds(cfg)
        except Exception as e:
            messagebox.showerror("Toolpath", f"{e}")
            return
        dep = tp.deposit_segments()
        L = np.linalg.norm(tp.p1 - tp.p0, axis=1)
        zs = np.unique(np.round(tp.p1[dep, 2] * 1e6)) / 1e3 if len(dep) else []
        lh = tp.layer_height()
        info = (f"Interpretation rule : {tp.rule_used}\n"
                f"Segments            : {len(tp)}  (deposition: {len(dep)})\n"
                f"Deposition length   : {L[dep].sum()*1e3:.1f} mm\n"
                f"Process time        : {tp.t_end:.2f} s\n"
                f"Deposition time     : {(tp.t1[dep]-tp.t0[dep]).sum():.2f} s\n"
                f"Layers (distinct Z) : {len(zs)}\n"
                f"Layer height (auto) : {lh*1e3 if lh else float('nan'):.3f} mm\n"
                f"Power range         : {tp.power[dep].min() if len(dep) else 0:.0f} - "
                f"{tp.power[dep].max() if len(dep) else 0:.0f} W\n"
                f"Substrate bbox [mm] : {np.round(lo*1e3,2)} - {np.round(hi*1e3,2)}\n")
        self.tp_info.delete("1.0", "end")
        self.tp_info.insert("1.0", info)
        fig = self.fig_tp
        fig.clear()
        ax = fig.add_subplot(111, projection="3d")
        for i in range(len(tp)):
            if L[i] <= 0:
                continue
            p0, p1 = tp.p0[i] * 1e3, tp.p1[i] * 1e3
            if tp.on[i]:
                ax.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]], color="#d62728", lw=1.6)
            else:
                ax.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]], color="#7f7f7f", lw=0.5, ls=":")
        l, h = lo * 1e3, hi * 1e3
        if tris is not None:
            from mpl_toolkits.mplot3d.art3d import Poly3DCollection
            sel = tris[:: max(1, len(tris) // 4000)] * 1e3
            ax.add_collection3d(Poly3DCollection(sel, alpha=0.25, facecolor="#4a90d9", edgecolor="none"))
        else:
            X = [l[0], h[0]]; Y = [l[1], h[1]]; Z = [l[2], h[2]]
            for z in Z:
                ax.plot([X[0], X[1], X[1], X[0], X[0]], [Y[0], Y[0], Y[1], Y[1], Y[0]], [z] * 5, color="#4a90d9")
            for x in X:
                for y in Y:
                    ax.plot([x, x], [y, y], Z, color="#4a90d9")
        ax.set_xlabel("X [mm]"); ax.set_ylabel("Y [mm]"); ax.set_zlabel("Z [mm]")
        ax.set_title("Toolpath (red = laser on) and substrate")
        try:
            pts = np.vstack([tp.p0 * 1e3, tp.p1 * 1e3, l[None], h[None]])
            ax.set_box_aspect(np.ptp(pts, axis=0) + 1e-6)
        except Exception:
            pass
        self.can_tp.draw()

    def estimate(self):
        try:
            cfg = self.get_config()
            tp = load_toolpath(cfg)
            lo, hi, _ = substrate_bounds(cfg)
            dx = cfg["numerics"]["dx_mm"] * 1e-3
            dep = tp.deposit_segments()
            P = np.concatenate([tp.p0[dep], tp.p1[dep]])
            lo2 = np.minimum(lo, P.min(0)); hi2 = np.maximum(hi, P.max(0))
            n = np.ceil((hi2 - lo2) / dx).astype(int)
            ncell = int(np.prod(n))
            c = cfg["numerics"]["mech_coarsen"]
            nel = ncell // c ** 3
            mat = Material(cfg["material"])
            dt = 0.9 * dx * dx * mat.rhocp_min / (6 * mat.k_max)
            steps = tp.t1[dep].max() / dt
            self.cost_lbl.config(text=f"Thermal grid ≈ {n[0]}×{n[1]}×{n[2]} = {ncell:,} cells\n"
                                      f"Explicit steps ≈ {steps:,.0f} (dt ≈ {dt*1e3:.2f} ms)\n"
                                      f"Mechanical elements ≈ {nel:,} (size {c*dx*1e3:.2f} mm)")
        except Exception as e:
            self.cost_lbl.config(text=f"Cannot estimate: {e}")

    # --------------------------------------------------------------- run
    def log(self, msg):
        self.q.put(("log", msg))

    def run(self):
        if self.thread and self.thread.is_alive():
            return
        try:
            cfg = self.get_config()
        except Exception as e:
            messagebox.showerror("Input error", str(e))
            return
        if not cfg["gcode_file"] or not os.path.isfile(cfg["gcode_file"]):
            messagebox.showerror("Input error", "Please select a G-code file (tab 1).")
            return
        out = cfg["output"]["folder"]
        if not os.path.isabs(out):
            base = os.path.dirname(self.project_path) if self.project_path else os.path.dirname(cfg["gcode_file"])
            cfg["output"]["folder"] = os.path.join(base, out)
        self.cancel_flag = False
        self.log_txt.delete("1.0", "end")
        self.run_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.nb.select(4)

        def work():
            try:
                sim = Simulation(cfg, progress=lambda f, m="": self.q.put(("prog", f, m)), log=self.log,
                                 cancel=lambda: self.cancel_flag)
                sim.run()
                sim.save()
                self.q.put(("done", sim))
            except Cancelled:
                self.q.put(("stopped",))
            except Exception as e:
                self.q.put(("error", f"{e}\n\n{traceback.format_exc()}"))

        self.thread = threading.Thread(target=work, daemon=True)
        self.thread.start()

    def stop(self):
        self.cancel_flag = True
        self.status.config(text="stopping...")

    def _poll(self):
        try:
            while True:
                item = self.q.get_nowait()
                kind = item[0]
                if kind == "log":
                    self.log_txt.insert("end", item[1] + "\n")
                    self.log_txt.see("end")
                elif kind == "prog":
                    self.pbar["value"] = item[1] * 1000
                    self.status.config(text=item[2])
                elif kind == "done":
                    self._finish()
                    self.sim = item[1]
                    self.res = self._results_from_sim(item[1])
                    self._results_ready()
                    try:
                        self.compute_micro()
                        self.compute_crack(quiet=True)
                        self.compute_phases(quiet=True)
                    except Exception:
                        pass
                    self.log_txt.insert("end", "\nSUMMARY\n" + json.dumps(item[1].summary, indent=2) + "\n")
                    self.log_txt.see("end")
                elif kind == "sgprog":
                    self.sg_bar["value"] = item[1] * 1000
                    self.sg_status.config(text=item[2])
                elif kind == "sgdone":
                    self._sg_ready(item[1])
                elif kind == "sgerr":
                    self.sg_run_btn.config(state="normal")
                    self.sg_status.config(text="surrogate: " + item[1][:300])
                    self.log_txt.insert("end", "\nSURROGATE ERROR: " + item[1])
                elif kind == "stopped":
                    self._finish()
                    self.status.config(text="stopped by user")
                elif kind == "error":
                    self._finish()
                    self.status.config(text="error")
                    self.log_txt.insert("end", "\nERROR: " + item[1])
                    messagebox.showerror("Simulation error", item[1][:1500])
        except queue.Empty:
            pass
        self.after(150, self._poll)

    def _finish(self):
        self.run_btn.config(state="normal")
        self.stop_btn.config(state="disabled")

    def open_folder(self):
        folder = (self.res or {}).get("folder") or self.get_config()["output"]["folder"]
        if not os.path.isdir(folder):
            messagebox.showinfo("Output", f"Folder does not exist yet:\n{folder}")
            return
        if sys.platform.startswith("win"):
            os.startfile(folder)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", folder])
        else:
            subprocess.Popen(["xdg-open", folder])

    # ----------------------------------------------------------- results
    def _results_from_sim(self, sim):
        r = {"folder": sim.cfg["output"]["folder"], "tgrid": sim.grid.to_dict(),
             "snap_t": np.array(sim.snap_t), "snaps": sim.snaps, "probe_t": np.array(sim.probe_t),
             "probe_T": np.array(sim.probe_T), "probe_names": list(sim.probe_names),
             "melt_pool": np.array(sim.mp), "summary": sim.summary, "fields": sim.thermal_fields(), "mech": {}}
        if sim.mech is not None:
            r["mech"] = sim.mech.element_fields()
            r["mgrid"] = {"origin": sim.grid.origin.tolist(), "dx": sim.mech.h, "shape": list(sim.mech.eshape)}
            r["mech_history"] = np.array(sim.mech.history)
        return r

    def load_results_dialog(self):
        p = filedialog.askopenfilename(filetypes=[("CladSim results", "results.npz *.npz")])
        if not p:
            return
        d = np.load(p, allow_pickle=False)
        cu = os.path.join(os.path.dirname(p), "config_used.json")
        if os.path.isfile(cu):
            try:
                self.set_config(load_config(cu))
            except Exception:
                pass
        r = {"folder": os.path.dirname(p), "tgrid": json.loads(str(d["grid"])), "snap_t": d["snap_t"],
             "snaps": list(d["snaps"]), "probe_t": d["probe_t"], "probe_T": d["probe_T"],
             "probe_names": [str(x) for x in d["probe_names"]], "melt_pool": d["melt_pool"],
             "summary": json.loads(str(d["summary"])), "fields": {}, "mech": {}}
        for k in d.files:
            if not k.startswith("mech_") and k != "snaps" and d[k].ndim == 3:
                r["fields"][k] = d[k]
        for k in d.files:
            if k.startswith("mech_") and k != "mech_history":
                r["mech"][k[5:]] = d[k]
        if "mgrid" in d.files and r["mech"]:
            r["mgrid"] = json.loads(str(d["mgrid"]))
        if "mech_history" in d.files:
            r["mech_history"] = d["mech_history"]
        self.res = r
        self._results_ready()
        try:
            self.compute_micro()
            self.compute_crack(quiet=True)
            self.compute_phases(quiet=True)
        except Exception:
            pass

    def _results_ready(self):
        self._update_field_list()
        n = max(len(self.res["snap_t"]) - 1, 0)
        self.time_scale.config(to=n)
        self.time_scale.set(n)
        self.pos_scale.set(0.5)
        self.nb.select(5)
        self.draw_slice()

    def _plane_changed(self):
        self.draw_slice()

    def _field(self):
        r = self.res
        name = self.field_var.get()
        if name.startswith("T (snapshot)"):
            i = int(self.time_scale.get())
            i = min(i, len(r["snaps"]) - 1)
            self.time_lbl.config(text=f"t = {r['snap_t'][i]:.2f} s  ({i+1}/{len(r['snaps'])})")
            return np.asarray(r["snaps"][i], float), r["tgrid"], "T [C]"
        if name in r["mech"]:
            return np.asarray(r["mech"][name], float), r["mgrid"], name
        return np.asarray(r["fields"][name], float), r["tgrid"], name

    def draw_slice(self):
        if not self.res:
            return
        a, g, name = self._field()
        o = np.array(g["origin"]) * 1e3
        d = g["dx"] * 1e3
        sh = a.shape
        plane = self.plane_var.get()
        f = float(self.pos_scale.get())
        ax_n = {"XY": 2, "XZ": 1, "YZ": 0}[plane]
        idx = min(int(f * sh[ax_n]), sh[ax_n] - 1)
        coord = o[ax_n] + (idx + 0.5) * d
        self.pos_lbl.config(text=f"{'XYZ'[ax_n]} = {coord:.2f} mm")
        if plane == "XY":
            s = a[:, :, idx].T; ext = [o[0], o[0] + sh[0] * d, o[1], o[1] + sh[1] * d]; xl, yl = "X", "Y"
        elif plane == "XZ":
            s = a[:, idx, :].T; ext = [o[0], o[0] + sh[0] * d, o[2], o[2] + sh[2] * d]; xl, yl = "X", "Z"
        else:
            s = a[idx, :, :].T; ext = [o[1], o[1] + sh[1] * d, o[2], o[2] + sh[2] * d]; xl, yl = "Y", "Z"
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        cmap = "inferno" if name.startswith("T") else ("coolwarm" if name[0] in "su" and name != "u_mag_mm" else "viridis")
        kw = {}
        if cmap == "coolwarm":
            m = np.nanmax(np.abs(s)) if np.isfinite(s).any() else 1
            kw = {"vmin": -m, "vmax": m}
        if name == "deposited":
            cmap = "Greys"
        if name.startswith(("morphology", "CET")):
            from matplotlib.colors import ListedColormap
            cmap = ListedColormap(["#2c7bb6", "#fdae61", "#d7191c"])
            kw = {"vmin": -0.5, "vmax": 2.5}
        if name == "primary_spacing_um":
            cmap = "viridis_r"
        if name.startswith("zone_"):
            from matplotlib.colors import ListedColormap
            cmap = ListedColormap(["#bdbdbd", "#fdae61", "#d7191c", "#2c7bb6"])
            kw = {"vmin": -0.5, "vmax": 3.5}
        if name.endswith("_pct") and name not in ("primary_spacing_um",) and not name.startswith(("austenite", "gamma_pct")):
            cmap = "magma_r"
        if name == "sensitized":
            cmap, kw = "Reds", {"vmin": 0, "vmax": 1}
        if name.endswith("_index"):
            cmap, kw = "RdYlGn_r", {"vmin": 0.0, "vmax": 2.0}
        im = ax.imshow(s, origin="lower", extent=ext, cmap=cmap, aspect="equal", interpolation="nearest", **kw)
        if name.startswith("T") or name == "T_peak_C":
            fz = self.res["fields"].get("T_peak_C")
            if fz is not None and g is self.res["tgrid"]:
                Tl = self.get_config()["material"]["T_liquidus_C"]
                fs = fz[:, :, idx].T if plane == "XY" else (fz[:, idx, :].T if plane == "XZ" else fz[idx, :, :].T)
                try:
                    ax.contour(np.nan_to_num(fs, nan=0), levels=[Tl], colors="cyan", linewidths=0.8, extent=ext,
                               origin="lower")
                except Exception:
                    pass
        cb = self.fig.colorbar(im, ax=ax, shrink=0.8, label=name)
        if name.startswith("morphology"):
            cb.set_ticks([0, 1, 2]); cb.set_ticklabels(["planar", "cellular", "dendritic"])
        elif name.startswith("CET"):
            cb.set_ticks([0, 1, 2]); cb.set_ticklabels(["columnar", "mixed", "equiaxed"])
        elif name.startswith("zone_"):
            cb.set_ticks([0, 1, 2, 3]); cb.set_ticklabels(["base metal", "HAZ", "fusion zone", "clad"])
        ax.set_xlabel(f"{xl} [mm]"); ax.set_ylabel(f"{yl} [mm]")
        ax.set_title(f"{name}   —   {plane} section at {'XYZ'[ax_n]} = {coord:.2f} mm"
                     + ("\n(cyan: fusion boundary, T_peak = liquidus)" if name.startswith("T") else ""), fontsize=10)
        self.fig.tight_layout()
        self.can.draw()

    def draw_probes(self):
        if not self.res:
            return
        r = self.res
        tdep = r["summary"].get("deposition_time_s", r["probe_t"][-1])
        Tl = self.get_config()["material"]["T_liquidus_C"]
        self.fig.clear()
        axs = self.fig.subplots(2, 1)
        for i, n in enumerate(r["probe_names"]):
            m = r["probe_t"] <= tdep * 1.02
            axs[0].plot(r["probe_t"][m], r["probe_T"][m, i], label=n, lw=0.9)
            axs[1].plot(r["probe_t"], r["probe_T"][:, i], label=n, lw=0.9)
        for ax in axs:
            ax.axhline(Tl, color="r", ls="--", lw=0.7)
            ax.set_ylabel("T [C]")
            ax.grid(alpha=0.3)
        axs[0].set_title("Thermal history at probe points — deposition")
        axs[0].legend(fontsize=8, loc="upper right")
        axs[1].set_xscale("log")
        axs[1].set_xlabel("time [s]")
        axs[1].set_title("Full history incl. cooling (log time)", fontsize=10)
        self.fig.tight_layout()
        self.can.draw()

    def draw_meltpool(self):
        if not self.res or len(self.res["melt_pool"]) == 0:
            return
        mp = self.res["melt_pool"]
        self.fig.clear()
        axs = self.fig.subplots(2, 1, sharex=True)
        axs[0].plot(mp[:, 0], mp[:, 1], label="length", lw=0.8)
        axs[0].plot(mp[:, 0], mp[:, 2], label="width", lw=0.8)
        axs[0].plot(mp[:, 0], mp[:, 3], label="depth (from layer top)", lw=0.8)
        axs[0].set_ylabel("mm"); axs[0].legend(fontsize=8); axs[0].grid(alpha=0.3)
        axs[0].set_title("Melt pool (T ≥ liquidus) dimensions")
        axs[1].plot(mp[:, 0], mp[:, 4], color="#c0392b", lw=0.8)
        axs[1].set_ylabel("peak T [C]"); axs[1].set_xlabel("time [s]"); axs[1].grid(alpha=0.3)
        self.fig.tight_layout()
        self.can.draw()

    def draw_distortion(self):
        r = self.res
        if not r or not r.get("mech"):
            messagebox.showinfo("Distortion", "No mechanical results (enable mechanics in tab 4).")
            return
        m = r["mech"]; g = r["mgrid"]
        sc = float(self.scale_var.get() or 1)
        o = np.array(g["origin"]) * 1e3; h = g["dx"] * 1e3
        act = np.isfinite(m["uz_mm"])
        I, J, K = np.nonzero(act)
        X = o[0] + (I + 0.5) * h; Y = o[1] + (J + 0.5) * h; Z = o[2] + (K + 0.5) * h
        self.fig.clear()
        ax1 = self.fig.add_subplot(2, 1, 1)
        jm = int(np.median(J))
        sel = J == jm
        ax1.scatter(X[sel], Z[sel], s=6, c="#cccccc", marker="s", label="undeformed")
        sca = ax1.scatter(X[sel] + sc * m["ux_mm"][act][sel], Z[sel] + sc * m["uz_mm"][act][sel], s=8,
                          c=m["von_Mises_MPa"][act][sel], cmap="jet", marker="s")
        self.fig.colorbar(sca, ax=ax1, label="von Mises [MPa]")
        ax1.set_title(f"Deformed XZ section at Y = {o[1]+(jm+0.5)*h:.1f} mm (displacement x{sc:g})", fontsize=10)
        ax1.set_xlabel("X [mm]"); ax1.set_ylabel("Z [mm]"); ax1.set_aspect("equal", adjustable="datalim")
        ax2 = self.fig.add_subplot(2, 1, 2)
        kb = K.min()
        b = K == kb
        uz = np.full(m["uz_mm"].shape[:2], np.nan)
        uz[I[b], J[b]] = m["uz_mm"][I[b], J[b], kb]
        sh = uz.shape
        im = ax2.imshow(uz.T, origin="lower", extent=[o[0], o[0] + sh[0] * h, o[1], o[1] + sh[1] * h], cmap="coolwarm")
        self.fig.colorbar(im, ax=ax2, label="uz [mm]")
        ax2.set_title("Vertical displacement of the substrate bottom face (after release)", fontsize=10)
        ax2.set_xlabel("X [mm]"); ax2.set_ylabel("Y [mm]")
        self.fig.tight_layout()
        self.can.draw()

    def draw_GR(self):
        r = self.res
        if not r:
            return
        G = np.asarray(r["fields"]["G_K_per_mm"], float).ravel() * 1e3
        R = np.asarray(r["fields"]["R_mm_per_s"], float).ravel() * 1e-3
        ok = np.isfinite(G) & np.isfinite(R) & (G > 0) & (R > 0)
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        if ok.any():
            ax.scatter(G[ok], R[ok], s=4, alpha=0.5, c=np.log10(G[ok] * R[ok]), cmap="viridis")
            gg = np.logspace(np.log10(G[ok].min()) - 0.5, np.log10(G[ok].max()) + 0.5, 50)
            for cr in (1e2, 1e3, 1e4, 1e5):
                ax.plot(gg, cr / gg, "k:", lw=0.6)
                ax.text(gg[-1], cr / gg[-1], f"G·R={cr:g} K/s", fontsize=7)
            ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("G [K/m]"); ax.set_ylabel("R [m/s]")
        ax.set_title("Solidification conditions (each solidified cell)")
        ax.grid(alpha=0.3, which="both")
        self.fig.tight_layout()
        self.can.draw()

    def show_summary(self):
        if self.res:
            self._text_window("Summary", json.dumps(self.res["summary"], indent=2))


def main():
    app = App()
    ex = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples",
                      "example_clad_316L.nc")
    if os.path.isfile(ex) and not app.gcode_var.get():
        app.gcode_var.set(ex)
        try:
            app.preview()
        except Exception:
            pass
    app.mainloop()


if __name__ == "__main__":
    main()
