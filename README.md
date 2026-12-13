<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/cladsim_logo_dark.png">
    <img src="docs/logo/cladsim_logo.png" alt="CladSim" width="520">
  </picture>
</p>

<p align="center"><b>Laser cladding &amp; DED simulation from G-code</b><br>
thermal · distortion · microstructure · phases · cracking · surrogate</p>

Desktop simulator for **laser cladding / DED**. It is driven by the machine **G-code** and a substrate (a block or an STL file), and supports **AISI 316L, Inconel 625 and Inconel 718**, on the same or a dissimilar substrate (316L, IN625, IN718 or S355 steel).

**It predicts:**
- **Thermal:** temperature history, melt pool, penetration, dilution, and G, R and cooling rate at solidification
- **Mechanical:** distortion and residual stress, including springback after unclamping
- **Microstructure:** cell spacing, morphology, columnar/equiaxed grains, ferrite and Laves fraction
- **Phases:** δ-ferrite, σ, carbides, γ″/γ′/δ in every zone, plus a heat-treatment what-if
- **Cracking risk:** solidification, ductility-dip and liquation cracking, and residual-stress indices
- **Surrogate model:** instant predictions, process maps, sensitivity analysis and optimisation

## Install

**Windows:** install Python 3.10–3.13 from [python.org](https://www.python.org/downloads/) and tick *Add python.exe to PATH*. Then unzip CladSim and double-click `install_windows.bat`. Start the program from the desktop shortcut.
To build a standalone `.exe`, run `build_exe_windows.bat`.

**Linux / macOS:**
```bash
./install_linux_mac.sh && ./run_cladsim.sh      # Ubuntu: sudo apt install python3-tk python3-venv
```

**Command line:**
```bash
python run_cladsim.py --cli project.json --out results
```

## Quick start

1. **Material** (tab 3): choose the clad alloy and the substrate, then click **Load alloy defaults**.
2. **Geometry & G-code** (tab 1): load the G-code and set the substrate, then click **Load / preview toolpath**.
3. **Process** (tab 2) and **Numerics** (tab 4): set the power, absorption, heat source, cell size and clamping.
4. **Run** (tab 5), then inspect the results in tabs 6–9.
5. Optional: train a **surrogate** (tab 10) for fast process-window studies.

Examples are in `examples/`.

**G-code conventions:**
- Units are mm, and `F` is in mm/min.
- Z is the top of the layer being deposited, with the substrate top at Z = 0.
- The laser is on via M-codes (default `M3`/`M5`), via `E` extrusion, or on every `G1`.
- Dwells are given by `G4`.

## Outputs

| File | Content |
|---|---|
| `summary.json` | Key results: melt pool, dilution, G/R, distortion, stress, microstructure, phases, cracking |
| `solidification_GR.csv` | G, R, cooling rate, spacing and morphology per cell (for phase-field / CA models) |
| `*_report.txt` | Microstructure, phase and cracking reports |
| `*.vtk` | Fields for ParaView |
| `results.npz` | All results, for reloading in the GUI |

## Model in brief

- **Thermal:** enthalpy finite volume with latent heat, a moving Goldak source and element birth. Explicit (numba) and implicit time stepping.
- **Mechanical:** thermo-elasto-plastic finite elements (B-bar hex8, J2 plasticity, Newton + AMG-CG). Elements are born stress-free from the melt and annealed above T_anneal.
- **Metallurgy:** semi-empirical models (Hunt/Gäumann CET, WRC-1992, Schoefer, Clyne–Kurz, TTT additivity, BTR strain).
- **Surrogate:** a Gaussian process with leave-one-out validation, Sobol indices and constrained optimisation.

Details and verification: see the paper (`paper_scripts/` reproduces all results).

## Limitations

- No fluid flow: the bead shape is prescribed.
- Material, microstructure, phase and cracking constants are **uncalibrated defaults**. Calibrate them with a melt-pool cross-section, a thermocouple trace, distortion measurements and micrographs.
- Penetration and dilution need a cell size of at most one third of the layer height.
- Carbon-steel substrate transformations are not modelled; use the `t8/5` map with the steel's CCT diagram instead.

## Screenshots

<p align="center"><img src="docs/screen_surrogate.png" width="49%"> <img src="docs/screen_phases_IN718.png" width="49%"></p>

## Citation

See `CITATION.cff`.
