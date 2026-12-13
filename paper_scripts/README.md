# Reproducing the results of the CladSim paper

Run the scripts from the repository root, in this order. Outputs go to `paper_runs/` and `paper_output/`.

```bash
python paper_scripts/run_main.py 316L      # main 316L thermo-mechanical run (~15-20 min)
python paper_scripts/run_main.py 625       # IN625 on S355
python paper_scripts/run_main.py 718       # IN718
python paper_scripts/verif.py              # exact-solution test (dx 1, 0.5, 0.25 mm) + adiabatic energy check
python paper_scripts/analytic.py           # exact transient Goldak solution and error norms
python paper_scripts/conv.py 1.0 0.5 0.33  # mesh convergence (thermal)
python paper_scripts/dist_check.py         # distortion at dx = 1 mm
python paper_scripts/sur.py                # surrogate: 32 training + 10 hold-out runs
python paper_scripts/figs_paper.py         # all figures + numbers.tex
```
The optimisation check (`opt2.json`) was produced with `Surrogate.optimize` under the constraints listed in the paper, followed by one CladSim run at the optimum (Section 8.3).
