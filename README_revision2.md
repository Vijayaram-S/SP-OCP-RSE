# Additional studies for the second revision (SciPost Physics Core)

Copy these files into the root folder of the SP-OCP-RSE repository, next to
`rse_experiments_corrected.py`, `rse_adjoint.py` and `cz_experiment.py`.

| Script | Manuscript item | Output (in `out_r2/`) |
|---|---|---|
| `fastgrad.py` | Closed-form SU(2) exponential, Frechet derivative, vectorized adjoint gradient and projected Adam (reproduces Table 1) | - |
| `verify_fast.py` | Check of `fastgrad.py` against `rse_adjoint.py` | - |
| `study_guess.py` | Dependence on the initial guess (Sec. 6.3, Fig. 6) | `guess.json` |
| `study_ensemble.py` | Ensemble convergence in K and iterations (Sec. 6.4, Fig. 8) | `ensemble_M.json`, `ensemble_Z.json` |
| `study_ens_long.py` | 10^4-iteration ensemble runs under dephasing (Sec. 6.10) | `ens_long_Z_K*_s*.json` |
| `study_integrator.py` | CFM4 vs GRAPE (midpoint) vs left-point propagators (Sec. 6.1) | `integrator_M.json`, `integrator_Z.json` |
| `study_order.py` | Observed order over 20 exact Matern paths (Remark 4.1, Sec. 6.1, Fig. 2) | `order.json` |
| `study_clip.py` | Effect of the 3-sigma truncation (Sec. 6) | `clip.json` |
| `study_aniso.py` | Anisotropy scan for five values of lambda (Sec. 6.9, Figs. 14-15) | `aniso.json` |
| `study_cz_bounded.py` | CZ gate with bounded amplitudes (Sec. 6.8) | `cz_bounded.json`, `cz_bounded_coeffs.npy` |
| `figs_r2.py` | Figures: `python figs_r2.py guess aniso ens` | PNG files |

Reference outputs are in `reference_results/revision2/`.
