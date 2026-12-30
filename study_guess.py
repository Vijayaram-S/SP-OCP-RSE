"""Editor point 1: dependence of the improvement over noise-blind optimization on the
initial guess (amplitude and shape). Control-coupled noise, settings of Table 1."""
import os, json, time, numpy as np
os.environ['SCEN'] = 'M'
import fastgrad as F, rse_experiments_corrected as base
vn = base.val_noise(); N = base.N
STRATS = dict(A=(0.0, 1, 1, False, 450), B=(0.005, 1, 1, False, 450),
              C=(0.005, 1, 4, False, 450), D=(0.0, 1, 1, True, 300))
res = {'runs': []}; os.makedirs('out_r2', exist_ok=True)
guesses = [('sincos', a, None) for a in [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5]]
guesses += [('random', a, s) for a in [0.05, 0.2, 0.5, 1.0] for s in [1, 2, 3, 4, 5]]
for kind, amp, sd in guesses:
    u0 = F.initial_guess(amp, kind, sd)
    rms0 = float(np.sqrt(np.mean(u0 ** 2)))
    rec = dict(kind=kind, amp=amp, seed=sd, rms0=rms0)
    for nm, (lam, lx, ly, ens, it) in STRATS.items():
        u = F.adam(lam, lx, ly, base.tr_noise if ens else None, iters=it, u0=u0)
        iv = F.val_infids(u, vn)
        rec[nm] = dict(mean=float(iv.mean()), wc=float(iv.max()), std=float(iv.std()), clean=F.clean_infid(u),
                       rms=float(np.sqrt(np.mean(u ** 2))), rms_x=float(np.sqrt(np.mean(u[:N] ** 2))),
                       rms_y=float(np.sqrt(np.mean(u[N:] ** 2))),
                       dist=float(np.linalg.norm(u - u0) / max(np.linalg.norm(u0), 1e-12)),
                       Jn=float(base.Jnoise(u[:N], u[N:], 1, 4)))
    rec['ratio_mean_AC'] = rec['A']['mean'] / rec['C']['mean']
    rec['ratio_wc_AC'] = rec['A']['wc'] / rec['C']['wc']
    res['runs'].append(rec)
    print(kind, amp, sd, 'rms0=%.3f' % rms0, ' A %.2e C %.2e D %.2e B %.2e  ratio %.2f / %.2f  cleanA %.1e' % (
        rec['A']['mean'], rec['C']['mean'], rec['D']['mean'], rec['B']['mean'], rec['ratio_mean_AC'],
        rec['ratio_wc_AC'], rec['A']['clean']), flush=True)
    json.dump(res, open('out_r2/guess.json', 'w'), indent=1)
print('DONE')
