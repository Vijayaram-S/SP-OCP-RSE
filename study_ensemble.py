"""Editor point 2: convergence of the ensemble (sampling-based robust GRAPE) baseline
with respect to the number of training realizations K and the number of iterations."""
import sys, os, json, time, numpy as np
scen = sys.argv[1]                      # 'M' or 'Z'
os.environ['SCEN'] = scen
import fastgrad as F, rse_experiments_corrected as base
assert base.SCEN == scen
vn = base.val_noise()
res = {'scenario': scen, 'runs': []}
Ks = [10, 30, 100, 300]; ITS = [300, 1000, 3000]
seeds = {10: [101, 102, 103], 30: [12345, 202, 203], 100: [301, 302, 303], 300: [401, 402]}
fn = f'out_r2/ensemble_{scen}.json'; os.makedirs('out_r2', exist_ok=True)
for K in Ks:
    for sd in seeds[K]:
        tr = base.make_noise(np.random.default_rng(sd), K)
        for it in ITS:
            t = time.time(); tr_hist = []
            u = F.adam(0.0, 1, 1, tr, iters=it, trace=tr_hist)
            iv = F.val_infids(u, vn)
            rec = dict(K=K, seed=sd, iters=it, train_final=float(tr_hist[-1]), mean=float(iv.mean()),
                       wc=float(iv.max()), std=float(iv.std()), clean=F.clean_infid(u),
                       umax=float(np.abs(u).max()), time=time.time() - t)
            res['runs'].append(rec); print(rec, flush=True)
            json.dump(res, open(fn, 'w'), indent=1)
# larger amplitude bound (dephasing physics test), K=100, 1000 iters
for ub in [4.0, 8.0]:
    for sd in seeds[100]:
        tr = base.make_noise(np.random.default_rng(sd), 100)
        u = F.adam(0.0, 1, 1, tr, iters=1000, umax=ub)
        iv = F.val_infids(u, vn)
        rec = dict(K=100, seed=sd, iters=1000, bound=ub, mean=float(iv.mean()), wc=float(iv.max()),
                   clean=F.clean_infid(u), umax=float(np.abs(u).max()))
        res.setdefault('bound_runs', []).append(rec); print(rec, flush=True)
        json.dump(res, open(fn, 'w'), indent=1)
print('DONE', flush=True)
