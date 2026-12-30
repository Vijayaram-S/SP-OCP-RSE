"""Editor point 5 (Section 6.9): optimal anisotropy for several values of lambda."""
import os, json, numpy as np
os.environ['SCEN'] = 'M'
import fastgrad as F, rse_experiments_corrected as base
vn = base.val_noise(); N = base.N
lams = [1e-3, 2e-3, 5e-3, 1e-2, 2e-2]; lys = [1, 2, 4, 8, 16]
res = {'lams': lams, 'lys': lys, 'mean': {}, 'wc': {}, 'clean': {}, 'Jn': {}}
for lam in lams:
    for k in res:
        if isinstance(res[k], dict): res[k][str(lam)] = []
    for ly in lys:
        u = F.adam(lam, 1, ly, None, iters=450)
        iv = F.val_infids(u, vn)
        res['mean'][str(lam)].append(float(iv.mean())); res['wc'][str(lam)].append(float(iv.max()))
        res['clean'][str(lam)].append(F.clean_infid(u)); res['Jn'][str(lam)].append(float(base.Jnoise(u[:N], u[N:], 1, ly)))
    m = res['mean'][str(lam)]
    print('lam', lam, ' '.join('%.3e' % x for x in m), ' best ly =', lys[int(np.argmin(m))],
          ' clean', ' '.join('%.1e' % x for x in res['clean'][str(lam)]), flush=True)
json.dump(res, open('out_r2/aniso.json', 'w'), indent=1)
