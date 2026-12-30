import sys, os, json, numpy as np
os.environ['SCEN'] = 'Z'
import fastgrad as F, rse_experiments_corrected as base
K, sd = int(sys.argv[1]), int(sys.argv[2]); vn = base.val_noise()
tr = base.make_noise(np.random.default_rng(sd), K); hist = []
out = {'K': K, 'seed': sd, 'iters': 10000, 'checkpoints': []}
# record validation at checkpoints by running separate schedules is costly; use one 10000-iteration run
u = F.adam(0.0, 1, 1, tr, iters=10000, trace=hist)
iv = F.val_infids(u, vn)
out.update(mean=float(iv.mean()), wc=float(iv.max()), train_final=float(hist[-1]), clean=F.clean_infid(u), umax=float(np.abs(u).max()),
           train_trace=[float(hist[i]) for i in [299, 999, 2999, 4999, 9999]])
print(out, flush=True); json.dump(out, open(f'out_r2/ens_long_Z_K{K}_s{sd}.json', 'w'), indent=1)
