"""Editor point 5 (boundedness vs Gaussian noise): how often the 3-sigma truncation acts,
and whether the validation statistics change without truncation."""
import os, json, numpy as np
os.environ['SCEN'] = 'M'
import fastgrad as F, rse_experiments_corrected as base
rng = np.random.default_rng(777)                 # same seed as the validation set
raw_x = base.draw_std(rng, 1000); raw_y = base.draw_std(rng, 1000)
frac_pts = float(np.mean(np.abs(np.concatenate([raw_x, raw_y])) > 3))
frac_real = float(np.mean((np.abs(raw_x) > 3).any(1) | (np.abs(raw_y) > 3).any(1)))
pair = lambda raw, sc, clip: ((np.clip(raw, -clip, clip) * sc)[:, base.idx1], (np.clip(raw, -clip, clip) * sc)[:, base.idx2])
vn_clip = (None, pair(raw_x, base.SIG_X, 3.0), pair(raw_y, base.SIG_Y, 3.0))
vn_raw = (None, pair(raw_x, base.SIG_X, 1e9), pair(raw_y, base.SIG_Y, 1e9))
res = dict(frac_points_clipped=frac_pts, frac_realizations_touching_clip=frac_real)
for nm, (lam, lx, ly) in dict(A=(0, 1, 1), C=(0.005, 1, 4)).items():
    u = F.adam(lam, lx, ly, None, iters=450)
    a = F.val_infids(u, vn_clip); b = F.val_infids(u, vn_raw)
    res[nm] = dict(clip_mean=float(a.mean()), raw_mean=float(b.mean()), clip_wc=float(a.max()), raw_wc=float(b.max()))
print(json.dumps(res, indent=1)); json.dump(res, open('out_r2/clip.json', 'w'), indent=1)
