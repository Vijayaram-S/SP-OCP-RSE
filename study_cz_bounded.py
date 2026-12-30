"""Editor point 5 (Section 6.8): CZ synthesis with bounded amplitudes |u|<=2.
Coefficient bounds +-0.2 guarantee |u(t)| <= 10*0.2 = 2 (ten basis functions per line).
Same model, noise, penalty, L-BFGS-B and validation set as cz_experiment.py."""
import sys, os, json, time, numpy as np
sys.argv = [sys.argv[0]]
import cz_experiment as cz
import jax.numpy as jnp
from scipy.optimize import minimize
rng_tr = np.random.default_rng(4242)
n1, n2 = jnp.array(cz.matern_noise(rng_tr, 5)), jnp.array(cz.matern_noise(rng_tr, 5))
wrap = lambda c: tuple(np.array(x, dtype=np.float64) for x in cz.obj_grad(jnp.array(c), n1, n2))
CB = 0.2; best = None; log = []; t0 = time.time()
for a in range(10):
    c0 = np.random.default_rng(999 + 7 * a).uniform(-CB, CB, 40)
    res = minimize(wrap, c0, method='L-BFGS-B', jac=True, bounds=[(-CB, CB)] * 40, options={'maxiter': 1000, 'ftol': 1e-12})
    ci = float(cz.clean_infid(jnp.array(res.x)))
    log.append(dict(restart=a + 1, clean_infidelity=ci, nit=int(res.nit)))
    print(f'restart {a+1}: clean infidelity {ci:.3e} nit {res.nit} t={time.time()-t0:.0f}s', flush=True)
    if best is None or ci < best[1]: best = (res.x.copy(), ci)
    if a >= 2 and best[1] < 1e-3: break
c = jnp.array(best[0]); rng_v = np.random.default_rng(777)
v1, v2 = jnp.array(cz.matern_noise(rng_v, 1000)), jnp.array(cz.matern_noise(rng_v, 1000))
F = 1.0 - np.array(cz.batch_infid(c, v1, v2)); u = np.array(cz.pulses(c))
out = dict(coef_bound=CB, clean_fidelity=1 - best[1], mc_mean=float(F.mean()), mc_std=float(F.std()), mc_min=float(F.min()),
           max_abs_control=float(np.abs(u).max()), rms=[float(np.sqrt(np.mean(x ** 2))) for x in u], log=log)
print(json.dumps(out, indent=1)); os.makedirs('out_r2', exist_ok=True)
json.dump(out, open('out_r2/cz_bounded.json', 'w'), indent=1); np.save('out_r2/cz_bounded_coeffs.npy', best[0])
