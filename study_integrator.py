"""Editor point 3: role of the fourth-order integrator in the control results.
(i) Without noise and with piecewise-constant controls, CFM4 reduces exactly to the
    stepwise exponential (GRAPE) propagator: checked numerically.
(ii) With noise, the noise varies inside each step. We compare, for the optimized
    controls, the validation infidelities computed with
      - CFM4 (noise at the two Gauss nodes, as in the paper),
      - the stepwise exponential with the noise frozen at the step midpoint
        (exponential midpoint rule = GRAPE propagator with sampled noise),
      - the stepwise exponential with the noise at the left end point,
    against a reference CFM4 solution with M=12 substeps per control step,
    all on the same jointly sampled Matern realizations."""
import os, sys, json, numpy as np
scen = sys.argv[1] if len(sys.argv) > 1 else 'M'
os.environ['SCEN'] = scen
import fastgrad as F, rse_experiments_corrected as base
N, h, T, tg = base.N, base.h, base.T, base.tgrid
c1, c2, a1, a2 = base.c1, base.c2, base.a1, base.a2
M = 12; S = 300
res = {'scenario': scen, 'M_ref': M, 'S': S}

# (i) noiseless equivalence
rng = np.random.default_rng(5)
u = np.clip(rng.standard_normal(2 * N), -2, 2)
H = np.stack([u[:N], u[N:], 0.5 * base.omega0 * np.ones(N)], -1)
E1 = F.expm_su2(h * (a1 + a2) / 2 * 0 + h * a1 * H + h * a2 * H)[0]
E2 = F.expm_su2(h * a2 * H + h * a1 * H)[0]
G = F.expm_su2(h * H)[0]
res['noiseless_max_diff_cfm4_vs_grape'] = float(np.abs(E2 @ E1 - G).max())

# (ii) joint sampling of the Matern fields at all required times
t_gauss = np.sort(np.concatenate([tg[:-1] + c1 * h, tg[:-1] + c2 * h]))
t_mid = tg[:-1] + 0.5 * h
t_left = tg[:-1] + 1e-9
hs = h / M
sub = (tg[:-1, None] + hs * np.arange(M)[None, :]).ravel()
t_ref = np.sort(np.concatenate([sub + c1 * hs, sub + c2 * hs]))
allt = np.concatenate([t_gauss, t_mid, t_left, t_ref])
L = np.linalg.cholesky(base.matern_cov(allt, 1.0, base.ELL))
ng, nm, nl = len(t_gauss), len(t_mid), len(t_left)


def fields(seed):
    z = (L @ np.random.default_rng(seed).standard_normal((len(allt), S))).T
    z = np.clip(z, -3, 3)
    return z[:, :ng], z[:, ng:ng + nm], z[:, ng + nm:ng + nm + nl], z[:, ng + nm + nl:]


def propagate(u, coeff_fn, nodes_per_step, weights_fn):
    """Generic propagation; coeff_fn(k) gives Pauli coefficients (S,3) at node k."""
    raise NotImplementedError


if scen == 'M':
    fx = fields(9001); fy = fields(9002)
    sx_, sy_, sz_ = base.SIG_X, base.SIG_Y, 0.0
else:
    fz = fields(9003)
    sx_, sy_, sz_ = 0.0, 0.0, base.SIG_Z


def coeffs(u, k_step, which, idx):
    """Pauli coefficients (S,3) for control step k_step with noise picked from field
    arrays `which` (index 0 gauss,1 mid,2 left,3 ref) at column idx."""
    ux, uy = u[k_step], u[N + k_step]
    if scen == 'M':
        dx = sx_ * fx[which][:, idx]; dy = sy_ * fy[which][:, idx]
        return np.stack([ux * (1 + dx), uy * (1 + dy), 0.5 * base.omega0 * np.ones(S)], -1)
    dz = sz_ * fz[which][:, idx]
    return np.stack([ux * np.ones(S), uy * np.ones(S), 0.5 * base.omega0 + dz], -1)


def run(u, scheme):
    U = np.broadcast_to(np.eye(2, dtype=complex), (S, 2, 2)).copy()
    for k in range(N):
        if scheme == 'cfm4':
            H1 = coeffs(u, k, 0, 2 * k); H2 = coeffs(u, k, 0, 2 * k + 1)
            U = F.expm_su2(h * (a2 * H1 + a1 * H2))[0] @ F.expm_su2(h * (a1 * H1 + a2 * H2))[0] @ U
        elif scheme == 'mid':
            U = F.expm_su2(h * coeffs(u, k, 1, k))[0] @ U
        elif scheme == 'left':
            U = F.expm_su2(h * coeffs(u, k, 2, k))[0] @ U
        elif scheme == 'ref':
            for m in range(M):
                j = k * M + m
                H1 = coeffs(u, k, 3, 2 * j); H2 = coeffs(u, k, 3, 2 * j + 1)
                U = F.expm_su2(hs * (a2 * H1 + a1 * H2))[0] @ F.expm_su2(hs * (a1 * H1 + a2 * H2))[0] @ U
    z = np.einsum('ij,sij->s', base.V.conj(), U)
    return 1.0 - np.abs(z) / 2.0


ctrl = {}
for nm_, (lam, lx, ly, ens, it) in dict(A=(0.0, 1, 1, False, 450), C=(0.005, 1, 4, False, 450),
                                        D=(0.0, 1, 1, True, 300)).items():
    ctrl[nm_] = F.adam(lam, lx, ly, base.tr_noise if ens else None, iters=it)
res['controls'] = {}
for nm_, u in ctrl.items():
    ref = run(u, 'ref'); out = {'ref_mean': float(ref.mean())}
    for sch in ['cfm4', 'mid', 'left']:
        v = run(u, sch)
        out[sch] = dict(mean=float(v.mean()), err_mean=float(abs(v.mean() - ref.mean())),
                        mean_abs_err=float(np.mean(np.abs(v - ref))), max_abs_err=float(np.max(np.abs(v - ref))),
                        rel_mean_abs_err=float(np.mean(np.abs(v - ref)) / ref.mean()))
    res['controls'][nm_] = out
    print(nm_, json.dumps(out), flush=True)
os.makedirs('out_r2', exist_ok=True)
json.dump(res, open(f'out_r2/integrator_{scen}.json', 'w'), indent=1)
print('noiseless diff', res['noiseless_max_diff_cfm4_vs_grape'])
print('DONE')
