"""Editor point 5 (Remark 4.1): predicted versus observed pathwise order of CFM4 for
Matern nu=3/2 noise. The Matern-3/2 process is simulated exactly at all required
times through its state-space form (eta, eta') with drift matrix
F = [[0,1],[-lam^2,-2 lam]], lam = sqrt(3)/ell, so no interpolation is involved.
H(t) = sin t sx + cos t sz + eta(t) sz on [0,2] (as in Fig. 2)."""
import json, numpy as np, os
from scipy.linalg import expm
import fastgrad as F
c1, c2, a1, a2 = F.base.c1, F.base.c2, F.base.a1, F.base.a2
Tc, ELL = 2.0, 0.4
Ns = [10, 16, 24, 32, 48, 64, 96, 128]; NREF = 20000; P = 20
lam = np.sqrt(3) / ELL
Fm = np.array([[0, 1], [-lam ** 2, -2 * lam]])


def nodes(Nn):
    hh = Tc / Nn; t0 = np.arange(Nn) * hh
    return np.stack([t0 + c1 * hh, t0 + c2 * hh], 1).ravel()


allt = np.unique(np.concatenate([nodes(n) for n in Ns + [NREF]]))
Pinf = np.diag([1.0, lam ** 2])                      # unit variance


def sample_paths(seed):
    rng = np.random.default_rng(seed)
    x = rng.multivariate_normal([0, 0], Pinf, size=P)  # (P,2)
    out = np.empty((P, len(allt))); out[:, 0] = x[:, 0]
    dts = np.diff(allt)
    # cache transition matrices for repeated dt values (rounded)
    cache = {}
    for k, dt in enumerate(dts):
        key = round(dt, 15)
        if key not in cache:
            A = expm(Fm * dt); Q = Pinf - A @ Pinf @ A.T
            Lq = np.linalg.cholesky(Q + 1e-18 * np.eye(2))
            cache[key] = (A, Lq)
        A, Lq = cache[key]
        x = x @ A.T + rng.standard_normal((P, 2)) @ Lq.T
        out[:, k + 1] = x[:, 0]
    return out


def propagate(Nn, eta_amp, path):
    t = nodes(Nn); idx = np.searchsorted(allt, t)
    assert np.allclose(allt[idx], t)
    eta = eta_amp * path[:, idx]                        # (P, 2Nn)
    hh = Tc / Nn
    U = np.broadcast_to(np.eye(2, dtype=complex), (P, 2, 2)).copy()
    for n in range(Nn):
        out = []
        for r in (0, 1):
            tt = t[2 * n + r]
            out.append(np.stack([np.full(P, np.sin(tt)), np.zeros(P), np.cos(tt) + eta[:, 2 * n + r]], -1))
        H1, H2 = out
        U = F.expm_su2(hh * (a2 * H1 + a1 * H2))[0] @ F.expm_su2(hh * (a1 * H1 + a2 * H2))[0] @ U
    return U


res = {}
path = sample_paths(2027)
for amp in [0.05, 0.5]:
    Ur = propagate(NREF, amp, path)
    errs = np.array([np.linalg.norm(propagate(n, amp, path) - Ur, axis=(1, 2)) for n in Ns])   # (len Ns, P)
    hs = Tc / np.array(Ns)
    slopes = [float(np.polyfit(np.log(hs), np.log(errs[:, p]), 1)[0]) for p in range(P)]
    rms = np.sqrt(np.mean(errs ** 2, 1))
    slope_rms = float(np.polyfit(np.log(hs), np.log(rms), 1)[0])
    res[str(amp)] = dict(slopes=slopes, mean=float(np.mean(slopes)), std=float(np.std(slopes)),
                         min=float(np.min(slopes)), max=float(np.max(slopes)), slope_rms=slope_rms,
                         rms_err=rms.tolist(), h=hs.tolist())
    print(amp, 'per-path slopes mean %.2f std %.2f min %.2f max %.2f ; slope of rms error %.2f' % (
        np.mean(slopes), np.std(slopes), np.min(slopes), np.max(slopes), slope_rms), flush=True)
os.makedirs('out_r2', exist_ok=True)
json.dump(res, open('out_r2/order.json', 'w'), indent=1)
print('DONE')
