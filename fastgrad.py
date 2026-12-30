"""
Fast exact adjoint gradients for the single-qubit CFM4 model, vectorized over
noise samples (second-revision studies).

Same model, cost and gradient as rse_adjoint.py (Theorem 5.1 of the paper);
the only difference is that the matrix exponential of a traceless 2x2
generator and its Frechet derivative are evaluated in closed form,
    exp(-i a.sigma) = cos|a| I - i sin|a|/|a| a.sigma,
and its exact directional derivative, instead of the 4x4 block identity.
Both are exact; the closed form is specific to SU(2).
"""
import sys, os
import numpy as np

_argv = sys.argv; sys.argv = [sys.argv[0]]
import rse_experiments_corrected as base
sys.argv = _argv

N, h, T, tg = base.N, base.h, base.T, base.tgrid
a1, a2, omega0, V = base.a1, base.a2, base.omega0, base.V
sx = np.array([[0, 1], [1, 0]], complex)
sy = np.array([[0, -1j], [1j, 0]], complex)
sz = np.array([[1, 0], [0, -1]], complex)
PAULI = np.stack([sx, sy, sz])          # (3,2,2)


def expm_su2(a):
    """a (...,3) real -> exp(-i a.sigma) (...,2,2)."""
    th = np.linalg.norm(a, axis=-1)
    ths = np.where(th > 1e-14, th, 1.0)
    c = np.cos(th); s = np.where(th > 1e-14, np.sin(ths) / ths, 1.0)
    M = c[..., None, None] * np.eye(2) - 1j * s[..., None, None] * np.einsum('...k,kij->...ij', a, PAULI)
    return M, th, c, s


def dexpm_su2(a, e, th, c, s):
    """Exact directional derivative of exp(-i a.sigma) in direction e (...,3)."""
    ths = np.where(th > 1e-14, th, 1.0)
    dth = np.where(th > 1e-14, np.sum(a * e, -1) / ths, 0.0)
    dc = -np.sin(th) * dth
    ds = np.where(th > 1e-14, (th * np.cos(th) - np.sin(th)) / ths ** 2, 0.0) * dth
    A = np.einsum('...k,kij->...ij', a, PAULI); E = np.einsum('...k,kij->...ij', e, PAULI)
    return dc[..., None, None] * np.eye(2) - 1j * (ds[..., None, None] * A + s[..., None, None] * E)


def _node_coeffs(ux, uy, noise, S):
    """Pauli coefficients (S,N,3) of H at both Gauss nodes and coupling factors."""
    nz, ndx, ndy = noise if noise is not None else (None, None, None)
    def g(p, r):
        return np.zeros((S, N)) if p is None else np.broadcast_to(p[r], (S, N))
    out = []
    fac = []
    for r in (0, 1):
        fx = 1.0 + g(ndx, r); fy = 1.0 + g(ndy, r); z = 0.5 * omega0 + g(nz, r)
        out.append(np.stack([ux[None, :] * fx, uy[None, :] * fy, z], -1))
        fac.append((fx, fy))
    return out, fac


def cost_grad(u, lam, lx, ly, noise=None, need_grad=True):
    """Mean infidelity over the samples in `noise` (or deterministic) plus
    lam*h*sum Delta_n, and its exact gradient. noise=(nz,ndx,ndy) of (S,N) pairs."""
    ux, uy = u[:N], u[N:]
    S = 1
    if noise is not None:
        S = max(p[0].shape[0] for p in noise if p is not None)
    (H1, H2), ((fx1, fy1), (fx2, fy2)) = _node_coeffs(ux, uy, noise, S)
    A1 = h * (a1 * H1 + a2 * H2); A2 = h * (a2 * H1 + a1 * H2)          # (S,N,3)
    E1, t1, c1, s1 = expm_su2(A1); E2, t2, c2, s2 = expm_su2(A2)
    Q = E2 @ E1                                                            # (S,N,2,2)
    U = np.empty((S, N + 1, 2, 2), complex); U[:, 0] = np.eye(2)
    for n in range(N):
        U[:, n + 1] = Q[:, n] @ U[:, n]
    z = np.einsum('ij,sij->s', V.conj(), U[:, N])
    J = float(np.mean(1.0 - np.abs(z) / 2.0))
    D = np.sqrt(lx * ux ** 2 + ly * uy ** 2)
    if lam > 0: J += lam * h * float(np.sum(D))
    if not need_grad: return J, None
    zero = np.zeros_like(fx1)
    ex1 = h * np.stack([a1 * fx1 + a2 * fx2, zero, zero], -1)
    ex2 = h * np.stack([a2 * fx1 + a1 * fx2, zero, zero], -1)
    ey1 = h * np.stack([zero, a1 * fy1 + a2 * fy2, zero], -1)
    ey2 = h * np.stack([zero, a2 * fy1 + a1 * fy2, zero], -1)
    dQx = dexpm_su2(A2, ex2, t2, c2, s2) @ E1 + E2 @ dexpm_su2(A1, ex1, t1, c1, s1)
    dQy = dexpm_su2(A2, ey2, t2, c2, s2) @ E1 + E2 @ dexpm_su2(A1, ey1, t1, c1, s1)
    zs = np.where(np.abs(z) > 0, z / np.abs(z), 1.0)
    P = -0.5 * zs[:, None, None] * V[None]                                 # (S,2,2)
    gx = np.empty((S, N)); gy = np.empty((S, N))
    for n in range(N - 1, -1, -1):
        Ph = np.conj(np.swapaxes(P, -1, -2))
        gx[:, n] = np.real(np.einsum('sij,sji->s', Ph, dQx[:, n] @ U[:, n]))
        gy[:, n] = np.real(np.einsum('sij,sji->s', Ph, dQy[:, n] @ U[:, n]))
        P = np.conj(np.swapaxes(Q[:, n], -1, -2)) @ P
    g = np.concatenate([gx.mean(0), gy.mean(0)])
    if lam > 0:
        Ds = np.where(D > 1e-14, D, 1.0); msk = (D > 1e-14)
        g += np.concatenate([lam * h * lx * ux / Ds * msk, lam * h * ly * uy / Ds * msk])
    return J, g


def initial_guess(amp=0.5, kind='sincos', seed=None):
    if kind == 'sincos':
        return np.concatenate([amp * np.sin(2 * np.pi * tg[:-1] / T), amp * np.cos(2 * np.pi * tg[:-1] / T)])
    rng = np.random.default_rng(seed)
    # smooth random guess: random Fourier series with 5 harmonics, rms amplitude = amp
    t = tg[:-1] / T
    out = []
    for _ in range(2):
        cs = rng.standard_normal(5); ss = rng.standard_normal(5)
        f = sum(cs[k] * np.cos(2 * np.pi * (k + 1) * t) + ss[k] * np.sin(2 * np.pi * (k + 1) * t) for k in range(5))
        out.append(amp * f / np.sqrt(np.mean(f ** 2)))
    return np.concatenate(out)


def adam(lam, lx, ly, noise=None, iters=450, lr0=0.05, u0=None, trace=None, umax=2.0):
    """Projected Adam with the schedule, bounds and default guess of the paper."""
    u = initial_guess() if u0 is None else u0.copy()
    m = np.zeros(2 * N); v = np.zeros(2 * N); b1, b2 = 0.9, 0.999
    for it in range(1, iters + 1):
        J, g = cost_grad(u, lam, lx, ly, noise)
        if trace is not None: trace.append(J)
        lr = lr0 * (0.3 if it > iters * 0.6 else 1.0) * (0.1 if it > iters * 0.85 else 1.0)
        m = b1 * m + (1 - b1) * g; v = b2 * v + (1 - b2) * g * g
        mh = m / (1 - b1 ** it); vh = v / (1 - b2 ** it)
        u = np.clip(u - lr * mh / (np.sqrt(vh) + 1e-12), -umax, umax)
    return u


def clean_infid(u):
    return float(base.infid(*base.prop_cfm4(u[:N], u[N:], None, None, None))[0, 0])


def val_infids(u, vn):
    return base.evaluate(u[:N], u[N:], vn)
