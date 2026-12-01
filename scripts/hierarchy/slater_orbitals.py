#!/usr/bin/env python3
"""Site functions as Slater-type orbitals, and their two-centre overlap and kinetic integrals in closed form.

Every site function of an ion (occupied orbitals, acceptor, response functions) and the image V t of every target
(V = F - T - v_xc of the free ion) is sum_lm u_lm(r) C_lm. Each u is fitted with primitives r^(l+x) e^(-zeta r), x = 0, 1,
on an even-tempered set of n exponents per ion and l (two parameters per l, optimized on all functions of that l).

A primitive r^(l+x) e^(-zeta r) C_lm is the solid-harmonic derivative C_lm(grad) g of a spherical Slater-type parent g
(the l-fold antiderivative of r^x e^(-zeta r) with respect to r dr), so the overlap of two primitives is
C_lm(grad) C_l'm'(-grad) O(R) with O the overlap integral of the two parents (slater_kernels, same machinery as the
Coulomb kernels), and the kinetic integral is -1/2 laplacian of the same.
"""
import math

import numpy as np
from scipy.optimize import minimize

import hierarchy as hy
import shell_fits as sf
import slater_kernels as sk


def _harmonics(l, omega):
    return np.array([sf.harmonic(*sf.COMPONENT[c if c != "1" else "r2"][:3], omega) if c != "1" else np.ones(len(omega))
                     for c in sk.HARMONICS[l]])


LMAX = 2


def radial_parts(cfg, X, coeff):
    """u_lm(r) of AO coefficient columns, f = sum_lm u_lm(r) C_lm: array (nfun, l) -> (2l+1, nr); and the weight of
    each function outside l <= LMAX."""
    mol = hy.make_mol([(X["sym"], (0.0, 0.0, 0.0))], {0}, X["q"], cfg)
    r = np.geomspace(1e-3, 30.0, 500)
    omega, wa = sf.lebedev(146)
    ao = mol.eval_gto("GTOval_sph", (r[:, None, None] * omega[None, :, :]).reshape(-1, 3))
    vals = (ao @ coeff).reshape(len(r), len(omega), -1)
    wr = np.gradient(r) * r * r
    u = {l: (2 * l + 1) * np.einsum("rof,mo,o->fmr", vals, _harmonics(l, omega), wa) for l in range(LMAX + 1)}
    norm = np.einsum("r,rof,rof,o->f", wr, vals, vals, wa)
    inside = sum(np.einsum("r,fmr,fmr->f", wr, u[l], u[l]) / (2 * l + 1) for l in u)
    return r, u, 1.0 - inside / np.where(norm > 0, norm, 1.0)


def fit_species(cfg, X, n):
    """Slater fits of the site functions and target images of X with n exponents per l. Cached on X.
    Returns exponents[l], coef[l] (nfun, 2l+1, 2n) on the primitives r^(l+x) e^(-zeta r), x = 0, 1."""
    key = f"slater{n}"
    if key in X:
        return X[key]
    import site_drive as sd
    st = sd.site_matrices(cfg, X)
    m = X["mono"]
    Phi, nocc = st["Phi"], st["nocc"]
    images = np.linalg.solve(m["S"], m["Vadd"] @ Phi[:, nocc:])
    r, u, outside = radial_parts(cfg, X, np.concatenate([Phi, images], axis=1))
    wr = np.gradient(r) * r * r
    nfun = Phi.shape[1] + images.shape[1]
    fit = dict(nsite=Phi.shape[1], nocc=nocc, nfun=nfun, exponents={}, coef={}, prims={}, outside=float(outside.max()))
    err, tot = np.zeros(nfun), np.zeros(nfun)
    for l in range(LMAX + 1):
        Rs = u[l].reshape(-1, len(r))                                   # (nfun * (2l+1), nr)
        nrm = np.sum(wr * Rs * Rs, axis=1)
        act = nrm > 1e-10 * nrm.max()
        if not act.any():
            fit["coef"][l] = np.zeros((nfun, 2 * l + 1, 0))
            fit["prims"][l] = []
            continue

        def solve(par):
            zmin, beta = np.exp(par[0]), 1.0 + np.exp(par[1])
            z = zmin * beta ** np.arange(n)
            B = np.array([r ** (l + x) * np.exp(-zz * r) for zz in z for x in (0, 1)])
            Bw = B * np.sqrt(wr)
            scale = np.linalg.norm(Bw, axis=1)
            c, *_ = np.linalg.lstsq((Bw / scale[:, None]).T, (Rs * np.sqrt(wr)).T, rcond=1e-10)
            c = (c / scale[:, None]).T
            res = np.sum(wr * (c @ B - Rs) ** 2, axis=1)
            return z, c, res
        best = None
        for z0 in (0.3, 0.6, 1.0):
            for b0 in (0.5, 1.0):
                o = minimize(lambda p: float(np.log((solve(p)[2][act] / nrm[act]).mean() + 1e-16)), [math.log(z0), math.log(b0)],
                             method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-4, maxiter=400))
                if best is None or o.fun < best.fun:
                    best = o
        z, c, res = solve(best.x)
        fit["exponents"][l] = z
        fit["prims"][l] = [(l, x, float(zz)) for zz in z for x in (0, 1)]
        fit["coef"][l] = c.reshape(nfun, 2 * l + 1, -1)
        err += res.reshape(nfun, -1).sum(1) / (2 * l + 1)
        tot += nrm.reshape(nfun, -1).sum(1) / (2 * l + 1)
    fit["residual"] = err / tot
    fit["worst"] = float(fit["residual"].max())
    X[key] = fit
    return fit


def primitive_parent(l, x, zeta):
    """Terms (weight, k, zeta) of the spherical parent g with r^l (1/r d/dr)^l g = r^(l+x) e^(-zeta r)."""
    poly = {x: 1.0}                                      # r^x e^(-zeta r)
    for _ in range(l):                                   # I[f] = -int_r^inf s f(s) ds
        new = {}
        for j, c in poly.items():
            for i in range(j + 2):
                new[i] = new.get(i, 0.0) - c * math.factorial(j + 1) / math.factorial(i) / zeta ** (j + 2 - i)
        poly = new
    return [(c / (zeta ** (k + 3) / (4 * math.pi * math.factorial(k + 2))), k, zeta) for k, c in poly.items()]


_PRIM = {}


def _prim_F(pa, pb, R):
    """F_n(R) of the overlap of the parents of two primitives (l, x, zeta)."""
    key = (pa, pb) if pa <= pb else (pb, pa)              # the overlap of two spherical parents is symmetric
    if key not in _PRIM:
        _PRIM[key] = sk.radial_pair(primitive_parent(*key[0]), primitive_parent(*key[1]), coulomb=False)
    return _PRIM[key].F([R])[:, 0]


def _angular(la, lb, Rvec):
    """H[m, m', n]: C_lm(grad) C_l'm'(-grad) f = sum_n F_n H, and the same with -1/2 laplacian."""
    H = np.zeros((2 * la + 1, 2 * lb + 1, sk.NMAX + 1))
    HT = np.zeros_like(H)
    unit = np.eye(sk.NMAX + 1)[:, :, None]
    for i, ha in enumerate(sk.HARMONICS[la]):
        for j, hb in enumerate(sk.HARMONICS[lb]):
            op = sk._pmulp(sk.SOLID[ha], {k: v * (-1) ** lb for k, v in sk.SOLID[hb].items()})
            opT = sk._pmulp(op, {k: -0.5 * v for k, v in sk.LAPLACIAN.items()})
            for n in range(sk.NMAX + 1):
                H[i, j, n] = sk.apply(op, unit[n], Rvec[None, :])[0]
                HT[i, j, n] = sk.apply(opT, unit[n], Rvec[None, :])[0]
    return H, HT


def pair_integrals(fa, fb, Rvec):
    """Overlap and kinetic matrices between the fitted functions of a (rows) and the site functions of b (columns);
    Rvec = R_b - R_a. Returns S and T for a's site functions and the overlap of a's target images with b's."""
    Rvec = np.asarray(Rvec, float)
    R = float(np.linalg.norm(Rvec))
    na, nb = fa["nfun"], fb["nsite"]
    S, T = np.zeros((na, nb)), np.zeros((na, nb))
    for la in range(LMAX + 1):
        for lb in range(LMAX + 1):
            pa, pb = fa["prims"][la], fb["prims"][lb]
            if not pa or not pb:
                continue
            F = np.array([[_prim_F(p, q, R) for q in pb] for p in pa])               # (npa, npb, n)
            H, HT = _angular(la, lb, Rvec)
            M = np.einsum("fmp,pqn,gkq->fgmkn", fa["coef"][la], F, fb["coef"][lb][:nb])
            S += np.einsum("fgmkn,mkn->fg", M, H)
            T += np.einsum("fgmkn,mkn->fg", M, HT)
    ns = fa["nsite"]
    return S[:ns], T[:ns], S[ns:]
