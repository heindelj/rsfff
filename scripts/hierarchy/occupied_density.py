#!/usr/bin/env python3
"""Products of occupied orbitals of an ion, fitted for the classical potential of a neighbour on them.

<m | V_c | i> = -int phi_m phi_i phi_c for the occupied orbitals m, i of an ion: each product phi_m phi_i =
sum_LM u_LM(r) C_LM (L <= LTOP) is fitted with r^(L+x) e^(-zeta r), x = 0, 1, on n even-tempered exponents per L, and
its interaction with the neighbour's nuclear charge and shells is the closed-form kernel of slater_kernels. The
diagonal products carry the charge of one electron, so the leading term is the point-charge potential -q_c / R of the
all-order model; the fit adds penetration and the anisotropy of the p orbitals.
"""
import math

import numpy as np
from scipy.optimize import minimize

import hierarchy as hy
import second_order_density as so2
import shell_fits as sf
import site_drive as sd
import slater_kernels as sk
import slater_orbitals as so

LTOP = 2
_RAD = {}


def fit_species(cfg, X, n=6):
    key = f"occ_{n}"
    if key in X:
        return X[key]
    st = sd.site_matrices(cfg, X)
    nocc = st["nocc"]
    mol = hy.make_mol([(X["sym"], (0.0, 0.0, 0.0))], {0}, X["q"], cfg)
    r = np.geomspace(1e-3, 30.0, 400)
    omega, wa = sf.lebedev(194)
    ao = (mol.eval_gto("GTOval_sph", (r[:, None, None] * omega[None, :, :]).reshape(-1, 3)) @ st["Phi"][:, :nocc]).reshape(len(r), len(omega), nocc)
    wr = np.gradient(r) * r * r
    pairs = [(a, b) for a in range(nocc) for b in range(a, nocc)]
    harm = {L: np.array([sf.harmonic(*sf.COMPONENT[c][:3], omega) if L else np.ones(len(omega)) for c in so2.COMPS[L]])
            for L in range(LTOP + 1)}
    u = {L: np.zeros((len(pairs), 2 * L + 1, len(r))) for L in harm}
    for ip, (a, b) in enumerate(pairs):
        rho = ao[:, :, a] * ao[:, :, b]
        for L in harm:
            u[L][ip] = (2 * L + 1) * np.einsum("ro,mo,o->mr", rho, harm[L], wa)
    fit = dict(pairs=pairs, nocc=nocc, coef={}, prims={}, residual={})
    for L in u:
        Rs = u[L].reshape(-1, len(r))
        nrm = np.sum(wr * Rs * Rs, axis=1)
        act = nrm > 1e-12 * max(nrm.max(), 1e-300)

        def solve(par, rcond=1e-10):
            par = np.clip(par, [-3.0, -4.0], [3.0, 1.5])
            z = np.exp(par[0]) * (1.0 + np.exp(par[1])) ** np.arange(n)
            B = np.array([r ** (L + x) * np.exp(-zz * r) for zz in z for x in (0, 1)])
            Bw = B * np.sqrt(wr)
            scale = np.maximum(np.linalg.norm(Bw, axis=1), 1e-300)
            c = np.linalg.lstsq((Bw / scale[:, None]).T, (Rs * np.sqrt(wr)).T, rcond=rcond)[0]
            c = (c / scale[:, None]).T
            return z, c, np.sum(wr * (c @ B - Rs) ** 2, axis=1)
        best = None
        for z0 in (0.6, 1.2, 2.0):
            o = minimize(lambda p: float(np.log((solve(p)[2][act] / nrm[act]).mean() + 1e-16)), [math.log(z0), math.log(0.5)],
                         method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-4, maxiter=300))
            if best is None or o.fun < best.fun:
                best = o
        z, c, res = solve(best.x, so.RCOND_FINAL or 1e-10)
        fit["prims"][L] = [(L, x, float(zz)) for zz in z for x in (0, 1)]
        fit["coef"][L] = c.reshape(len(pairs), 2 * L + 1, -1)
        fit["residual"][L] = float((res[act] / nrm[act]).max())
    X[key] = fit
    return fit


def block(Xa, Csp, Rvec, key=None, cfg=None, n=6):
    """(nocc, nocc) <m | V_c | i>, electrons of a in the potential of the frozen charge of species Csp at Rvec = R_c - R_a."""
    fit = Xa[f"occ_{n}"]
    Rvec = np.asarray(Rvec, float)
    R = np.array([np.linalg.norm(Rvec)])
    frozen = [(Csp.Z, None, None)] + [(-nn, k, b) for nn, k, b in Csp.shells]
    V = np.zeros((fit["nocc"], fit["nocc"]))
    unit = np.eye(sk.NMAX + 1)[:, :, None]
    for L in range(LTOP + 1):
        F = []
        for prim in fit["prims"][L]:
            kk = (key, prim)
            if kk not in _RAD:
                _RAD[kk] = sk.radial_pair(so.primitive_parent(*prim), frozen)
            F.append(_RAD[kk].F(R)[:, 0])
        F = np.array(F)
        H = np.zeros((2 * L + 1, sk.NMAX + 1))
        for m, c in enumerate(so2.COMPS[L]):
            op = sk.SOLID[c] if L else {(0, 0, 0): 1.0}
            for nn in range(sk.NMAX + 1):
                H[m, nn] = sk.apply(op, unit[nn], Rvec[None, :])[0]
        vals = -np.einsum("pmq,qn,mn->p", fit["coef"][L], F, H)
        for v, (a, b) in zip(vals, fit["pairs"]):
            V[a, b] += v
            if a != b:
                V[b, a] += v
    return V
