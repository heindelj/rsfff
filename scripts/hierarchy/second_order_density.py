#!/usr/bin/env python3
"""Second-order densities of the mode pairs, fitted for the electrostatic part of the on-site G.

    python second_order_density.py species_wb97mv_tzvpd_m22i shell_fits Na-Cl:2.4,3.0 [--n 6]

rho2_ab = 2 sum p''_ab,cc' phi_c phi_c' is the change of ion A's electron density at second order in the moments a, b
(zero net charge). G_ab(electrostatic) = -int rho2_ab phi_B. Each rho2_ab = sum_LM u_LM(r) C_LM; every u is fitted with
primitives r^(L+x) e^(-zeta r), x = 0, 1 (L = 0: zero charge enforced), on n even-tempered exponents per L, and the
interaction with B's point charge and shells is then the closed-form kernel of slater_kernels (derivative order L).
Checked against the exact integral over the atomic basis, by highest L kept.
"""
import json
import math
import sys

import numpy as np
from scipy.optimize import minimize

import g_first_order as gf
import hierarchy as hy
import pair_targets as pt
import shell_fits as sf
import site_drive as sd
import slater_kernels as sk
import slater_orbitals as so

KJ, BOHR = hy.KJ, pt.BOHR
COMPS = {0: ["r2"], 1: ["x", "y", "z"], 2: ["q20", "q21c", "q21s", "q22c", "q22s"],
         3: ["q30", "q31c", "q31s", "q32c", "q32s", "q33c", "q33s"]}
LTOP = 3


def fit_species(cfg, X, n=6):
    """{'pairs': [(a, b)], 'coef'[L]: (npair, 2L+1, 2n), 'prims'[L], 'residual'} for all mode pairs a <= b."""
    key = f"rho2_{n}"
    if key in X:
        return X[key]
    st = sd.site_matrices(cfg, X)
    Bm = X["sp"]["Bm"]
    p1, p2 = gf.mode_density_matrices(st, Bm)
    mol = hy.make_mol([(X["sym"], (0.0, 0.0, 0.0))], {0}, X["q"], cfg)
    r = np.geomspace(1e-3, 30.0, 400)
    omega, wa = sf.lebedev(194)
    ao = mol.eval_gto("GTOval_sph", (r[:, None, None] * omega[None, :, :]).reshape(-1, 3)) @ st["Phi"]
    wr = np.gradient(r) * r * r
    nm = Bm.shape[1]
    pairs = [(a, b) for a in range(nm) for b in range(a, nm)]
    harm = {L: np.array([sf.harmonic(*sf.COMPONENT[c][:3], omega) if L else np.ones(len(omega)) for c in COMPS[L]])
            for L in range(LTOP + 1)}
    u = {L: np.zeros((len(pairs), 2 * L + 1, len(r))) for L in harm}
    norm = np.zeros(len(pairs))
    for ip, (a, b) in enumerate(pairs):
        rho = 2.0 * np.einsum("pi,ij,pj->p", ao, p2(a, b), ao).reshape(len(r), len(omega))
        norm[ip] = np.sum(wr * ((rho * rho) @ wa))
        for L in harm:
            u[L][ip] = (2 * L + 1) * np.einsum("ro,mo,o->mr", rho, harm[L], wa)
    inside = sum(np.einsum("r,pmr,pmr->p", wr, u[L], u[L]) / (2 * L + 1) for L in u)
    fit = dict(pairs=pairs, nm=nm, coef={}, prims={}, beyond_L3=float((1 - inside / np.where(norm > 0, norm, 1)).max()))
    err = np.zeros(len(pairs))
    for L in u:
        Rs = u[L].reshape(-1, len(r))
        nrm = np.sum(wr * Rs * Rs, axis=1)
        act = nrm > 1e-12 * max(nrm.max(), 1e-300)

        def solve(par, rcond=1e-10):
            z = np.exp(par[0]) * (1.0 + np.exp(par[1])) ** np.arange(n)
            B = np.array([r ** (L + x) * np.exp(-zz * r) for zz in z for x in (0, 1)])
            Bw = B * np.sqrt(wr)
            scale = np.linalg.norm(Bw, axis=1)
            A = (Bw / scale[:, None]).T
            rhs = (Rs * np.sqrt(wr)).T
            if L == 0:                                            # zero charge: project the constraint out
                q = (B @ wr) / scale
                q = q / np.linalg.norm(q)
                Pq = np.eye(len(q)) - np.outer(q, q)
                c = Pq @ np.linalg.lstsq(A @ Pq, rhs, rcond=rcond)[0]
            else:
                c = np.linalg.lstsq(A, rhs, rcond=rcond)[0]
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
        err += res.reshape(len(pairs), -1).sum(1) / (2 * L + 1)
    fit["residual"] = float((err / np.where(norm > 0, norm, 1)).max())
    X[key] = fit
    return fit


_RAD = {}


def g_electrostatic(fit, Bsp, Rvec, lmax=LTOP, key=None):
    """G_ab (nm, nm) = int rho2_ab phi_B from the fits and B's point charge and shells; Rvec = R_B - R_A."""
    Rvec = np.asarray(Rvec, float)
    R = np.array([np.linalg.norm(Rvec)])
    frozen = [(Bsp.Z, None, None)] + [(-nn, k, b) for nn, k, b in Bsp.shells]
    G = np.zeros((fit["nm"], fit["nm"]))
    for L in range(lmax + 1):
        F = []
        for prim in fit["prims"][L]:
            kk = (key, prim)
            if kk not in _RAD:
                _RAD[kk] = sk.radial_pair(so.primitive_parent(*prim), frozen)
            F.append(_RAD[kk].F(R)[:, 0])
        F = np.array(F)                                           # (nprim, n)
        H = np.zeros((2 * L + 1, sk.NMAX + 1))
        unit = np.eye(sk.NMAX + 1)[:, :, None]
        for m, c in enumerate(COMPS[L]):
            op = sk.SOLID[c] if L else {(0, 0, 0): 1.0}
            for nn in range(sk.NMAX + 1):
                H[m, nn] = sk.apply(op, unit[nn], Rvec[None, :])[0]
        vals = -np.einsum("pmq,qn,mn->p", fit["coef"][L], F, H)      # electrons in the potential phi_B: energy -rho phi
        for v, (a, b) in zip(vals, fit["pairs"]):
            G[a, b] += v
            if a != b:
                G[b, a] += v
    return G


def check(cfg, A, B, R_ang, species, n):
    t = pt.targets(cfg, A, B, R_ang / BOHR)
    fp = t["_frozen_pair"]
    eng, mol, sl = fp["eng"], fp["mol"], fp["slices"]
    nao = mol.nao
    atoms = [(A["sym"], (0.0, 0.0, 0.0)), (B["sym"], (0.0, 0.0, R_ang))]
    sides = (A, B)
    site = [sd.site_matrices(cfg, X) for X in sides]
    exact = np.zeros_like(t["G"])
    model = {L: np.zeros_like(t["G"]) for L in range(LTOP + 1)}
    off = 0
    for a in range(2):
        b = 1 - a
        Phi = np.zeros((nao, site[a]["Phi"].shape[1]))
        Phi[sl[a, 0]:sl[a, 1]] = site[a]["Phi"]
        Db = np.zeros((nao, nao))
        Db[sl[b, 0]:sl[b, 1], sl[b, 0]:sl[b, 1]] = sides[b]["sp"]["density"]
        ves = Phi.T @ (hy.make_mol(atoms, {b}, sides[b]["q"], cfg).intor("int1e_nuc") + eng.j(Db[None])[0]) @ Phi
        p1, p2 = gf.mode_density_matrices(site[a], sides[a]["sp"]["Bm"])
        nm = sides[a]["sp"]["Bm"].shape[1]
        for i in range(nm):
            for j in range(i, nm):
                exact[off + i, off + j] = exact[off + j, off + i] = 2 * np.sum(p2(i, j) * ves)
        fit = fit_species(cfg, sides[a], n)
        Rv = np.array([0, 0, R_ang / BOHR]) * (1 if a == 0 else -1)
        for L in model:
            model[L][off:off + nm, off:off + nm] = g_electrostatic(fit, species[sides[b]["sym"]], Rv, L, key=(sides[a]["sym"], sides[b]["sym"], n))
        off += nm
    G = t["G"]
    nA = t["nA"]
    Gon = np.zeros_like(G)
    Gon[:nA, :nA], Gon[nA:, nA:] = G[:nA, :nA], G[nA:, nA:]
    e = lambda g: pt.solve(t["K_on"] + t["T"] + g, t["d"]) * KJ
    row = {"pair": f"{A['sym']}-{B['sym']}", "R": R_ang, "on-site G": e(Gon), "exact electrostatic part swapped: none": e(Gon)}
    for L in model:
        row[f"closed form, L <= {L}"] = e(Gon - exact + model[L])
    keep = np.abs(np.diag(t["K_on"])) > 1e-12
    row["relative error of the matrix, L <= 3"] = float(np.linalg.norm((model[LTOP] - exact)[np.ix_(keep, keep)]) / np.linalg.norm(exact[np.ix_(keep, keep)]))
    row["fit residual"] = max(A[f"rho2_{n}"]["residual"], B[f"rho2_{n}"]["residual"])
    row["weight beyond L = 3"] = max(A[f"rho2_{n}"]["beyond_L3"], B[f"rho2_{n}"]["beyond_L3"])
    return row


if __name__ == "__main__":
    args = sys.argv[3:]
    n = 6
    if "--n" in args:
        n = int(args[args.index("--n") + 1])
        del args[args.index("--n"):args.index("--n") + 2]
    cfg = json.load(open(f"{sys.argv[1]}/species.json"))["config"]
    fits = json.load(open(f"{sys.argv[2]}/shells.json"))["species"]
    species = sk.load(f"{sys.argv[2]}/shells.json")
    rows = []
    for spec in args:
        pr, rs = spec.split(":")
        x, y = pr.split("-")
        A, B = pt.load_side(sys.argv[1], sys.argv[2], fits, x), pt.load_side(sys.argv[1], sys.argv[2], fits, y)
        for R in map(float, rs.split(",")):
            r = check(cfg, A, B, R, species, n)
            rows.append(r)
            print(f"{r['pair']} {R:.2f}: " + "  ".join(f"[{k}] {v:.3g}" if "error" in k or "residual" in k or "weight" in k else f"[{k}] {v:.2f}"
                                                     for k, v in r.items() if k not in ("pair", "R")), flush=True)
    json.dump(rows, open("runs/second_order_density.json", "w"), indent=1)
