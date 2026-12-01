#!/usr/bin/env python3
"""On-site G to consistent first order: the static part from site quantities.

With the Fock operator held fixed, the energy of ion A's rotated orbitals next to B is, through second order in the
overlap s between A's site functions and B's occupied orbitals (p: density matrix of A in its own site basis),

    E(p) = 2 tr[p V_B]  -  2 tr[p s (U + Y)]  -  2 tr[p s s^T (1 - p) f_A]

    V_B   additive operator of B between A's site functions (nuclei, ECP, Coulomb, exact exchange)
    U     <j| V_A |a>,  Y = <j| V_B |a>     (j: occupied orbitals of B, a: site functions of A)
    f_A   Fock matrix of the free ion in its site basis

No orbital energy of B appears (they cancel between the three overlap terms). G_ab is the second derivative with
respect to two moments, through p' (first order) and p'' (second order) of each mode pair.

    python g_first_order.py species_wb97mv_tzvpd_m22i shell_fits Na-Cl:2.4,3.0
"""
import json
import sys

import numpy as np

import g_split as gs
import hierarchy as hy
import pair_targets as pt
import site_drive as sd

KJ, BOHR = hy.KJ, pt.BOHR


def mode_density_matrices(st, Bm):
    """p' (nm, n, n) and p'' as a function (a, b) -> (n, n) in the site basis [occupied, targets]."""
    nocc, ncore = st["nocc"], st["ncore"]
    n = st["Phi"].shape[1]
    nt, nv = n - nocc, nocc - ncore
    X = np.zeros((Bm.shape[1], nt, nocc))
    X[:, :, ncore:] = Bm.T.reshape(-1, nt, nv)
    p1 = np.zeros((len(X), n, n))
    p1[:, nocc:, :nocc] = X
    p1[:, :nocc, nocc:] = X.transpose(0, 2, 1)

    def p2(a, b):
        out = np.zeros((n, n))
        out[nocc:, nocc:] = X[a] @ X[b].T + X[b] @ X[a].T
        out[:nocc, :nocc] = -(X[a].T @ X[b] + X[b].T @ X[a])
        return out
    return p1, p2


def g_block(st, Bm, VB, s, UY, fA):
    """Second derivative of E(p) for all mode pairs of one ion. s: (n, nb); UY: (nb, n) = U + Y."""
    n, nocc = st["Phi"].shape[1], st["nocc"]
    p = np.zeros((n, n))
    p[:nocc, :nocc] = np.eye(nocc)
    p1, p2 = mode_density_matrices(st, Bm)
    sUY = s @ UY
    ss = s @ s.T
    q = np.eye(n) - p
    nm = len(p1)
    G = {k: np.zeros((nm, nm)) for k in ("field", "overlap", "on-site Fock")}
    for a in range(nm):
        for b in range(a, nm):
            pp = p2(a, b)
            G["field"][a, b] = 2 * np.sum(pp * VB)
            G["overlap"][a, b] = -2 * np.sum(pp * sUY.T)
            # -2 tr[p ss (1 - p) f]: second derivative
            t = (pp @ ss @ q - p1[a] @ ss @ p1[b] - p1[b] @ ss @ p1[a] - p @ ss @ pp) @ fA
            G["on-site Fock"][a, b] = -2 * np.trace(t)
            for k in G:
                G[k][b, a] = G[k][a, b]
    return G


def run(cfg, A, B, R_ang, slater=0):
    r = gs.run(cfg, A, B, R_ang)                                     # static / kernel split (exact)
    t = pt.targets(cfg, A, B, R_ang / BOHR)
    fp, st0 = t["_frozen_pair"], t["_state"]
    eng, mol, sl = fp["eng"], fp["mol"], fp["slices"]
    S, kin = eng.S, mol.intor("int1e_kin")
    sides = (A, B)
    site = [sd.site_matrices(cfg, X) for X in sides]
    nao = mol.nao
    atoms = [(A["sym"], (0.0, 0.0, 0.0)), (B["sym"], (0.0, 0.0, R_ang))]

    def embed(M, k):
        out = np.zeros((nao, nao))
        out[sl[k, 0]:sl[k, 1], sl[k, 0]:sl[k, 1]] = M
        return out
    Dk = np.array([embed(X["sp"]["density"], k) for k, X in enumerate(sides)])
    Jk, Kxk = eng.j(Dk), -0.5 * eng.kx(Dk)
    vadd = [hy.scf.hf.get_hcore(hy.make_mol(atoms, {k}, X["q"], cfg)) - kin + Jk[k] + Kxk[k] for k, X in enumerate(sides)]
    nA = t["nA"]
    parts = {k: np.zeros_like(t["G"]) for k in ("field", "overlap", "on-site Fock")}
    off = 0
    for a in range(2):
        b = 1 - a
        Phi = np.zeros((nao, site[a]["Phi"].shape[1]))
        Phi[sl[a, 0]:sl[a, 1]] = site[a]["Phi"]
        Cb = np.zeros((nao, site[b]["nocc"]))
        Cb[sl[b, 0]:sl[b, 1]] = site[b]["Phi"][:, :site[b]["nocc"]]
        fA = site[a]["Phi"].T @ sides[a]["sp"]["fock"] @ site[a]["Phi"]
        blk = g_block(site[a], sides[a]["sp"]["Bm"], Phi.T @ vadd[b] @ Phi, Phi.T @ S @ Cb, Cb.T @ (vadd[a] + vadd[b]) @ Phi, fA)
        nm = sides[a]["sp"]["Bm"].shape[1]
        for k in parts:
            parts[k][off:off + nm, off:off + nm] = blk[k]
        off += nm
    e = lambda g: pt.solve(t["K_on"] + t["T"] + g, t["d"]) * KJ
    tot = sum(parts.values())
    # the same from site quantities: one-centre matrices + overlap, kinetic and image-overlap integrals of the pair
    aa = [slice(sl[k, 0], sl[k, 1]) for k in range(2)]
    mono = [X["mono"] for X in sides]
    img = [np.linalg.solve(mono[k]["S"], mono[k]["Vadd"] @ site[k]["Phi"][:, site[k]["nocc"]:]) for k in range(2)]

    def gauss(a, b):
        return (site[a]["Phi"].T @ S[aa[a], aa[b]] @ site[b]["Phi"], site[a]["Phi"].T @ kin[aa[a], aa[b]] @ site[b]["Phi"],
                img[a].T @ S[aa[a], aa[b]] @ site[b]["Phi"])
    providers = {"site quantities": gauss}
    if slater:
        import slater_orbitals as so
        fits_ = [so.fit_species(cfg, X, slater) for X in sides]
        Rv = np.array([0.0, 0.0, R_ang / BOHR])
        providers[f"Slater {slater}"] = lambda a, b: so.pair_integrals(fits_[a], fits_[b], Rv if a == 0 else -Rv)
    extra = {}
    for name, prov in providers.items():
        Gs = np.zeros_like(t["G"])
        off = 0
        for a in range(2):
            b = 1 - a
            sa, sb = site[a], site[b]
            Sab, Tab, Simg = prov(a, b)
            na, nb = sa["nocc"], sb["nocc"]
            Phi = np.zeros((nao, sa["Phi"].shape[1]))
            Phi[sl[a, 0]:sl[a, 1]] = sa["Phi"]
            molb = hy.make_mol(atoms, {b}, sides[b]["q"], cfg)
            ves = Phi.T @ (hy.scf.hf.get_hcore(molb) - kin + Jk[b]) @ Phi          # electrostatics + ECP: exact here
            VB = ves + Sab @ sb["Kx"] @ Sab.T
            s_ = Sab[:, :nb]
            U = np.zeros((nb, Sab.shape[0]))
            U[:, :na] = (sa["eps"][:, None] * s_[:na] - Tab[:na, :nb] - sa["vxc"][:na, :] @ s_).T
            U[:, na:] = Simg[:, :nb].T
            Y = (sb["eps"][None, :] * s_ - Tab[:, :nb] - Sab @ sb["vxc"][:, :nb]).T
            fA = sa["Phi"].T @ sides[a]["sp"]["fock"] @ sa["Phi"]
            blk = g_block(sa, sides[a]["sp"]["Bm"], VB, s_, U + Y, fA)
            nm = sides[a]["sp"]["Bm"].shape[1]
            Gs[off:off + nm, off:off + nm] = sum(blk.values())
            off += nm
        extra[name] = e(Gs)
    out = {"pair": r["pair"], "R": R_ang, "exact": r["exact"], "G = 0": r["G = 0"], "on-site G": r["on-site G"],
           "static part, exact": r["static part only"], "first order, additive": e(tot),
           "field only": e(parts["field"]), **extra}
    return out, parts, t


if __name__ == "__main__":
    cfg = json.load(open(f"{sys.argv[1]}/species.json"))["config"]
    fits = json.load(open(f"{sys.argv[2]}/shells.json"))["species"]
    rows = []
    slater = 0
    args = sys.argv[3:]
    if "--slater" in args:
        slater = int(args[args.index("--slater") + 1])
        del args[args.index("--slater"):args.index("--slater") + 2]
    for spec in args:
        pr, rs = spec.split(":")
        x, y = pr.split("-")
        A, B = pt.load_side(sys.argv[1], sys.argv[2], fits, x), pt.load_side(sys.argv[1], sys.argv[2], fits, y)
        for R in map(float, rs.split(",")):
            r, _, _ = run(cfg, A, B, R, slater)
            rows.append(r)
            print(f"{r['pair']} {R:.2f}: " + "  ".join(f"[{k}] {v:.2f}" for k, v in r.items() if k not in ("pair", "R")), flush=True)
    json.dump(rows, open("runs/g_first_order.json", "w"), indent=1)
