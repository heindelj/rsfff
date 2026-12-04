#!/usr/bin/env python3
"""The exchange drive to higher order in the overlap, with exact integrals (which terms does a closure need?).

    python second_order.py species_wb97mv_tzvpd_m22i shell_fits Cl-Cl:3.2,3.6 Na-Cl:2.4

Exact identity at the frozen (antisymmetrized) state, any number of sites:

    g / 4 = (W_T - tau sigma^-1 W_O) sigma^-1          on the rotations (t, i) of each site

    sigma = 1 + s      overlap of all occupied orbitals (s: between sites)
    tau                overlap of the targets with the occupied orbitals of the other sites
    W_k = (F - eps_k) k    the field of everything else on orbital k;  W_T = <t | W_k>,  W_O = <l | W_k>

With sigma^-1 = sum_n (-s)^n the terms are grouped by the number n of overlap factors (tau or s):

    n = 0    W_T                                               classical drive + exchange of the neighbour
    n = 1    - tau W_O - W_T s                                 the present closure
    n = 2    tau s W_O + tau W_O s + W_T s^2
    n = 3    ...

W is taken at three levels: additive (nuclei + ECP + Coulomb + exact exchange of the neighbour's frozen density),
+ semilocal (the change of the semilocal exchange-correlation potential), exact (+ the potential of the overlap
density and the basis-set remainder). Printed: the level-4 energy with the exact stiffness for each (order, W).
"""
import argparse
import json

import numpy as np

import exchange_terms as et
import hierarchy as hy
import pair_targets as pt

KJ, BOHR = hy.KJ, pt.BOHR


def fields(cfg, A, B, R, kernel="full"):
    """Everything in the atomic basis of the pair: tau, s, and W at the three levels."""
    t = pt.targets(cfg, A, B, R, kernel)
    fp, st = t["_frozen_pair"], t["_state"]
    eng, mol, C0, Tall = fp["eng"], fp["mol"], fp["C0"], fp["Tall"]
    S, F = eng.S, st["F"]
    sl, occ_frag = fp["slices"], fp["occ_frag"]
    nao = mol.nao
    kin = mol.intor("int1e_kin")
    atoms = [(A["sym"], (0.0, 0.0, 0.0)), (B["sym"], (0.0, 0.0, R * BOHR))]
    sides = (A, B)
    mono = [et.monomer_matrices(cfg, X) for X in sides]

    def embed(M, k):
        out = np.zeros((nao, nao))
        out[sl[k, 0]:sl[k, 1], sl[k, 0]:sl[k, 1]] = M
        return out
    Dk = np.array([embed(X["sp"]["density"], k) for k, X in enumerate(sides)])
    Jk, Kxk = eng.j(Dk), -0.5 * eng.kx(Dk)
    Vadd, Vcl = [], []
    for k, X in enumerate(sides):
        molk = hy.make_mol(atoms, {k}, X["q"], cfg)
        vn = molk.intor("int1e_nuc")
        Vcl.append(vn + Jk[k])
        Vadd.append(hy.scf.hf.get_hcore(molk) - kin + Jk[k] + Kxk[k])
    Vxc0 = eng.xc_potential(st["D"])
    Vxck = [eng.xc_potential(Dk[k]) for k in range(2)]
    eps = np.concatenate([m["eps"] for m in mono])
    W = {"exact": F @ C0 - S @ C0 * eps[None, :]}
    Wc, Wa, Ws = np.zeros_like(C0), np.zeros_like(C0), np.zeros_like(C0)
    for a in range(2):
        cols = occ_frag == a
        Wc[:, cols] = Vcl[1 - a] @ C0[:, cols]
        Wa[:, cols] = Vadd[1 - a] @ C0[:, cols]
        Ws[:, cols] = (Vadd[1 - a] + Vxc0 - Vxck[a]) @ C0[:, cols]
    W.update({"classical": Wc, "additive": Wa, "semilocal": Ws})
    sigma = C0.T @ S @ C0
    return dict(t=t, fp=fp, tau=Tall.T @ S @ C0, s=sigma - np.eye(len(sigma)), W_T={k: Tall.T @ w for k, w in W.items()},
                W_O={k: C0.T @ w for k, w in W.items()})


def gradient(tau, s, W_T, W_O, order=None):
    """(W_T - tau sigma^-1 W_O) sigma^-1 to all orders (order None) or through `order` overlap factors."""
    n = len(s)
    if order is None:
        si = np.linalg.inv(np.eye(n) + s)
        return (W_T - tau @ si @ W_O) @ si
    pw = [np.eye(n)]
    for _ in range(order):
        pw.append(-pw[-1] @ s)
    g = sum(W_T @ pw[k] for k in range(order + 1))
    for a in range(order):
        for b in range(order - a):
            g = g - tau @ pw[a] @ W_O @ pw[b]
    return g


def analyse(cfg, A, B, R_ang, orders=(0, 1, 2, 3, 4, None)):
    f = fields(cfg, A, B, R_ang / BOHR)
    t, fp = f["t"], f["fp"]
    mask, Pm, K4 = fp["space"].mask, fp["Pm"], t["K4"]
    vec = lambda M: Pm.T @ (4.0 * M[mask])
    e = lambda v: pt.solve(K4, v) * KJ
    row = {"pair": f"{A['sym']}-{B['sym']}", "R": R_ang, "exact": e(t["d"]), "max |s|": float(np.abs(f["s"]).max()),
           "max |tau|": float(np.abs(f["tau"]).max()), "table": {}}
    Ki = np.linalg.inv(t["K_on"])
    w = lambda v: float(np.sqrt(v @ Ki @ v))
    for lev in ("classical", "additive", "semilocal", "exact"):
        for o in orders:
            d = vec(gradient(f["tau"], f["s"], f["W_T"][lev], f["W_O"][lev], o))
            row["table"][f"{lev}/{'all' if o is None else o}"] = (e(d), w(d - t["d"]) / w(t["d_x"]))
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("species_dir")
    ap.add_argument("fits_dir")
    ap.add_argument("pairs", nargs="+")
    ap.add_argument("--out", default="runs/second_order.json")
    a = ap.parse_args()
    cfg = json.load(open(f"{a.species_dir}/species.json"))["config"]
    fits = json.load(open(f"{a.fits_dir}/shells.json"))["species"]
    rows, sides = [], {}
    for spec in a.pairs:
        pr, rs = spec.split(":")
        x, y = pr.split("-")
        for s_ in (x, y):
            if s_ not in sides:
                sides[s_] = pt.load_side(a.species_dir, a.fits_dir, fits, s_)
        A, B = sides[x], (dict(sides[y]) if x == y else sides[y])
        for R in map(float, rs.split(",")):
            row = analyse(cfg, A, B, R)
            rows.append(row)
            print(f"\n{row['pair']} {R:.2f}: exact {row['exact']:.2f}   max |s| {row['max |s|']:.3f}  max |tau| {row['max |tau|']:.3f}")
            print("   W \\ order " + "".join(f"{o:>16s}" for o in ("0", "1", "2", "3", "4", "all")))
            for lev in ("classical", "additive", "semilocal", "exact"):
                print(f"   {lev:10s} " + "".join(f"{row['table'][f'{lev}/{o}'][0]:9.2f} ({row['table'][f'{lev}/{o}'][1]:4.2f})"
                                                for o in ("0", "1", "2", "3", "4", "all")), flush=True)
            json.dump(rows, open(a.out, "w"), indent=1)
