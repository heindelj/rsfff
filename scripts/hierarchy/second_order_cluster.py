#!/usr/bin/env python3
"""Is the many-body part of the drive given by the overlap formula with additive fields?

    python second_order_cluster.py species_wb97mv_tzvpd_m22i shell_fits runs/clusters/009_ct-mbe_ClNaCl.npz [more]

For a stored cluster (cluster_targets.py): d = 4 P^T (W_T - tau sigma^-1 W_O) sigma^-1 with the additive field
W_i = sum_{C != A} V_C i (V_C: nuclei + ECP + Coulomb [+ exact exchange] of site C's frozen density), evaluated on
the cluster and on each of its pairs, at order 1, 2 and to all orders in the overlap. The many-body part
(cluster - sum of pairs) is set against the exact one; no Fock build at the cluster density is used.
"""
import itertools
import json
import sys

import numpy as np

import cluster_targets as ct
import exchange_terms as et
import hierarchy as hy
import pair_targets as pt
import second_order as so2

KJ = hy.KJ


def additive_drive(cfg, sides, coords, orders, levels=("classical", "additive")):
    eng, space, Pm, C0, off, x = ct.frozen_cluster(cfg, sides, coords)
    mol, sl, occ_frag, Tall = x["mol"], x["slices"], x["occ_frag"], x["Tall"]
    nao, n = mol.nao, len(sides)
    kin = mol.intor("int1e_kin")
    S = eng.S
    D = np.zeros((n, nao, nao))
    for k, X in enumerate(sides):
        D[k, sl[k, 0]:sl[k, 1], sl[k, 0]:sl[k, 1]] = X["sp"]["density"]
    J, Kx = eng.j(D), -0.5 * eng.kx(D)
    Vcl, Vadd = [], []
    for k, X in enumerate(sides):
        molk = hy.make_mol(x["atoms"], {k}, X["q"], cfg)
        vn = molk.intor("int1e_nuc")
        Vcl.append(vn + J[k])
        Vadd.append(hy.scf.hf.get_hcore(molk) - kin + J[k] + Kx[k])
    V = {"classical": Vcl, "additive": Vadd}
    sigma = C0.T @ S @ C0
    s, tau = sigma - np.eye(len(sigma)), Tall.T @ S @ C0
    out = {}
    for lev in levels:
        W = np.zeros_like(C0)
        for a in range(n):
            cols = occ_frag == a
            W[:, cols] = sum(V[lev][c] for c in range(n) if c != a) @ C0[:, cols]
        for o in orders:
            g = so2.gradient(tau, s, Tall.T @ W, C0.T @ W, o)
            out[lev, o] = Pm.T @ (4.0 * g[space.mask])
    return out, off


def analyse(cfg, sides_by_sym, path, orders=(1, 2, None)):
    z = np.load(path, allow_pickle=True)
    sym = [str(v) for v in z["symbols"]]
    sides = [sides_by_sym[v] for v in sym]
    n, off = len(sym), z["off"]
    full, _ = additive_drive(cfg, sides, z["coords"], orders)
    pairs = {k: np.zeros(off[-1]) for k in full}
    for i, j in itertools.combinations(range(n), 2):
        p, po = additive_drive(cfg, [sides[i], sides[j]], [z["coords"][i], z["coords"][j]], orders)
        for k in p:
            pairs[k][off[i]:off[i + 1]] += p[k][po[0]:po[1]]
            pairs[k][off[j]:off[j + 1]] += p[k][po[1]:po[2]]
    Ki = np.linalg.inv(z["K_on"])
    w = lambda v: float(np.sqrt(v @ Ki @ v))
    e = lambda d: pt.solve(z["K4"], d) * KJ
    row = {"name": path.split("/")[-1][:-4], "e4": float(z["e4"]), "e4 pair drive": float(z["e4_pair_drive"]), "table": {}}
    for k in full:
        mb = full[k] - pairs[k]
        row["table"][f"{k[0]}/{'all' if k[1] is None else k[1]}"] = {
            "e4, exact pair drive + model many-body": e(z["d_pairsum"] + mb),
            "many-body residual / many-body": w(mb - z["d_mb"]) / w(z["d_mb"]),
            "e4, model drive on the cluster": e(full[k])}
    return row


if __name__ == "__main__":
    sd, fd = sys.argv[1:3]
    cfg = json.load(open(f"{sd}/species.json"))["config"]
    fits = json.load(open(f"{fd}/shells.json"))["species"]
    sides, rows = {}, []
    for path in sys.argv[3:]:
        for v in set(str(v) for v in np.load(path, allow_pickle=True)["symbols"]):
            if v not in sides:
                sides[v] = pt.load_side(sd, fd, fits, v)
        row = analyse(cfg, sides, path)
        rows.append(row)
        print(f"\n{row['name']}: level 4 exact {row['e4']:.2f}, with the pair drive only {row['e4 pair drive']:.2f}")
        for k, v in row["table"].items():
            print(f"   {k:14s} exact pair drive + model many-body {v['e4, exact pair drive + model many-body']:8.2f}   many-body residual "
                  f"{v['many-body residual / many-body']:5.2f}   model drive on the cluster {v['e4, model drive on the cluster']:8.2f}", flush=True)
        json.dump(rows, open("runs/second_order_cluster.json", "w"), indent=1)
