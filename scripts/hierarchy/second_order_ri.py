#!/usr/bin/env python3
"""All orders in the overlap with every three-centre element reduced to one-centre blocks (exact-integral test).

    python second_order_ri.py out.json runs/clusters/009_ct-mbe_ClNaCl.npz [more]

g / 4 = (W_T - tau sigma^-1 W_O) sigma^-1 on the cluster, W_i = sum_{C != A} V_C i with V_C the classical potential
(nuclei + Coulomb) of site C's frozen density. Rows of W on site X, column i on site A:

    X = A     <P_A | V_C | i_A>                                      one-centre blocks
    X != A    <P_X | V_X | i_A>                                      two-centre, a pair quantity
              + sum_{C != A, X} sum_P' <P_X | P'_A> <P'_A | V_C | i_A>    third sites: V_C i expanded in A's site functions

Variants of the one-centre blocks:
    ri            exact
    ri, modes     targets x valence: rebuilt from the mode-level classical drive (K Bm K_on^-1 d); occupied x occupied: exact
    ri, model     targets x valence as above; occupied x occupied: the point-charge potential on the diagonal; rest zero
The many-body part (cluster minus pairs, same variant) is compared with the exact one.
"""
import itertools
import json
import sys

import numpy as np

import cluster_targets as ct
import hierarchy as hy
import pair_targets as pt

KJ, BOHR = hy.KJ, pt.BOHR
VARIANTS = ("all orders", "ri", "ri, modes", "ri, model")


def drives(cfg, sides, coords):
    eng, space, Pm, C0, off, x = ct.frozen_cluster(cfg, sides, coords)
    mol, sl, occ_frag, t_frag, Tall = x["mol"], x["slices"], x["occ_frag"], x["t_frag"], x["Tall"]
    nao, n, S = mol.nao, len(sides), eng.S
    D = np.zeros((n, nao, nao))
    for k, X in enumerate(sides):
        D[k, sl[k, 0]:sl[k, 1], sl[k, 0]:sl[k, 1]] = X["sp"]["density"]
    J = eng.j(D)
    V = [hy.make_mol(x["atoms"], {k}, X["q"], cfg).intor("int1e_nuc") + J[k] for k, X in enumerate(sides)]
    Xb = np.asarray(coords) / BOHR
    q = [X["q"] for X in sides]
    nocc, nT = C0.shape[1], Tall.shape[1]
    Phi = np.concatenate([C0, Tall], axis=1)                       # all site functions: occupied, then targets
    site = np.concatenate([occ_frag, t_frag])
    is_occ = np.arange(nocc + nT) < nocc
    rf = t_frag[space.tidx]
    lift = [X["sp"]["K"] @ X["sp"]["Bm"] @ np.linalg.inv(X["sp"]["Pi_inv"]) for X in sides]
    ncore = [int(X["sp"]["ncore"]) for X in sides]

    def one_centre(a, c, variant):
        """<P_a | V_c | i_a>: (site functions of a) x (occupied of a)."""
        rows, cols = site == a, occ_frag == a
        M = Phi[:, rows].T @ V[c] @ C0[:, cols]
        if variant == "ri":
            return M
        occ_rows = is_occ[rows]
        out = np.zeros_like(M)
        # targets x valence from the modes
        full = np.zeros((nT, nocc))
        full[np.ix_(t_frag == a, cols)] = M[~occ_rows]
        vec = np.zeros(space.n)
        vec[rf == a] = lift[a] @ (Pm[:, off[a]:off[a + 1]].T @ full[space.mask])
        L = np.zeros((nT, nocc))
        L[space.mask] = vec
        out[~occ_rows] = L[np.ix_(t_frag == a, cols)]
        if variant == "ri, modes":
            out[occ_rows] = M[occ_rows]
        else:
            out[occ_rows] = -q[c] / np.linalg.norm(Xb[a] - Xb[c]) * np.eye(int(occ_rows.sum()))
        return out

    res = {}
    sigma = C0.T @ S @ C0
    tau = Tall.T @ S @ C0
    si = np.linalg.inv(sigma)
    for variant in VARIANTS:
        W = np.zeros((nocc + nT, nocc))
        for a in range(n):
            cols = occ_frag == a
            if variant == "all orders":
                W[:, cols] = Phi.T @ sum(V[c] for c in range(n) if c != a) @ C0[:, cols]
                continue
            blocks = {c: one_centre(a, c, variant) for c in range(n) if c != a}
            rows_a = site == a
            W[np.ix_(rows_a, cols)] = sum(blocks.values())
            metric = np.linalg.inv(Phi[:, rows_a].T @ S @ Phi[:, rows_a])
            for b in range(n):
                if b == a:
                    continue
                rows_b = site == b
                third = sum((blocks[c] for c in range(n) if c not in (a, b)), np.zeros_like(blocks[b]))
                W[np.ix_(rows_b, cols)] = (Phi[:, rows_b].T @ V[b] @ C0[:, cols]
                                           + Phi[:, rows_b].T @ S @ Phi[:, rows_a] @ metric @ third)
        g = (W[nocc:] - tau @ si @ W[:nocc]) @ si
        res[variant] = Pm.T @ (4.0 * g[space.mask])
    return res, off


if __name__ == "__main__":
    sd, fd = "species_wb97mv_tzvpd_m22i", "shell_fits"
    cfg = json.load(open(f"{sd}/species.json"))["config"]
    fits = json.load(open(f"{fd}/shells.json"))["species"]
    sides, rows = {}, []
    for path in sys.argv[2:]:
        z = np.load(path, allow_pickle=True)
        sym = [str(v) for v in z["symbols"]]
        for v in set(sym):
            if v not in sides:
                sides[v] = pt.load_side(sd, fd, fits, v)
        Sd = [sides[v] for v in sym]
        n, off = len(sym), z["off"]
        full, _ = drives(cfg, Sd, z["coords"])
        pairs = {k: np.zeros(off[-1]) for k in full}
        for i, j in itertools.combinations(range(n), 2):
            p, po = drives(cfg, [Sd[i], Sd[j]], [z["coords"][i], z["coords"][j]])
            for k in p:
                pairs[k][off[i]:off[i + 1]] += p[k][po[0]:po[1]]
                pairs[k][off[j]:off[j + 1]] += p[k][po[1]:po[2]]
        Ki = np.linalg.inv(z["K_on"])
        w = lambda v: 0.5 * float(v @ Ki @ v) * KJ
        row = {"name": path.split("/")[-1][:-4], "n": n, "many_body": w(z["d_mb"]),
               **{k: w(full[k] - pairs[k] - z["d_mb"]) for k in full},
               **{"pairs: " + k: w(pairs[k] - pairs["all orders"]) for k in full if k != "all orders"}}
        rows.append(row)
        print(row["name"], " ".join(f"{k} {v:.3f}" for k, v in row.items() if k not in ("name", "n")), flush=True)
        json.dump(rows, open(sys.argv[1], "w"), indent=1)
    mb = sum(r["many_body"] for r in rows)
    print("unexplained:", {k: round(sum(r[k] for r in rows) / mb, 3) for k in VARIANTS})
