#!/usr/bin/env python3
"""The second-order term reduced to site potentials: first-order closure + tau s (phi_A + phi_B).

    python second_order_monopole.py species_wb97mv_tzvpd_m22i shell_fits pair Cl-Cl:3.2,3.6 Na-Cl:2.4
    python second_order_monopole.py species_wb97mv_tzvpd_m22i shell_fits cluster runs/clusters/009_ct-mbe_ClNaCl.npz

Of the three second-order terms  tau s W_O + tau W_O s + W_T s^2  the first two contain the same-site blocks
<m | V_env | i> of the classical potential of everything else, which is nearly a constant phi on a site:

    g2 / 4  ~  sum_l tau_tl s_li (phi_A + phi_B)        (t, i on A; l on B)

phi_X: the potential energy of an electron at site X in the field of the other sites. Variants printed:
    1            first order (the present closure), additive W
    1 + point    + the term above with phi from point charges, -q / R
    1 + diag     + the same with phi_k = <k | V_env | k> per orbital (penetration included)
    1 + blocks   + the two terms with the full same-site blocks
    2            all three second-order terms;      all: every order
"""
import itertools
import json
import sys

import numpy as np

import cluster_targets as ct
import hierarchy as hy
import pair_targets as pt
import second_order as so2

KJ, BOHR = hy.KJ, pt.BOHR


def variants(cfg, sides, coords):
    eng, space, Pm, C0, off, x = ct.frozen_cluster(cfg, sides, coords)
    mol, sl, occ_frag, Tall = x["mol"], x["slices"], x["occ_frag"], x["Tall"]
    nao, n = mol.nao, len(sides)
    kin, S = mol.intor("int1e_kin"), eng.S
    D = np.zeros((n, nao, nao))
    for k, X in enumerate(sides):
        D[k, sl[k, 0]:sl[k, 1], sl[k, 0]:sl[k, 1]] = X["sp"]["density"]
    J, Kx = eng.j(D), -0.5 * eng.kx(D)
    Vadd = [hy.scf.hf.get_hcore(hy.make_mol(x["atoms"], {k}, X["q"], cfg)) - kin + J[k] + Kx[k] for k, X in enumerate(sides)]
    W = np.zeros_like(C0)
    for a in range(n):
        cols = occ_frag == a
        W[:, cols] = sum(Vadd[c] for c in range(n) if c != a) @ C0[:, cols]
    sigma = C0.T @ S @ C0
    s, tau = sigma - np.eye(len(sigma)), Tall.T @ S @ C0
    W_T, W_O = Tall.T @ W, C0.T @ W
    same = occ_frag[:, None] == occ_frag[None, :]
    R = np.linalg.norm(np.asarray(coords)[:, None] - np.asarray(coords)[None], axis=-1) / BOHR
    q = np.array([X["q"] for X in sides], float)
    phi_site = np.array([sum(-q[c] / R[a, c] for c in range(n) if c != a) for a in range(n)])
    blocks = np.where(same, W_O, 0.0)
    forms = {"point": np.diag(phi_site[occ_frag]), "diag": np.diag(np.diag(W_O)), "blocks": blocks}
    g1 = so2.gradient(tau, s, W_T, W_O, 1)
    out = {"1": g1, "2": so2.gradient(tau, s, W_T, W_O, 2), "all": so2.gradient(tau, s, W_T, W_O, None)}
    for k, M in forms.items():
        out[f"1 + {k}"] = g1 + tau @ s @ M + tau @ M @ s
    out["1 + blocks + W_T s^2"] = out["1 + blocks"] + W_T @ s @ s
    return {k: Pm.T @ (4.0 * g[space.mask]) for k, g in out.items()}, off


ORDER = ("1", "1 + point", "1 + diag", "1 + blocks", "1 + blocks + W_T s^2", "2", "all")

if __name__ == "__main__":
    sd, fd, mode = sys.argv[1:4]
    cfg = json.load(open(f"{sd}/species.json"))["config"]
    fits = json.load(open(f"{fd}/shells.json"))["species"]
    sides, rows = {}, []
    get = lambda v: sides.setdefault(v, pt.load_side(sd, fd, fits, v))
    if mode == "pair":
        for spec in sys.argv[4:]:
            pr, rs = spec.split(":")
            a, b = pr.split("-")
            for R in map(float, rs.split(",")):
                A, B = get(a), (dict(get(b)) if a == b else get(b))
                t = pt.targets(cfg, A, B, R / BOHR)
                d, _ = variants(cfg, [A, B], [(0, 0, 0), (0, 0, R)])
                Ki = np.linalg.inv(t["K_on"])
                w = lambda v: float(np.sqrt(v @ Ki @ v))
                row = {"pair": pr, "R": R, "exact": pt.solve(t["K4"], t["d"]) * KJ,
                       "table": {k: (pt.solve(t["K4"], d[k]) * KJ, w(d[k] - t["d"]) / w(t["d_x"])) for k in ORDER}}
                rows.append(row)
                print(f"{pr} {R:.2f}: exact {row['exact']:.2f} | " + " | ".join(f"{k}: {v[0]:.2f} ({v[1]:.2f})" for k, v in row["table"].items()), flush=True)
        json.dump(rows, open("runs/second_order_monopole_pairs.json", "w"), indent=1)
    else:
        for path in sys.argv[4:]:
            z = np.load(path, allow_pickle=True)
            sym = [str(v) for v in z["symbols"]]
            sd_ = [get(v) for v in sym]
            n, off = len(sym), z["off"]
            full, _ = variants(cfg, sd_, z["coords"])
            pairs = {k: np.zeros(off[-1]) for k in full}
            for i, j in itertools.combinations(range(n), 2):
                p, po = variants(cfg, [sd_[i], sd_[j]], [z["coords"][i], z["coords"][j]])
                for k in p:
                    pairs[k][off[i]:off[i + 1]] += p[k][po[0]:po[1]]
                    pairs[k][off[j]:off[j + 1]] += p[k][po[1]:po[2]]
            Ki = np.linalg.inv(z["K_on"])
            w = lambda v: float(np.sqrt(v @ Ki @ v))
            row = {"name": path.split("/")[-1][:-4], "n": n, "many-body drive (kJ/mol, free-ion metric)": 0.5 * w(z["d_mb"]) ** 2 * KJ,
                   "residual / many-body": {k: w(full[k] - pairs[k] - z["d_mb"]) / w(z["d_mb"]) for k in ORDER}}
            rows.append(row)
            print(f"{row['name']:32s} " + " | ".join(f"{k}: {v:.2f}" for k, v in row["residual / many-body"].items()), flush=True)
            json.dump(rows, open("runs/second_order_monopole_clusters.json", "w"), indent=1)
