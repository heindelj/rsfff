#!/usr/bin/env python3
"""The many-body drive as overlap dipoles in the field of the other sites, with exact integrals.

    python second_order_dipole.py species_wb97mv_tzvpd_m22i shell_fits runs/clusters/009_ct-mbe_ClNaCl.npz [more]

For site A overlapping B (t, i on A; l, j on B; m, k on A), with g_X = grad of the electron's potential energy at
site X from every site other than A and B:

    g / 4 = g_A . [ - tau_tl (D^A_li - s_lm mu^A_mi) + mu^A_tk (s s^T)_ki ]  +  g_B . [ - (D^B_tj - tau_tl mu^B_lj) s_ji ]

    D^A_li = <l | r - R_A | i>,  D^B_tj = <t | r - R_B | j>     two-centre dipole integrals
    mu^A, mu^B                                                  one-centre dipole matrices

This is the first- and second-order three-body part of the overlap expansion with the potential of the third site
expanded to first order about A and about B (its constant part cancels). Variants: point-charge fields, and the
fields of the frozen shell charges (penetration included). Compared with the exact many-body drive of the stored
cluster (cluster_targets.py).
"""
import itertools
import json
import sys

import numpy as np

import cluster_targets as ct
import hierarchy as hy
import pair_targets as pt

KJ, BOHR = hy.KJ, pt.BOHR


def shell_gradient(fit, q, dvec):
    """Gradient at displacement dvec (bohr, from the source) of an electron's potential energy in the frozen charge of
    a species: nucleus Z + shells n b^3 / 8 pi e^(-b r).  v(r) = -[Z - sum n (1 - e^(-br) (1 + br/2))] / r."""
    r = float(np.linalg.norm(dvec))
    Z = fit["Z"]
    qin, dq = Z, 0.0
    for sh in fit["shells"]:
        n, b = sh["n"], sh["b"]
        e = np.exp(-b * r)
        qin -= n * (1 - e * (1 + b * r / 2))
        dq -= n * (b * e * (1 + b * r / 2) - e * b / 2)
    # v = -qin / r  ->  dv/dr = qin / r^2 - dq / r
    return (qin / r ** 2 - dq / r) * np.asarray(dvec) / r


def point_gradient(q, dvec):
    r = float(np.linalg.norm(dvec))
    return q * np.asarray(dvec) / r ** 3                      # v = -q / r


def pair_tensors(eng, mol, C0, Tall, occ_frag, occ_val, t_frag, coords_bohr, a, b):
    """X[alpha], Y[alpha]: (targets of a) x (occupied of a) coefficients of g_a and g_b."""
    S = eng.S
    ca, cb, ta = occ_frag == a, occ_frag == b, t_frag == a
    Ca, Cb, Ta = C0[:, ca], C0[:, cb], Tall[:, ta]
    tau, s = Ta.T @ S @ Cb, Cb.T @ S @ Ca
    with mol.with_common_orig(coords_bohr[a]):
        ra = mol.intor("int1e_r")
    with mol.with_common_orig(coords_bohr[b]):
        rb = mol.intor("int1e_r")
    X, Y = [], []
    for al in range(3):
        DA, muA, muAT = Cb.T @ ra[al] @ Ca, Ca.T @ ra[al] @ Ca, Ta.T @ ra[al] @ Ca
        DB, muB = Ta.T @ rb[al] @ Cb, Cb.T @ rb[al] @ Cb
        X.append(-tau @ (DA - s @ muA) + muAT @ (s.T @ s))
        Y.append(-(DB - tau @ muB) @ s)
    return np.array(X), np.array(Y)


def point_hessian(q, dvec):
    """Second derivatives of v = -q / r."""
    d = np.asarray(dvec)
    r = float(np.linalg.norm(d))
    return q * (np.eye(3) / r ** 3 - 3.0 * np.outer(d, d) / r ** 5)


def pair_tensors2(eng, mol, C0, Tall, occ_frag, t_frag, coords_bohr, a, b):
    """The same with the second moments (r - R)(r - R): coefficients of half the Hessian of v at a and at b."""
    S = eng.S
    ca, cb, ta = occ_frag == a, occ_frag == b, t_frag == a
    Ca, Cb, Ta = C0[:, ca], C0[:, cb], Tall[:, ta]
    tau, s = Ta.T @ S @ Cb, Cb.T @ S @ Ca
    with mol.with_common_orig(coords_bohr[a]):
        ra = mol.intor("int1e_rr").reshape(3, 3, mol.nao, mol.nao)
    with mol.with_common_orig(coords_bohr[b]):
        rb = mol.intor("int1e_rr").reshape(3, 3, mol.nao, mol.nao)
    X, Y = np.zeros((3, 3, tau.shape[0], Ca.shape[1])), np.zeros((3, 3, tau.shape[0], Ca.shape[1]))
    for al in range(3):
        for be in range(3):
            DA, muA, muAT = Cb.T @ ra[al, be] @ Ca, Ca.T @ ra[al, be] @ Ca, Ta.T @ ra[al, be] @ Ca
            DB, muB = Ta.T @ rb[al, be] @ Cb, Cb.T @ rb[al, be] @ Cb
            X[al, be] = -tau @ (DA - s @ muA) + muAT @ (s.T @ s)
            Y[al, be] = -(DB - tau @ muB) @ s
    return X, Y


def exact_potential_terms(eng, C0, Tall, occ_frag, t_frag, V, a, b, c):
    """The five terms with the full classical potential V of site c (no expansion), a overlapping b."""
    S = eng.S
    ca, cb, ta = occ_frag == a, occ_frag == b, t_frag == a
    Ca, Cb, Ta = C0[:, ca], C0[:, cb], Tall[:, ta]
    tau, s = Ta.T @ S @ Cb, Cb.T @ S @ Ca
    return (-tau @ (Cb.T @ V @ Ca) - (Ta.T @ V @ Cb) @ s + tau @ s @ (Ca.T @ V @ Ca) + tau @ (Cb.T @ V @ Cb) @ s
            + (Ta.T @ V @ Ca) @ (s.T @ s))


def many_body(cfg, sides, coords, fits, extra=True):
    eng, space, Pm, C0, off, x = ct.frozen_cluster(cfg, sides, coords)
    mol, occ_frag, t_frag, Tall, sl = x["mol"], x["occ_frag"], x["t_frag"], x["Tall"], x["slices"]
    n = len(sides)
    Xb = np.asarray(coords) / BOHR
    q = [X["q"] for X in sides]
    grad = {"point": lambda c, at: point_gradient(q[c], Xb[at] - Xb[c]),
            "shells": lambda c, at: shell_gradient(fits[sides[c]["sym"]], q[c], Xb[at] - Xb[c])}
    keys = list(grad) + (["point + quadrupole", "exact potential"] if extra else [])
    out = {k: np.zeros((Tall.shape[1], C0.shape[1])) for k in keys}
    if extra:
        D = np.zeros((n, mol.nao, mol.nao))
        for k, X in enumerate(sides):
            D[k, sl[k, 0]:sl[k, 1], sl[k, 0]:sl[k, 1]] = X["sp"]["density"]
        J = eng.j(D)
        Vcl = [hy.make_mol(x["atoms"], {k}, X["q"], cfg).intor("int1e_nuc") + J[k] for k, X in enumerate(sides)]
    for a, b in itertools.permutations(range(n), 2):
        if n < 3:
            break
        third = [c for c in range(n) if c not in (a, b)]
        Xa, Ya = pair_tensors(eng, mol, C0, Tall, occ_frag, None, t_frag, Xb, a, b)
        ix = np.ix_(t_frag == a, occ_frag == a)
        for k, f in grad.items():
            ga, gb = sum(f(c, a) for c in third), sum(f(c, b) for c in third)
            out[k][ix] += np.einsum("a,atk->tk", ga, Xa) + np.einsum("a,atk->tk", gb, Ya)
        if extra:
            X2, Y2 = pair_tensors2(eng, mol, C0, Tall, occ_frag, t_frag, Xb, a, b)
            ha = sum(point_hessian(q[c], Xb[a] - Xb[c]) for c in third)
            hb = sum(point_hessian(q[c], Xb[b] - Xb[c]) for c in third)
            ga, gb = sum(grad["point"](c, a) for c in third), sum(grad["point"](c, b) for c in third)
            out["point + quadrupole"][ix] += (np.einsum("a,atk->tk", ga, Xa) + np.einsum("a,atk->tk", gb, Ya)
                                              + 0.5 * np.einsum("ab,abtk->tk", ha, X2) + 0.5 * np.einsum("ab,abtk->tk", hb, Y2))
            out["exact potential"][ix] += sum(exact_potential_terms(eng, C0, Tall, occ_frag, t_frag, Vcl[c], a, b, c) for c in third)
    if extra:
        out.update(blocking(eng, space, Pm, C0, Tall, occ_frag, t_frag, off, sides, Vcl))
    return {k: Pm.T @ (4.0 * g[space.mask]) for k, g in out.items()}


def blocking(eng, space, Pm, C0, Tall, occ_frag, t_frag, off, sides, Vcl):
    """With V_C i expanded in the site functions of i's own site (occupied + targets), the five terms collapse to

        g / 4 = - (tau tau^T)_tt' V^A_t'i  +  V^A_tk (s^T s)_ki  -  Theta_tt' V^B_t'j s_ji

    V^A_ti = <t | V_C | i> on site A: the classical drive of C on A at the level of single rotations; Theta: overlap of
    the targets of A with the targets of B. 'blocking': with the exact one-centre blocks. 'blocking, modes': the
    rotation-level drive rebuilt from the mode-level classical drive, g = K Bm K_on^-1 d (exact for the probes that
    define the modes), so that only d_es of the model is needed."""
    S = eng.S
    n = len(sides)
    rf = t_frag[space.tidx]
    lift = [X["sp"]["K"] @ X["sp"]["Bm"] @ np.linalg.inv(X["sp"]["Pi_inv"]) for X in sides]
    # rotation-level classical drive of c on a: exact, and lifted from the modes
    drive, drive_m = {}, {}
    for a in range(n):
        ta, ca = t_frag == a, occ_frag == a
        for c in range(n):
            if c == a:
                continue
            M = np.zeros((Tall.shape[1], C0.shape[1]))
            M[np.ix_(ta, ca)] = Tall[:, ta].T @ Vcl[c] @ C0[:, ca]
            drive[a, c] = M[np.ix_(ta, ca)]
            v = M[space.mask]
            vec = np.zeros(space.n)
            vec[rf == a] = lift[a] @ (Pm[:, off[a]:off[a + 1]].T @ v)
            L = np.zeros_like(M)
            L[space.mask] = vec
            drive_m[a, c] = L[np.ix_(ta, ca)]
    out = {"blocking": np.zeros((Tall.shape[1], C0.shape[1])), "blocking, modes": np.zeros((Tall.shape[1], C0.shape[1]))}
    for a, b in itertools.permutations(range(n), 2):
        ta, tb, ca, cb = t_frag == a, t_frag == b, occ_frag == a, occ_frag == b
        tau, s, theta = Tall[:, ta].T @ S @ C0[:, cb], C0[:, cb].T @ S @ C0[:, ca], Tall[:, ta].T @ S @ Tall[:, tb]
        for key, dr in (("blocking", drive), ("blocking, modes", drive_m)):
            for c in range(n):
                if c in (a, b):
                    continue
                out[key][np.ix_(ta, ca)] += -tau @ tau.T @ dr[a, c] + dr[a, c] @ (s.T @ s) - theta @ dr[b, c] @ s
    return out


if __name__ == "__main__":
    sd, fd = sys.argv[1:3]
    cfg = json.load(open(f"{sd}/species.json"))["config"]
    fits = json.load(open(f"{fd}/shells.json"))["species"]
    sides, rows = {}, []
    tot = {"mb": 0.0}
    for path in sys.argv[3:]:
        z = np.load(path, allow_pickle=True)
        sym = [str(v) for v in z["symbols"]]
        for v in set(sym):
            if v not in sides:
                sides[v] = pt.load_side(sd, fd, fits, v)
        d = many_body(cfg, [sides[v] for v in sym], z["coords"], fits)
        Ki = np.linalg.inv(z["K_on"])
        w = lambda v: float(v @ Ki @ v)
        row = {"name": path.split("/")[-1][:-4], "many_body": 0.5 * w(z["d_mb"]) * KJ,
               **{k: 0.5 * w(d[k] - z["d_mb"]) * KJ for k in d}}
        rows.append(row)
        tot["mb"] += row["many_body"]
        for k in d:
            tot[k] = tot.get(k, 0.0) + row[k]
        print(f"{row['name']:34s} many-body {row['many_body']:7.3f}   residual: " + "  ".join(f"{k} {row[k]:.3f}" for k in d), flush=True)
        json.dump(rows, open("runs/second_order_blocking.json", "w"), indent=1)
    print(f"unexplained fraction over {len(rows)} frames: " + "  ".join(f"{k} {v / tot['mb']:.3f}" for k, v in tot.items() if k != "mb"))
