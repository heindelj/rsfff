#!/usr/bin/env python3
"""The drive of a cluster to all orders in the overlap, from closed-form pieces only.

    python m4f_allorder.py species_wb97mv_tzvpd_m22i shell_fits runs/cluster_pieces/*.npz

    g / 4 = (W_T - tau sigma^-1 W_O) sigma^-1,        d_a = B_a^T g (rotations of site a)

    sigma, tau     overlaps of the occupied orbitals / of the targets with the occupied orbitals of other sites
                   (Slater integrals of the fitted site functions, slater_orbitals.pair_integrals)
    W              the field of the other sites on each occupied orbital i of site a; rows P:
        P on a     sum_c <P_a | V_c | i_a>, one-centre:  targets x valence = K Bm K_on^-1 d_es(a <- c) / 4 (the classical
                   drive of the model, lifted from the modes to single rotations); occupied x occupied = -q_c / R on the
                   diagonal; + the separable exact exchange S K_c S^T
        P on b     <P_b | V_b | i_a>, two-centre: kinetic form for occupied P, image form for target P (as in m4f.py)
                   + sum_{c != a, b} sum_P' <P_b | P'_a> <P'_a | V_c | i_a>   (third sites through a's site functions,
                   classical part of V_c only)

sigma couples all occupied orbitals of the cluster, so the result is not a sum over pairs: evaluated on the cluster
and on each of its pairs, the difference is the model's many-body drive. Added to each pieces file: d_ao (cluster),
d_ao_pairsum, mb_ao (n, nmax). No ECP ions yet.
"""
import argparse
import itertools
import json
import os
import time

import numpy as np

import exchange_terms as et
import m4f
import pair_targets as pt
import site_drive as sd
import slater_kernels as sk
import slater_orbitals as so

BOHR, NSL, KJ = pt.BOHR, m4f.NSL, 2625.4996
_PAIR = {}


def classical_drives(species, symbols, X):
    """des[a][c]: closed-form classical drive of site c on the modes of site a (full mode vector of a)."""
    n = len(symbols)
    q = {s: species[s].q for s in set(symbols)}
    des = [[None] * n for _ in range(n)]
    for i, j in itertools.combinations(range(n), 2):
        a, b = (i, j) if (-q[symbols[i]], symbols[i]) <= (-q[symbols[j]], symbols[j]) else (j, i)
        key = (symbols[a], symbols[b])
        if key not in _PAIR:
            _PAIR[key] = sk.Pair(species[key[0]], species[key[1]])
        _, dA, dB, _ = _PAIR[key].evaluate(X[b] - X[a])
        for site, other, d in ((a, b, dA), (b, a, dB)):
            v = np.zeros(len(species[symbols[site]].K_on)) if False else None
            des[site][other] = d
    return des


def build(cfg, sides, species, symbols, coords_ang):
    """sigma, tau and the parts of W (occupied rows W_O, target rows W_T) of a cluster, in the order of the sites."""
    global _CFG
    _CFG = cfg
    n = len(symbols)
    X = np.asarray(coords_ang) / BOHR
    S_ = [sides[s] for s in symbols]
    site = [sd.site_matrices(cfg, x) for x in S_]
    fits = [so.fit_species(cfg, x, NSL) for x in S_]
    nocc = [s["nocc"] for s in site]
    ncore = [s["ncore"] for s in site]
    ns = [s["Phi"].shape[1] for s in site]
    nt = [ns[a] - nocc[a] for a in range(n)]
    oo, to = np.concatenate([[0], np.cumsum(nocc)]), np.concatenate([[0], np.cumsum(nt)])
    q = [x["q"] for x in S_]
    des = classical_drives(species, symbols, X)
    PI = {(a, b): so.pair_integrals(fits[a], fits[b], X[b] - X[a]) for a, b in itertools.permutations(range(n), 2)}
    sigma, tau = np.eye(oo[-1]), np.zeros((to[-1], oo[-1]))
    for (a, b), (Sab, _, _) in PI.items():
        sigma[oo[a]:oo[a + 1], oo[b]:oo[b + 1]] = Sab[:nocc[a], :nocc[b]]
        tau[to[a]:to[a + 1], oo[b]:oo[b + 1]] = Sab[nocc[a]:, :nocc[b]]
    names = ("one_tv", "one_oo", "one_x", "two", "third")
    W_O = {k: np.zeros((oo[-1], oo[-1])) for k in names}
    W_T = {k: np.zeros((to[-1], oo[-1])) for k in names}
    for a in range(n):
        na, nv = nocc[a], nocc[a] - ncore[a]
        idx = np.array(species[symbols[a]].index)
        L = m4f.lift(S_[a])
        one, one_cl = {}, {}
        cols = slice(oo[a], oo[a + 1])
        for c in range(n):
            if c == a:
                continue
            d = np.zeros(L.shape[1])
            d[idx] = des[a][c]
            tv = np.zeros((ns[a], na))
            tv[na:, ncore[a]:] = (L @ d).reshape(nt[a], nv) / 4.0
            occ = np.zeros((ns[a], na))
            occ[:na] = occupied_block(S_[a], species, symbols[a], symbols[c], X[c] - X[a], q[c])
            Sac = PI[a, c][0]
            ex = Sac @ site[c]["Kx"] @ Sac[:na].T
            one[c] = tv + occ + ex
            one_cl[c] = tv + occ
            for k, M in (("one_tv", tv), ("one_oo", occ), ("one_x", ex)):
                W_O[k][oo[a]:oo[a + 1], cols] += M[:na]
                W_T[k][to[a]:to[a + 1], cols] += M[na:]
        tot = sum(one_cl.values())                        # third sites: classical part only (their exchange through the
                                                          # expansion does more harm than leaving it out)
        for b in range(n):
            if b == a:
                continue
            Sba, Tba, Simg = PI[b, a]
            nb = nocc[b]
            W_O["two"][oo[b]:oo[b + 1], cols] = (site[b]["eps"][:, None] * Sba[:nb, :na] - Tba[:nb, :na]
                                                 - site[b]["vxc"][:nb, :] @ Sba[:, :na])
            W_T["two"][to[b]:to[b + 1], cols] = Simg[:, :na]
            third = Sba @ (tot - one_cl[b])
            W_O["third"][oo[b]:oo[b + 1], cols] = third[:nb]
            W_T["third"][to[b]:to[b + 1], cols] = third[nb:]
    return dict(sigma=sigma, tau=tau, W_O=W_O, W_T=W_T, oo=oo, to=to, ncore=ncore, sides=S_, PI=PI, nocc=nocc)


OCC_BLOCK = "point"
_CFG = None


def occupied_block(Xa, species, sym_a, sym_c, Rvec, q_c):
    """<m_a | V_c | i_a> between the occupied orbitals of a: the classical potential of site c at displacement Rvec.
    'point': -q_c / R on the diagonal. 'fit': Coulomb integral of the fitted products of occupied orbitals with the
    frozen charge of c (occupied_density.py)."""
    if OCC_BLOCK == "point":
        return -q_c / np.linalg.norm(Rvec) * np.eye(Xa["site"]["nocc"])
    import occupied_density as od
    od.fit_species(_CFG, Xa)
    return od.block(Xa, species[sym_c], Rvec, key=(sym_a, sym_c))


def solve(p, W_O=None, W_T=None):
    """Mode-level drive per site from the parts (optionally with W_O / W_T replaced)."""
    W_O = sum(p["W_O"].values()) if W_O is None else W_O
    W_T = sum(p["W_T"].values()) if W_T is None else W_T
    si = np.linalg.inv(p["sigma"])
    g = (W_T - p["tau"] @ si @ W_O) @ si
    oo, to = p["oo"], p["to"]
    out = []
    for a, X in enumerate(p["sides"]):
        M = g[to[a]:to[a + 1], oo[a] + p["ncore"][a]:oo[a + 1]]
        out.append(X["sp"]["Bm"].T @ (4.0 * M).ravel())
    return out


def cluster_drive(cfg, sides, species, symbols, coords_ang):
    """List of mode-level drives (d_es + d_x) per site."""
    return solve(build(cfg, sides, species, symbols, coords_ang))


def frame(cfg, sides, species, symbols, coords):
    """Cluster drive, sum of the pair drives, and their difference, each (n, nmax)."""
    n = len(symbols)
    full = cluster_drive(cfg, sides, species, symbols, coords)
    nmax = max(len(v) for v in full)
    pad = lambda v: np.pad(v, (0, nmax - len(v)))
    d = np.stack([pad(v) for v in full])
    ps = np.zeros_like(d)
    for i, j in itertools.combinations(range(n), 2):
        p = cluster_drive(cfg, sides, species, [symbols[i], symbols[j]], [coords[i], coords[j]])
        ps[i] += pad(p[0])
        ps[j] += pad(p[1])
    return d, ps, d - (ps if n > 2 else d)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("species_dir")
    ap.add_argument("fits_dir")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--occ", default="fit", choices=("point", "fit"), help="occupied x occupied one-centre blocks")
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    OCC_BLOCK = a.occ
    cfg = json.load(open(f"{a.species_dir}/species.json"))["config"]
    fits = json.load(open(f"{a.fits_dir}/shells.json"))["species"]
    species = sk.load(f"{a.fits_dir}/shells.json")
    sides = {}
    for path in a.files:
        z = dict(np.load(path, allow_pickle=True))
        if "mb_ao" in z and not a.redo:
            continue
        z = {k: v for k, v in z.items() if k not in ("d_ao", "d_ao_pairsum", "mb_ao")}
        sym = [str(s) for s in z["symbols"]]
        for s in set(sym):
            if s not in sides:
                sides[s] = pt.load_side(a.species_dir, a.fits_dir, fits, s)
                et.monomer_matrices(cfg, sides[s])
        t0 = time.time()
        d, ps, mb = frame(cfg, sides, species, sym, z["coords"])
        np.savez_compressed(path, **z, d_ao=d, d_ao_pairsum=ps, mb_ao=mb)
        off, n = z["off"], len(sym)
        flat = lambda v: np.concatenate([v[i, :off[i + 1] - off[i]] for i in range(n)])
        Ki = np.linalg.inv(z["K_on"])
        w = lambda v: 0.5 * float(v @ Ki @ v) * KJ
        print(f"{os.path.basename(path)[:-4]:34s} many-body {w(z['d_mb']):7.3f}  left by the model {w(flat(mb) - z['d_mb']):7.3f}   "
              f"drive error: pair model {w(flat(ps) - z['d_pairsum']):7.3f}  cluster {w(flat(d) - z['d']):7.3f}  [{time.time() - t0:.0f} s]", flush=True)
