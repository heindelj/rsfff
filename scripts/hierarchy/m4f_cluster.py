#!/usr/bin/env python3
"""Closed-form level-4 pieces of a cluster, per neighbour, and the overlap-weighted channels of its sites.

    python m4f_cluster.py species_wb97mv_tzvpd_m22i shell_fits runs/clusters/*.npz [--out runs/cluster_pieces]

For every ordered pair (i <- j) of a stored cluster (cluster_targets.py) the pair model of m4f.py at the cluster's
own orientation gives the drive of j on i's modes and j's contribution to i's on-site stiffness; T is summed. The channels are rsfff.ff.cmm.channels.channels_from_pairs with the weights

    w_ij = <rho_i | rho_j>            overlap of the two frozen shell densities (closed form), switched on as in cmm
    s_ij = E_elst,ij w_ij             signed by the pair's frozen electrostatic energy

so the three-body columns are exactly zero for a pair. Also the centroid features of the many-body network
(centroid_features): the frozen potential of the third sites at the centroid of each pair's density overlap, relative
to its value at the two sites. Written per frame: everything in the cluster file plus
des_pair, dx_pair, dxao_pair (n, n, nmax: the classical drive of j on i, its exchange drive in the first-order
closure and in the all-order pair expression), cen_a, cen_b, cen_lambda (n, n), o2_pair (the second-order
overlap factor tau s of the pair, to be multiplied by phi_i + phi_j), T, G_pair (n, n, nmax, nmax), channels (n, 17), w (n, n), e_elst (n, n).
"""
import argparse
import itertools
import json
import os
import time

import numpy as np

import exchange_terms as et
import m4f
import m4f_allorder as ao
import pair_targets as pt
import slater_kernels as sk

BOHR = pt.BOHR
_OVL = {}


def density_overlap(species, a, b, R):
    """<rho_a | rho_b> (electrons^2 / bohr^3) of the frozen shell densities at separations R (bohr)."""
    key = (a, b) if a <= b else (b, a)
    if key not in _OVL:
        _OVL[key] = sk.radial_pair(species[key[0]].shells, species[key[1]].shells, coulomb=False)
    return _OVL[key].F(np.atleast_1d(R))[:, 0]


def channels(species, symbols, coords_ang):
    import torch
    from rsfff.ff.cmm import channels as ch
    n = len(symbols)
    X = np.asarray(coords_ang) / BOHR
    ii, jj, w, s, dr = [], [], [], [], []
    W, E = np.zeros((n, n)), np.zeros((n, n))
    for i, j in itertools.permutations(range(n), 2):
        Rv = X[j] - X[i]
        R = np.linalg.norm(Rv)
        a, b = _canonical(symbols, i, j, {s: species[s].q for s in set(symbols)})
        key = (symbols[a], symbols[b])
        if key not in et._PAIRS:
            et._PAIRS[key] = sk.Pair(species[key[0]], species[key[1]])
        E[i, j] = float(et._PAIRS[key].r_ff.F(np.array([R]))[0, 0])
        W[i, j] = density_overlap(species, *key, R)[0]
        ii.append(i), jj.append(j), dr.append(Rv)
    O = torch.tensor([W[i, j] for i, j in zip(ii, jj)])
    wt = ch.overlap_switch(O) * O.clamp(min=0.0)
    st = torch.tensor([E[i, j] for i, j in zip(ii, jj)]) * wt
    C = ch.channels_from_pairs(n, torch.tensor(ii), torch.tensor(np.array(dr)), wt, st)
    return C.numpy(), W, E


def _canonical(symbols, i, j, q):
    """Order a pair as the radial-function cache has it (cation first, else alphabetical): returns (first, second)."""
    a, b = symbols[i], symbols[j]
    return (i, j) if (-q[a], a) <= (-q[b], b) else (j, i)


def pieces(cfg, sides_by_sym, species, symbols, coords_ang, off, with_G=False):
    """Per ordered pair (i <- j): classical drive des, exchange drive of the first-order closure dx and of the
    all-order pair expression dxao (m4f_allorder on the pair alone), the overlap factor o2; T summed."""
    n, N = len(symbols), int(off[-1])
    nmax = int(np.diff(off).max())
    X = np.asarray(coords_ang) / BOHR
    q = {s: sides_by_sym[s]["q"] for s in set(symbols)}
    T = np.zeros((N, N))
    des, dx, G = np.zeros((n, n, nmax)), np.zeros((n, n, nmax)), np.zeros((n, n, nmax, nmax))
    o2, dxao = np.zeros((n, n, nmax)), np.zeros((n, n, nmax))
    for i, j in itertools.combinations(range(n), 2):
        i, j = _canonical(symbols, i, j, q)
        A, B = sides_by_sym[symbols[i]], sides_by_sym[symbols[j]]
        if symbols[i] == symbols[j]:
            B = dict(B)
        m = m4f.model(cfg, A, B, None, species, Rvec=X[j] - X[i], with_G=with_G)
        na, nb = off[i + 1] - off[i], off[j + 1] - off[j]
        gi, gj = np.arange(off[i], off[i + 1]), np.arange(off[j], off[j + 1])
        T[np.ix_(gi, gj)] += m["T"][:na, na:]
        T[np.ix_(gj, gi)] += m["T"][na:, :na]
        des[i, j, :na], des[j, i, :nb] = m["d_es"][:na], m["d_es"][na:]
        dx[i, j, :na], dx[j, i, :nb] = m["d_x"][:na], m["d_x"][na:]
        o2[i, j, :na], o2[j, i, :nb] = m["o2"][:na], m["o2"][na:]
        G[i, j, :na, :na], G[j, i, :nb, :nb] = m["G"][:na, :na], m["G"][na:, na:]
        da, db = ao.cluster_drive(cfg, sides_by_sym, species, [symbols[i], symbols[j]], [coords_ang[i], coords_ang[j]])
        dxao[i, j, :na], dxao[j, i, :nb] = da - m["d_es"][:na], db - m["d_es"][na:]
    return des, T, dx, G, o2, dxao


_LAM = {}


def overlap_centroid(species, a, b, R):
    """(lambda, width): the centroid of the overlap of the frozen shell densities of a and b sits at
    R_a + lambda (R_b - R_a); width is the rms radius of that overlap distribution about its centroid, per Cartesian
    direction. Closed form, from three overlap integrals of spherical Slater terms: with w = <rho_a | rho_b>,
        lambda = F_1[g_a, rho_b] / w        g_a: z rho_a = d_z g_a (the l = 1 parent of r e^(-b r) per shell)
        <r_a^2> = <r^2 rho_a | rho_b> / w,  width^2 = (<r_a^2> - (lambda R)^2) / 3
    (until 2026-12-01 a two-centre quadrature tabulated in R; the two agree to 1e-4)."""
    import slater_orbitals as so
    key = (a, b)
    if key not in _LAM:
        A, B = species[a], species[b]
        dip = [(n * b_ ** 3 / (8 * np.pi) * wt, k, zeta) for n, _, b_ in A.shells for wt, k, zeta in so.primitive_parent(1, 0, b_)]
        r2 = [(12.0 * n / b_ ** 2, 2, b_) for n, _, b_ in A.shells]
        _LAM[key] = tuple(sk.radial_pair(t, B.shells, coulomb=False) for t in (A.shells, dip, r2))
    rw, rd, r2 = _LAM[key]
    Ra = np.array([float(R)])
    w = rw.F(Ra)[0, 0]
    lam = rd.F(Ra)[1, 0] / w
    return float(lam), float(np.sqrt(max(r2.F(Ra)[0, 0] / w - (lam * R) ** 2, 0.0) / 3.0))


def frozen_potential(sp, r):
    """Potential energy of an electron at distance r (bohr) from the frozen charge of a species, penetration included."""
    q_in = sp.Z - sum(nn * (1.0 - np.exp(-b_ * r) * (1.0 + 0.5 * b_ * r)) for nn, _, b_ in sp.shells)
    return -q_in / r


def centroid_features(species, symbols, coords_ang):
    """(n, n) Delta_a[i, j], Delta_b[i, j] for the ordered pair (i <- j): sum over the third sites c of
    V_c(r_ij) - V_c(R_i) and of V_c(r_ij) - V_c(R_j), r_ij the centroid of the i-j density overlap; and lambda.
    At the centroid the potential is that seen by a distribution of the overlap's width (distance softened to
    sqrt(d^2 + width^2)), so a third ion sitting inside the overlap region gives a finite value."""
    X = np.asarray(coords_ang) / BOHR
    n = len(symbols)
    Da, Db, lam = np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n))
    for i, j in itertools.permutations(range(n), 2):
        R = np.linalg.norm(X[j] - X[i])
        lam[i, j], width = overlap_centroid(species, symbols[i], symbols[j], R)
        rc = X[i] + lam[i, j] * (X[j] - X[i])
        for c in range(n):
            if c in (i, j):
                continue
            sp = species[symbols[c]]
            vc = frozen_potential(sp, np.sqrt(np.sum((rc - X[c]) ** 2) + width ** 2))
            Da[i, j] += vc - frozen_potential(sp, np.linalg.norm(X[i] - X[c]))
            Db[i, j] += vc - frozen_potential(sp, np.linalg.norm(X[j] - X[c]))
    return Da, Db, lam


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("species_dir")
    ap.add_argument("fits_dir")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default="runs/cluster_pieces")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--features-only", action="store_true", help="recompute the centroid features of existing pieces files")
    a = ap.parse_args()
    ao.OCC_BLOCK = "fit"
    os.makedirs(a.out, exist_ok=True)
    cfg = json.load(open(f"{a.species_dir}/species.json"))["config"]
    fits = json.load(open(f"{a.fits_dir}/shells.json"))["species"]
    species = sk.load(f"{a.fits_dir}/shells.json")
    sides = {}
    if a.features_only:
        for path in a.files:
            z = dict(np.load(path, allow_pickle=True))
            if "dxao_pair" not in z:
                continue
            z["cen_a"], z["cen_b"], z["cen_lambda"] = centroid_features(species, [str(s) for s in z["symbols"]], z["coords"])
            np.savez_compressed(path, **z)
        raise SystemExit
    for path in a.files:
        name = os.path.basename(path)[:-4]
        if os.path.exists(f"{a.out}/{name}.npz") and not a.redo:
            continue
        z = dict(np.load(path, allow_pickle=True))
        sym = [str(s) for s in z["symbols"]]
        for s in set(sym):
            if s not in sides:
                sides[s] = pt.load_side(a.species_dir, a.fits_dir, fits, s)
                et.monomer_matrices(cfg, sides[s])
        t0 = time.time()
        des, T, dx, G, o2, dxao = pieces(cfg, sides, species, sym, z["coords"], z["off"])
        C, W, E = channels(species, sym, z["coords"])
        Da, Db, lam = centroid_features(species, sym, z["coords"])
        keep = {}
        if os.path.exists(f"{a.out}/{name}.npz"):                  # results other scripts added to the pieces file
            old_ = np.load(f"{a.out}/{name}.npz", allow_pickle=True)
            keep = {k: old_[k] for k in ("d_ao", "d_ao_pairsum", "mb_ao") if k in old_.files}
        np.savez_compressed(f"{a.out}/{name}.npz", **z, **keep, des_pair=des, T=T, dx_pair=dx, dxao_pair=dxao, o2_pair=o2,
                            channels=C, w=W, e_elst=E, cen_a=Da, cen_b=Db, cen_lambda=lam)
        # the closed-form pair drive against the exact pair drive (both summed over neighbours)
        n, off = len(sym), z["off"]
        dm = np.concatenate([(des + dx)[i, :, :off[i + 1] - off[i]].sum(0) for i in range(n)])
        print(f"{name:34s} |d model - d pair sums| / |d| {np.linalg.norm(dm - z['d_pairsum']) / np.linalg.norm(z['d_pairsum']):.3f}   "
              f"max three-body channel {np.abs(C[:, 2:]).max():.2e}  [{time.time() - t0:.0f} s]", flush=True)
