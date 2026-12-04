#!/usr/bin/env python3
"""Exact level-4 targets of a cluster from the species files, and their strictly many-body parts.

    python cluster_targets.py species_wb97mv_tzvpd_m22i shell_fits cluster_frames.json [--rows 0,2,4] [--out runs/clusters]

For a frame (symbols, coords in Angstrom; one ion or atom per site) one Fock build at the frozen state and one
response build per mode give  d = P^T g  and  K4 = P^T K P  in the lab frame (the modes of a spherical species are
the same at every orientation). The same calculation on every pair of sites at the cluster's own coordinates gives
the pair values, so that

    d_mb = d - sum_pairs d_pair                (d_es is exactly pairwise, so this is the many-body part of d_x)
    K_mb = K4 - K_on - sum_pairs (K4_pair - K_on)      (T is exactly pairwise: the many-body part of G)

--drive-only skips K4 (the many-body effect on the energy is almost entirely in the drive).
Written per frame: symbols, coords, labels, offsets, K_on, d, K4, d_pair (n, n, max modes: site i driven by j alone),
K_pairsum, d_mb, K_mb, and the level-4 energies of the cluster and of the pair sums.
"""
import argparse
import itertools
import json
import os
import time

import numpy as np
import scipy.linalg as sla

import hierarchy as hy
import pair_targets as pt

KJ, BOHR = hy.KJ, pt.BOHR


def frozen_cluster(cfg, sides, coords_ang):
    atoms = [(X["sym"], tuple(map(float, c))) for X, c in zip(sides, coords_ang)]
    mol = hy.make_mol(atoms, set(range(len(sides))), sum(X["q"] for X in sides), cfg)
    eng = hy.Engine(mol, cfg)
    sl = mol.aoslice_by_atom()[:, 2:]
    occ, tar, occ_frag, occ_val, t_frag = [], [], [], [], []
    for k, X in enumerate(sides):
        sp = X["sp"]
        C, T = np.zeros((mol.nao, sp["C_occ"].shape[1])), np.zeros((mol.nao, sp["targets"].shape[1]))
        C[sl[k, 0]:sl[k, 1]], T[sl[k, 0]:sl[k, 1]] = sp["C_occ"], sp["targets"]
        occ.append(C)
        tar.append(T)
        nocc, ncore = C.shape[1], int(sp["ncore"])
        occ_frag += [k] * nocc
        occ_val += [False] * ncore + [True] * (nocc - ncore)
        t_frag += [k] * T.shape[1]
    C0, Tall = np.concatenate(occ, axis=1), np.concatenate(tar, axis=1)
    occ_frag, occ_val, t_frag = np.array(occ_frag), np.array(occ_val), np.array(t_frag)
    mask = (t_frag[:, None] == occ_frag[None, :]) & occ_val[None, :]
    space = hy.Space(eng, C0, Tall, mask)
    rf = t_frag[space.tidx]
    nm = [X["sp"]["Bm"].shape[1] for X in sides]
    off = np.concatenate([[0], np.cumsum(nm)])
    Pm = np.zeros((space.n, off[-1]))
    for k, X in enumerate(sides):
        Pm[rf == k, off[k]:off[k + 1]] = X["sp"]["Bm"]
    return eng, space, Pm, C0, off, dict(Tall=Tall, occ_frag=occ_frag, t_frag=t_frag, slices=sl, mol=mol, atoms=atoms)


def targets(cfg, sides, coords_ang, kernel="full", stiffness=True):
    eng, space, Pm, C0, off, _ = frozen_cluster(cfg, sides, coords_ang)
    E, g, st = space.energy_gradient()
    K_on = sla.block_diag(*[X["sp"]["Pi_inv"] for X in sides])
    if not stiffness:                                   # the drive alone: one Fock build
        return dict(d=Pm.T @ g, K4=None, off=off, frozen=E - sum(float(X["sp"]["energy"]) for X in sides), K_on=K_on,
                    builds=eng.nbuild)
    w, v = np.linalg.eigh(C0.T @ eng.S @ C0)
    C_orth = C0 @ (v / np.sqrt(w)) @ v.T
    resp = eng.resp_full(C_orth) if kernel == "full" else eng.resp_jk
    K4 = Pm.T @ space.hess_vec(st, Pm, resp)
    return dict(d=Pm.T @ g, K4=0.5 * (K4 + K4.T), off=off, frozen=E - sum(float(X["sp"]["energy"]) for X in sides),
                K_on=sla.block_diag(*[X["sp"]["Pi_inv"] for X in sides]), builds=eng.nbuild)


def frame_targets(cfg, sides_by_sym, symbols, coords_ang, stiffness=True):
    sides = [sides_by_sym[s] for s in symbols]
    n = len(sides)
    c = targets(cfg, sides, coords_ang, stiffness=stiffness)
    off, N = c["off"], c["off"][-1]
    nmax = int(np.diff(off).max())
    d_pair = np.zeros((n, n, nmax))
    d_sum, K_sum = np.zeros(N), np.zeros((N, N))
    for i, j in itertools.combinations(range(n), 2):
        p = targets(cfg, [sides[i], sides[j]], [coords_ang[i], coords_ang[j]], stiffness=stiffness)
        po = p["off"]
        Kp = p["K4"] - p["K_on"] if stiffness else np.zeros_like(p["K_on"])
        gl = [np.arange(off[i], off[i + 1]), np.arange(off[j], off[j + 1])]
        lo = [np.arange(po[0], po[1]), np.arange(po[1], po[2])]
        for u, (a, b) in enumerate(((i, j), (j, i))):
            d_pair[a, b, :len(lo[u])] = p["d"][lo[u]]
            d_sum[gl[u]] += p["d"][lo[u]]
            for v in range(2):
                K_sum[np.ix_(gl[u], gl[v])] += Kp[np.ix_(lo[u], lo[v])]
    e = lambda K, d: pt.solve(K, d) * KJ
    base = dict(symbols=np.array(symbols), coords=np.array(coords_ang), off=off, K_on=c["K_on"], d=c["d"], d_pair=d_pair,
                d_pairsum=d_sum, d_mb=c["d"] - d_sum, frozen=c["frozen"], has_stiffness=stiffness,
                labels=np.array([str(l) for X in sides for l in X["sp"]["mode_label"]]))
    if not stiffness:
        return base
    return dict(has_stiffness=True, symbols=np.array(symbols), coords=np.array(coords_ang), off=off, K_on=c["K_on"], d=c["d"], K4=c["K4"],
                d_pair=d_pair, d_pairsum=d_sum, K_pairsum=K_sum, d_mb=c["d"] - d_sum, K_mb=c["K4"] - c["K_on"] - K_sum,
                labels=np.array([str(l) for X in sides for l in X["sp"]["mode_label"]]), frozen=c["frozen"],
                e4=e(c["K4"], c["d"]), e4_pairs=e(c["K_on"] + K_sum, d_sum), e4_pair_drive=e(c["K4"], d_sum),
                e4_pair_stiffness=e(c["K_on"] + K_sum, c["d"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("species_dir")
    ap.add_argument("fits_dir")
    ap.add_argument("frames")
    ap.add_argument("--rows", default="")
    ap.add_argument("--out", default="runs/clusters")
    ap.add_argument("--max-load", type=int, default=0,
                    help="skip frames with (basis functions x sites) above this: memory grows with it (about 4 MB per unit)")
    ap.add_argument("--min-load", type=int, default=0)
    ap.add_argument("--max-memory", type=int, default=0,
                    help="MB handed to PySCF; below about nao^4 bytes the two-electron integrals are not held in memory "
                         "(direct builds: slower per build, but large clusters fit)")
    ap.add_argument("--drive-only", action="store_true", help="skip the stiffness (one Fock build per cluster and pair)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg = json.load(open(f"{a.species_dir}/species.json"))["config"]
    if a.max_memory:
        cfg["method"]["max_memory"] = a.max_memory
    fits = json.load(open(f"{a.fits_dir}/shells.json"))["species"]
    frames = json.load(open(a.frames))
    rows = [int(r) for r in a.rows.split(",")] if a.rows else range(len(frames))
    sides = {}
    for r in rows:
        f = frames[r]
        name = f"{r:03d}_{f['set']}_{''.join(f['symbols'])}"
        if os.path.exists(f"{a.out}/{name}.npz"):
            continue
        for s in set(f["symbols"]):
            if s not in sides:
                sides[s] = pt.load_side(a.species_dir, a.fits_dir, fits, s)
        nao = sum(sides[s]["sp"]["C_occ"].shape[0] for s in f["symbols"])
        load = nao * len(f["symbols"])
        if (a.max_load and load > a.max_load) or load < a.min_load:
            continue
        t0 = time.time()
        t = frame_targets(cfg, sides, f["symbols"], f["coords"], stiffness=not a.drive_only)
        np.savez_compressed(f"{a.out}/{name}.npz", **t)
        if a.drive_only:
            print(f"{name:34s} drive only  |d_mb|/|d| {np.linalg.norm(t['d_mb']) / np.linalg.norm(t['d']):.3f}  [{time.time() - t0:.0f} s]", flush=True)
            continue
        print(f"{name:34s} level 4 {t['e4']:8.2f}  pair sums {t['e4_pairs']:8.2f}  (pair drive {t['e4_pair_drive']:8.2f}, pair stiffness "
              f"{t['e4_pair_stiffness']:8.2f})  |d_mb|/|d| {np.linalg.norm(t['d_mb']) / np.linalg.norm(t['d']):.3f}  [{time.time() - t0:.0f} s]",
              flush=True)
