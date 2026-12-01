#!/usr/bin/env python3
"""How pairwise are the level-4 targets?  For a stored cluster run, repeat the calculation for every pair of its
sites at the cluster's own coordinates and set the cluster's d_x, d_es, T and G against the sums of the pair values.

    python manybody_targets.py runs/ct_model/ClNaCl_2.8_90_m9 [--out runs/manybody]
"""
import argparse
import itertools
import json
import os

import numpy as np
from pyscf.data import elements

import ct_model_frames as cf
import hierarchy as hy

BOHR, KJ = 0.52917721092, 2625.4996


def solve(K, d):
    z = -np.linalg.solve(K, d)
    return 0.5 * d @ z, z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("--out", default="runs/manybody")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    c = np.load(a.prefix + ".npz", allow_pickle=True)
    sym = [elements.ELEMENTS[z] for z in c["atom_numbers"]]
    xyz = c["atom_coords"] * BOHR
    n, nm = len(sym), 9
    name = os.path.basename(a.prefix)
    sl = lambda i: slice(nm * i, nm * (i + 1))
    P = {k: np.zeros_like(c[k]) for k in ("T", "G", "d_es", "d_x")}
    e_pairs = 0.0
    for i, j in itertools.combinations(range(n), 2):
        pre = f"{a.out}/{name}_pair{i}{j}"
        if not os.path.exists(pre + ".npz"):
            cfg = cf.config([sym[i], sym[j]], [xyz[i], xyz[j]], pre, "m9", level0=False, level1=False, level2=False,
                            vv10=False, dispersion=False)
            with open(pre + ".log", "w") as fh:
                hy.run(cfg, out=fh)
        p = np.load(pre + ".npz", allow_pickle=True)
        e_pairs += solve(p["K4"], p["d_es"] + p["d_x"])[0]
        for (u, gu), (v, gv) in itertools.product(((0, i), (1, j)), repeat=2):
            for k in ("T", "G"):
                P[k][sl(gu), sl(gv)] += p[k][sl(u), sl(v)]
        for u, gu in ((0, i), (1, j)):
            for k in ("d_es", "d_x"):
                P[k][sl(gu)] += p[k][sl(u)]
    frag = np.repeat(np.arange(n), nm)
    on = frag[:, None] == frag[None, :]
    rel = lambda x, y: float(np.linalg.norm(x - y) / np.linalg.norm(x))
    out = {"name": name, "sites": sym}
    out["d_x"] = {"norm": float(np.linalg.norm(c["d_x"])), "three_body_rel": rel(c["d_x"], P["d_x"])}
    out["d_es"] = {"norm": float(np.linalg.norm(c["d_es"])), "three_body_rel": rel(c["d_es"], P["d_es"])}
    for k in ("T", "G"):
        out[k + "_offsite"] = {"norm": float(np.linalg.norm(c[k][~on])), "three_body_rel": rel(c[k][~on], P[k][~on])}
        out[k + "_onsite"] = {"norm": float(np.linalg.norm(c[k][on])),
                              "three_body_rel": rel(c[k][on], P[k][on]) if np.linalg.norm(c[k][on]) > 0 else 0.0}
    Kon = c["K_on"]
    e_true, z_true = solve(c["K4"], c["d_es"] + c["d_x"])
    e_pk, z_pk = solve(Kon + P["T"] + P["G"], P["d_es"] + P["d_x"])
    e_mix_d, _ = solve(c["K4"], P["d_es"] + P["d_x"])
    e_mix_k, _ = solve(Kon + P["T"] + P["G"], c["d_es"] + c["d_x"])
    e_noG, _ = solve(Kon + c["T"], c["d_es"] + c["d_x"])
    out["energy_kjmol"] = {"level4_cluster_targets": e_true * KJ, "level4_pair_targets": e_pk * KJ,
                           "pair_drive_cluster_kernel": e_mix_d * KJ, "cluster_drive_pair_kernel": e_mix_k * KJ,
                           "sum_of_pair_level4": e_pairs * KJ, "cluster_targets_without_G": e_noG * KJ}
    out["moments_rel_error_pair_targets"] = rel(z_true, z_pk)
    json.dump(out, open(f"{a.out}/{name}.manybody.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
