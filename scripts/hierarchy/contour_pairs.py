#!/usr/bin/env python3
"""Companion of contour_ref.py: the same fixed-F0 quantities for every isolated pair of a cluster (the pair's own F0),
so that the many-body parts can be split into algebra (contour_ref's loops) and matrix elements.

    python contour_pairs.py species_dir shell_fits cluster_frames.json --ref runs/contour_ref.json [--out runs/contour_pairs.json]

q = 2 tr[(sigma^-1 - 1) F_OO] (first-order energy of the Pauli density); pol, all as in contour_ref.py. kJ/mol."""
import argparse, itertools, json, os
import numpy as np
import hierarchy as hy, pair_targets as pt, cluster_targets as ct
import contour_ref as cr

KJ = hy.KJ


def one(cfg, sides, coords, response=True):
    eng, space, Pm, C0, off, ex = ct.frozen_cluster(cfg, sides, coords)
    E, g, st = space.energy_gradient()
    F = st["F"]
    e0 = 2.0 * float(np.sum(F * st["P"]))
    out = dict(q=(e0 - 2.0 * float(np.trace(C0.T @ F @ C0))) * KJ)
    if response:
        e2, x2, _ = cr.second_order(space, st, g)
        out["pol"] = cr.all_order(space, F, x2, e0)[0] * KJ
        occ_val = space.mask.any(axis=0)
        full = hy.Space(eng, C0, ex["Tall"], np.broadcast_to(occ_val[None, :], space.mask.shape).copy())
        gf = full.gradient(st, F)
        e2f, x2f, _ = cr.second_order(full, st, gf)
        out["all"] = cr.all_order(full, F, x2f, e0)[0] * KJ
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("species_dir"); ap.add_argument("fits_dir"); ap.add_argument("frames")
    ap.add_argument("--ref", default="runs/contour_ref.json"); ap.add_argument("--out", default="runs/contour_pairs.json")
    a = ap.parse_args()
    cfg = json.load(open(f"{a.species_dir}/species.json"))["config"]
    fits = json.load(open(f"{a.fits_dir}/shells.json"))["species"]
    frames = json.load(open(a.frames))
    done = json.load(open(a.out)) if os.path.exists(a.out) else []
    have = {r["name"] for r in done}
    sides = {}
    for ref in json.load(open(a.ref)):
        if ref["name"] in have:
            continue
        f = frames[int(ref["name"][:3])]
        for s in set(f["symbols"]):
            if s not in sides:
                sides[s] = pt.load_side(a.species_dir, a.fits_dir, fits, s)
        sd = [sides[s] for s in f["symbols"]]
        c = one(cfg, sd, f["coords"], response=False)
        p = dict(q=0.0, pol=0.0, all=0.0)
        for i, j in itertools.combinations(range(len(sd)), 2):
            o = one(cfg, [sd[i], sd[j]], [f["coords"][i], f["coords"][j]])
            for k in p:
                p[k] += o[k]
        row = dict(name=ref["name"], n=len(sd), q_cluster=c["q"], q_pairs=p["q"], pol_pairs=p["pol"], all_pairs=p["all"])
        done.append(row)
        json.dump(done, open(a.out, "w"), indent=1)
        print(f"{row['name']:36s} q {c['q']:9.2f} pairs {p['q']:9.2f} | pol pairs {p['pol']:8.2f} (cluster {ref['pol']:8.2f}) | all pairs {p['all']:8.2f} (cluster {ref['all']:8.2f})", flush=True)
