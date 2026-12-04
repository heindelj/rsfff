#!/usr/bin/env python3
"""Exact level-4 stiffness of whole clusters (no pair calculations), for end-to-end energy checks.

    python cluster_stiffness.py species_dir fits_dir runs/cluster_pieces/NAME.npz ... [--out runs/cluster_k4] [--max-memory 1200]
    python cluster_stiffness.py --select runs/cluster_pieces e2e_frames.json     # choose the test frames (fixed seed)

One Fock build and one response build per mode of the cluster. Written per frame: K4, d, e4 (kJ/mol).
"""
import argparse
import glob
import json
import os
import time

import numpy as np

SIZES = {3: 14, 4: 10, 5: 6, 6: 5, 7: 2, 8: 1}


def select(folder, seed=0):
    rng = np.random.default_rng(seed)
    by = {}
    for f in sorted(glob.glob(f"{folder}/*.npz")):
        z = np.load(f, allow_pickle=True)
        n = len(z["symbols"])
        kinds = {str(s) for s in z["symbols"]}
        if n in SIZES and len(kinds) > 1 and "K4" not in z.files:       # mixed clusters; the ten stored trimers are added below
            by.setdefault(n, []).append(os.path.basename(f)[:-4])
    names = [os.path.basename(f)[:-4] for f in sorted(glob.glob(f"{folder}/*.npz")) if "K4" in np.load(f, allow_pickle=True).files]
    for n, k in SIZES.items():
        pool = by.get(n, [])
        names += [pool[i] for i in sorted(rng.permutation(len(pool))[:k])]
    return names


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("species_dir")
    ap.add_argument("fits_dir")
    ap.add_argument("files", nargs="*")
    ap.add_argument("--out", default="runs/cluster_k4")
    ap.add_argument("--max-memory", type=int, default=0)
    ap.add_argument("--select", action="store_true", help="species_dir = pieces folder, fits_dir = output json")
    a = ap.parse_args()
    if a.select:
        names = select(a.species_dir)
        json.dump(names, open(a.fits_dir, "w"), indent=1)
        print(len(names), "frames")
        raise SystemExit
    import cluster_targets as ct
    import pair_targets as pt
    os.makedirs(a.out, exist_ok=True)
    cfg = json.load(open(f"{a.species_dir}/species.json"))["config"]
    if a.max_memory:
        cfg["method"]["max_memory"] = a.max_memory
    fits = json.load(open(f"{a.fits_dir}/shells.json"))["species"]
    sides = {}
    for path in a.files:
        name = os.path.basename(path)[:-4]
        if os.path.exists(f"{a.out}/{name}.npz"):
            continue
        z = np.load(path, allow_pickle=True)
        if "K4" in z.files:
            np.savez_compressed(f"{a.out}/{name}.npz", K4=z["K4"], d=z["d"], e4=float(z["e4"]))
            continue
        sym = [str(s) for s in z["symbols"]]
        for s in set(sym):
            if s not in sides:
                sides[s] = pt.load_side(a.species_dir, a.fits_dir, fits, s)
        t0 = time.time()
        c = ct.targets(cfg, [sides[s] for s in sym], z["coords"])
        e4 = pt.solve(c["K4"], c["d"]) * ct.KJ
        np.savez_compressed(f"{a.out}/{name}.npz", K4=c["K4"], d=c["d"], e4=e4)
        print(f"{name:34s} level 4 {e4:9.2f}   |d - stored d| {np.abs(c['d'] - z['d']).max():.1e}  [{time.time() - t0:.0f} s]", flush=True)
