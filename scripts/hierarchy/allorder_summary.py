#!/usr/bin/env python3
"""Unexplained fraction of the many-body drive left by mb_ao, by salt and cluster size.   python allorder_summary.py runs/cluster_pieces [runs/cluster_pieces_v1]"""
import collections
import glob
import os
import sys

import numpy as np

KJ = 2625.4996


def salt(name):
    t = name.split("_")[-1]
    return "KBr" if ("K" in t or "Br" in t) else "LiF" if ("F" in t or "Li" in t) else "NaCl"


def table(folder, only=None):
    A, N = collections.defaultdict(float), collections.Counter()
    for f in sorted(glob.glob(f"{folder}/*.npz")):
        name = os.path.basename(f)[:-4]
        if only is not None and name not in only:
            continue
        z = np.load(f, allow_pickle=True)
        if "mb_ao" not in z.files:
            continue
        off = z["off"]
        n = len(off) - 1
        flat = lambda v: np.concatenate([v[i, :off[i + 1] - off[i]] for i in range(n)])
        Ki = np.linalg.inv(z["K_on"])
        w = lambda v: 0.5 * float(v @ Ki @ v) * KJ
        for key in ((salt(name), "all"), (salt(name), min(n, 5))):
            A[key, "mb"] += w(z["d_mb"])
            A[key, "res"] += w(flat(z["mb_ao"]) - z["d_mb"])
            A[key, "pair"] += w(flat(z["d_ao_pairsum"]) - z["d_pairsum"])
            N[key] += 1
    return A, N


if __name__ == "__main__":
    done = None
    for folder in sys.argv[1:]:
        A, N = table(folder, done)
        print(folder)
        for key in sorted(N, key=str):
            print(f"   {key[0]:5s} {str(key[1]):4s} {N[key]:4d} frames   unexplained {A[key, 'res'] / max(A[key, 'mb'], 1e-12):.3f}   "
                  f"pair-drive error per frame {A[key, 'pair'] / N[key]:.3f} kJ/mol")
