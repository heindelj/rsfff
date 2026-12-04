#!/usr/bin/env python3
"""Pair-drive error of two sets of pieces files (same frames): sum of residual / sum of exchange drive, free-ion metric.

    python compare_pieces.py runs/pair_scan_pieces runs/pieces_t/scans
"""
import glob, os, sys
import numpy as np

a, b = sys.argv[1:3]
tot = {}
for f in sorted(glob.glob(f"{a}/*.npz")):
    g = f"{b}/{os.path.basename(f)}"
    if not os.path.exists(g):
        continue
    za, zb = np.load(f, allow_pickle=True), np.load(g, allow_pickle=True)
    if "dxao_pair" not in za.files:
        continue
    off, sym = za["off"], [str(s) for s in za["symbols"]]
    n = len(sym)
    for i in range(n):
        k = off[i + 1] - off[i]
        Ki = np.linalg.inv(za["K_on"][off[i]:off[i + 1], off[i]:off[i + 1]])
        for j in range(n):
            if i == j:
                continue
            key = "-".join(sorted((sym[i], sym[j])))
            t = tot.setdefault(key, np.zeros(4))
            dx = (za["d_pair"][i, j] - za["des_pair"][i, j])[:k]
            ra, rb = dx - za["dxao_pair"][i, j, :k], dx - zb["dxao_pair"][i, j, :k]
            dd = (za["dxao_pair"][i, j] - zb["dxao_pair"][i, j])[:k]
            t += [dx @ Ki @ dx, ra @ Ki @ ra, rb @ Ki @ rb, dd @ Ki @ dd]
print(f"{'pair':8s} {'first set':>10s} {'second set':>10s}   difference between the two / exchange drive")
T = np.zeros(4)
for k, t in sorted(tot.items()):
    T += t
    if t[0] > 1e-10:
        print(f"{k:8s} {t[1] / t[0]:10.4f} {t[2] / t[0]:10.4f}   {t[3] / t[0]:.5f}")
print(f"{'all':8s} {T[1] / T[0]:10.4f} {T[2] / T[0]:10.4f}   {T[3] / T[0]:.5f}")
