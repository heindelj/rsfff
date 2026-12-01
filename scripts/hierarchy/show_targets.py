#!/usr/bin/env python3
"""Print the level-4 targets of a hierarchy.py run:  python show_targets.py runs/nacl_hf"""
import json
import sys

import numpy as np

prefix = sys.argv[1]
d = np.load(prefix + ".npz")
s = json.load(open(prefix + ".json"))
KJ = 2625.499639

print("energies (kJ/mol)")
for k, v in s["energies_kjmol"].items():
    print(f"  {k:42s} {v:12.4f}")
print("ledger")
for k, v in s["ledger"].items():
    print(f"  {k:42s} {v:12.4f}")

lab = d["mode_label"]
print("\nper-mode targets (a.u., moment variables; label = fragment/atom/kind/component)")
print(f"  {'mode':24s} {'K_on':>9s} {'G_aa':>9s} {'d_es':>10s} {'d_x':>10s} {'field(pt)':>10s} {'m level4':>9s} {'m level1':>9s}")
m1 = d["moments_level1"] if "moments_level1" in d else np.full(len(lab), np.nan)
for i, l in enumerate(lab):
    if max(abs(d["d_es"][i]), abs(d["d_x"][i])) < 1e-7:
        continue
    print(f"  {l:24s} {d['K_on'][i, i]:9.4f} {d['G'][i, i]:+9.4f} {d['d_es'][i]:+10.5f} {d['d_x'][i]:+10.5f} "
          f"{d['d_es_field_at_atom'][i]:+10.5f} {d['moments_level4'][i]:+9.4f} {m1[i]:+9.4f}")

mf = d["mode_fragment"]
print("\nlargest inter-fragment couplings between modes: T (Coulomb of the mode densities) and G (the rest)")
T, G = d["T"], d["G"]
off = np.argwhere((mf[:, None] < mf[None, :]) & (np.abs(T) + np.abs(G) > 0))
order = np.argsort([-abs(T[i, j]) - abs(G[i, j]) for i, j in off])[:12]
for o in order:
    i, j = off[o]
    print(f"  {lab[i]:24s} {lab[j]:24s} T {T[i, j]:+.5f}  G {G[i, j]:+.5f}")

cls = d["rot_class"]
g = d["g"]
print("\nrotation classes: count, |g| max, energy of each class alone to second order (kJ/mol)")
K = d["K"] if "K" in d else None
for c, name in enumerate(["polarization", "short-range CT", "frontier CT"]):
    idx = np.nonzero(cls == c)[0]
    if not len(idx):
        continue
    e = -0.5 * g[idx] @ np.linalg.solve(K[np.ix_(idx, idx)], g[idx]) * KJ if K is not None else float("nan")
    print(f"  {name:16s} {len(idx):5d}  {np.abs(g[idx]).max():.5f}  {e:9.3f}")
