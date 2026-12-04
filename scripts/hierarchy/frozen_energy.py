#!/usr/bin/env python3
"""Frozen energy beyond electrostatics in closed form, against the exact frozen energy of the stored frames.

    python frozen_energy.py species_dir fits_dir runs/pair_scans runs/pair_scans_cross runs/pair_scans_noble [--out runs/frozen_pairs.json]

E_frz - sum E_A = E_es + E_x + E_orth + remainder

    E_es    Coulomb interaction of the frozen charges (closed form, shell fits)
    E_x     exchange between the frozen densities, tr[D_A Kx_B] with B's exchange operator resolved through B's site
            functions
    E_orth  2 tr[(sigma^-1 - 1) W_O]: the first-order energy of the orthogonalization (Pauli) density
            dD = 2 C (sigma^-1 - 1) C^T in the additive Fock operator; W_O is the occupied block of the drive
    remainder: the non-additive semilocal exchange-correlation energy of the overlapping densities and the
            second-order energy of dD. Not in closed form.

Pair frames: the pair formula. Clusters: sum over pairs (many-body part of E_orth not included).
"""
import argparse, glob, json, os
import numpy as np
import torch
import m4f_torch as mt

KJ = mt.KJ
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("species_dir"); ap.add_argument("fits_dir"); ap.add_argument("folders", nargs="+")
ap.add_argument("--out", default="runs/frozen_pairs.json")
ap.add_argument("--max-sites", type=int, default=2)
a = ap.parse_args()
P = mt.Pieces(a.species_dir, a.fits_dir, with_G=False)
rows = []
for folder in a.folders:
    for f in sorted(glob.glob(f"{folder}/*.npz")):
        z = np.load(f, allow_pickle=True)
        sym = [str(s) for s in z["symbols"]]
        if len(sym) > a.max_sites or "frozen" not in z.files or any(s in ("Rb", "Cs", "I", "Xe") for s in sym):
            continue
        with torch.no_grad():
            p = P(sym, mt.T(z["coords"] / mt.BOHR))
        iu = np.triu_indices(len(sym), 1)
        g = lambda k: float(p[k].numpy()[iu].sum()) * KJ
        R = float(np.linalg.norm(z["coords"][1] - z["coords"][0])) if len(sym) == 2 else 0.0
        rows.append(dict(name=os.path.basename(f)[:-4], sym=sym, n=len(sym), R=R, frozen=float(z["frozen"]) * KJ, es=g("e"), x=g("efx"), orth=g("ef1"),
                         w=float(p["w"].numpy()[iu].sum())))
        r = rows[-1]
        r["target"] = r["frozen"] - r["es"]
        r["model"] = r["x"] + r["orth"]
json.dump(rows, open(a.out, "w"), indent=1)
by = {}
for r in rows:
    by.setdefault("-".join(sorted(r["sym"])) if r["n"] == 2 else f"{r['n']} ions", []).append(r)
print(f"{'':10s} frames   max target   mean |target|   mean |target - model|   max    model / target at the shortest distance (E_x, E_orth there)")
for k, R in sorted(by.items()):
    t = np.array([r["target"] for r in R]); m = np.array([r["model"] for r in R])
    s = min(R, key=lambda r: r["R"])
    print(f"{k:10s} {len(R):4d}   {np.abs(t).max():10.1f}   {np.abs(t).mean():10.1f}   {np.abs(t - m).mean():12.2f}   {np.abs(t - m).max():8.2f}    "
          f"{s['model'] / s['target']:.3f}  ({s['x']:.1f}, {s['orth']:.1f}; target {s['target']:.1f} at {s['R']:.2f} A)")
t = np.array([r["target"] for r in rows]); m = np.array([r["model"] for r in rows])
print(f"all: {len(rows)} frames, mean |target| {np.abs(t).mean():.1f}, mean |error| {np.abs(t - m).mean():.2f}, slope of model against target {np.polyfit(t, m, 1)[0]:.3f}")
