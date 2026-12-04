#!/usr/bin/env python3
"""Rounding noise of the closed-form pieces against the cut-off of the final least-squares solve of the fits.

    python conditioning_study.py species_dir fits_dir runs/pair_scan_pieces/003_scan_NaCl.npz [more pieces files]

Per cut-off: largest fit coefficient, worst fit residual, noise of the pieces and of the level-4 energy along a fine
scan (deviation from a smooth polynomial over +-2e-3 bohr), noise of the autograd gradient, and the error of the
model's pair drive against the exact one (free-ion metric, relative to the exchange drive).
"""
import sys
import numpy as np
import torch
import slater_orbitals as so
import m4f_torch as mt

sd_, fd_, files = sys.argv[1], sys.argv[2], sys.argv[3:]
for rc in (1e-10, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3):
    so.RCOND_FINAL = rc
    P = mt.Pieces(sd_, fd_)
    for f in files:
        z = np.load(f, allow_pickle=True)
        sym = [str(s) for s in z["symbols"]]
        X0 = mt.T(z["coords"] / mt.BOHR)
        hs = np.arange(-10, 11) * 2e-4
        E, G, D = [], [], []
        for h in hs:
            X = X0.clone()
            X[1, 2] += h
            X.requires_grad_(True)
            p = P(sym, X)
            e = mt.energy(p)
            g, = torch.autograd.grad(e, X)
            E.append(float(e)), G.append(float(g[1, 2])), D.append(p["dxao"].detach().numpy().ravel())
        E, G, D = np.array(E), np.array(G), np.array(D)
        c = np.polyfit(hs, E, 6)
        cd = np.polyfit(hs, D, 6)
        nD = np.abs(D - np.array([np.polyval(cd[:, i], hs) for i in range(D.shape[1])]).T).max()
        with torch.no_grad():
            p = P(sym, X0)
        off = z["off"]
        Ki = np.linalg.inv(z["K_on"])
        flat = lambda v: np.concatenate([v[i, :off[i + 1] - off[i]] for i in range(2)])
        dmod = flat((p["des"] + p["dxao"]).sum(1).numpy())
        dx_exact = z["d"] - flat(p["des"].sum(1).numpy())
        m = lambda v: float(np.sqrt(v @ Ki @ v))
        coef = max(np.abs(s.fit["coef"][l]).max() for s in P.sp.values() for l in s.fit["coef"] if s.fit["coef"][l].size)
        print(f"{format(rc, 'g'):6s} {''.join(sym):5s} max coef {coef:8.1e}  worst site-fit residual {max(s.fit['worst'] for s in P.sp.values()):.1e}  "
              f"noise: dxao {nD:.1e}  E {np.abs(E - np.polyval(c, hs)).max():.1e}  gradient {np.abs(G - np.polyval(np.polyder(c), hs)).max():.1e} (|g| {abs(G[10]):.1e})   "
              f"pair-drive error / d_x {m(dmod - z['d']) / m(dx_exact):.4f}   E4 {float(mt.energy(p)) * mt.KJ:9.4f}", flush=True)
