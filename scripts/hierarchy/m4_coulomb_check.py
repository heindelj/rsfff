#!/usr/bin/env python3
"""What the shell-fit Coulomb terms cost at level 4: the level-4 polarization energy with the generator's own targets
against the same with d_es and T replaced by the shell-fit values (d_x, G and K_on kept exact).

    python m4_coulomb_check.py species_wb97mv_tzvpd_m22i shell_fits Li-F:1.6 Na-Cl:2.4 K-Br:2.9 Cs-I:3.3606
"""
import json
import os
import sys

import numpy as np

import ct_model_frames as cf
import hierarchy as hy
import shell_check as sc
import shell_fits as sf

KJ = hy.KJ


def main(species_dir, fits_dir, specs, out="runs/m4f"):
    os.makedirs(out, exist_ok=True)
    fits = json.load(open(f"{fits_dir}/shells.json"))["species"]
    rows = []
    for spec in specs:
        pr, R = spec.split(":")
        a, b = pr.split("-")
        R = float(R)
        pre = f"{out}/{a}{b}_{R:.2f}_m22i"
        if not os.path.exists(pre + ".npz"):
            cfg = cf.config([a, b], [[0, 0, 0], [0, 0, R]], pre, "m22i", "19/4", level0=False, level1=False, level2=False,
                            vv10=False, dispersion=False, kernel="full")
            with open(pre + ".log", "w") as fh:
                hy.run(cfg, out=fh)
        z = np.load(pre + ".npz", allow_pickle=True)
        E = json.load(open(pre + ".json"))["energies_kjmol"]
        A, B = ({"sym": s, "q": int(fits[s]["charge"]), "fit": fits[s]} for s in (a, b))
        for X in (A, B):
            X["sp"], X["rad"], X["modes"] = sc.load_species(species_dir, "m22i", fits_dir, X["sym"])
        grid = sc.TwoCentre(R / sf.BOHR)
        Z = [A["fit"]["Z_valence"], B["fit"]["Z_valence"]]
        nA = len(A["modes"])
        solve = lambda K, d: -0.5 * float(d @ np.linalg.solve(K, d)) * KJ
        K4, des, dx, T = z["K4"], z["d_es"], z["d_x"], z["T"]
        row = {"pair": pr, "R": R, "level3_pol": E["level3_pol"], "level4_pol": solve(K4, des + dx),
               "level4_without_dx": solve(K4, des)}
        for which in ("fit", "free"):
            e, dA, dB, Tf = sc.pair_model(A, B, R / sf.BOHR, Z, which, grid)
            dfit = np.concatenate([dA, dB])
            Tfull = np.zeros_like(T)
            Tfull[:nA, nA:], Tfull[nA:, :nA] = Tf, Tf.T
            row[which] = {"d_es and T": solve(K4 - T + Tfull, dfit + dx), "d_es only": solve(K4, dfit + dx),
                          "T only": solve(K4 - T + Tfull, des + dx), "elst_error": e * KJ - E["electrostatic"]}
        rows.append(row)
        print(f"{pr} {R:.2f}: level 3 {row['level3_pol']:.2f}  level 4 {row['level4_pol']:.2f} (without d_x {row['level4_without_dx']:.2f}) | "
              + " | ".join(f"{w}: d_es+T {row[w]['d_es and T'] - row['level4_pol']:+.2f}, d_es {row[w]['d_es only'] - row['level4_pol']:+.2f}, "
                           f"T {row[w]['T only'] - row['level4_pol']:+.2f}, elst {row[w]['elst_error']:+.2f}" for w in ("fit", "free")), flush=True)
    json.dump(rows, open(f"{out}/m4_coulomb_check.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
