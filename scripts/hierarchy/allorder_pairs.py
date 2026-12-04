#!/usr/bin/env python3
"""The closed-form all-order drive on the stored pairs, against the first- and second-order pair closures.

    python allorder_pairs.py species_wb97mv_tzvpd_m22i shell_fits runs/pairs/*.npz [--occ fit] [--out runs/allorder_pairs.json]

Level-4 energy with the exact stiffness (so only the drive differs), kJ/mol; the first- and second-order numbers are
read from runs/m4f_closed2/. Pairs with an ECP ion are skipped (the all-order form has no ECP block yet).
"""
import argparse
import json
import os

import numpy as np

import exchange_terms as et
import m4f
import m4f_allorder as ao
import pair_targets as pt
import slater_kernels as sk

KJ, BOHR = 2625.4996, pt.BOHR

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("species_dir")
    ap.add_argument("fits_dir")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--occ", default="point")
    ap.add_argument("--out", default="runs/allorder_pairs.json")
    a = ap.parse_args()
    ao.OCC_BLOCK = a.occ
    cfg = json.load(open(f"{a.species_dir}/species.json"))["config"]
    fits = json.load(open(f"{a.fits_dir}/shells.json"))["species"]
    species = sk.load(f"{a.fits_dir}/shells.json")
    sides, rows = {}, []
    for path in a.files:
        name = os.path.basename(path)[:-4]
        syms = name.rsplit("_", 1)[0]
        x = next(s for s in sorted(fits, key=len, reverse=True) if syms.startswith(s))
        y = syms[len(x):]
        if {x, y} & m4f.ECP:
            continue
        for s in (x, y):
            if s not in sides:
                sides[s] = pt.load_side(a.species_dir, a.fits_dir, fits, s)
                et.monomer_matrices(cfg, sides[s])
        z = np.load(path, allow_pickle=True)
        d = np.concatenate(ao.cluster_drive(cfg, sides, species, [x, y], [(0, 0, 0), (0, 0, float(z["R"]) * BOHR)]))
        K4 = z["K_on"] + z["T"] + z["G"]
        Ki = np.linalg.inv(z["K_on"])
        w = lambda v: float(np.sqrt(v @ Ki @ v))
        ref = json.load(open(f"runs/m4f_closed2/{name}.json"))
        m = np.load(f"runs/m4f_closed2/{name}.npz", allow_pickle=True)
        row = {"name": name, "pair": f"{x}-{y}", "R": float(z["R"]) * BOHR, "exact": pt.solve(K4, z["d"]) * KJ,
               "first order": ref["model drive, exact G"], "second order": ref["second-order drive, exact G"],
               "all orders": pt.solve(K4, d) * KJ,
               "rel first": w(m["d_es_model"] + m["d_x_model"] - z["d"]) / w(z["d_x"]),
               "rel second": w(m["d_es_model"] + m["d_x_model2"] - z["d"]) / w(z["d_x"]), "rel all": w(d - z["d"]) / w(z["d_x"])}
        rows.append(row)
        print(f"{row['pair']:6s} {row['R']:5.2f}  exact {row['exact']:8.2f}  first {row['first order']:8.2f} ({row['rel first']:.2f})  "
              f"second {row['second order']:8.2f} ({row['rel second']:.2f})  all orders {row['all orders']:8.2f} ({row['rel all']:.2f})", flush=True)
        json.dump(rows, open(a.out, "w"), indent=1)
    kind = lambda r: (lambda u, v: "noble" if {u, v} <= {"Ne", "Ar", "Kr"} else "anion-anion" if u == v and u in "FClBr" else
                      "cation-cation" if u == v else "cation-anion")(*r["pair"].split("-"))
    for k in ("cation-anion", "anion-anion", "cation-cation", "noble"):
        S = [r for r in rows if kind(r) == k]
        if S:
            f = lambda c: (np.mean([abs(r[c] - r["exact"]) for r in S]), np.max([abs(r[c] - r["exact"]) for r in S]))
            print(f"{k:14s} {len(S):2d}  mean / max abs error: first {f('first order')[0]:.2f} / {f('first order')[1]:.2f}   second "
                  f"{f('second order')[0]:.2f} / {f('second order')[1]:.2f}   all orders {f('all orders')[0]:.2f} / {f('all orders')[1]:.2f}")
