#!/usr/bin/env python3
"""Table of the closed-form level-4 model against the exact pair targets.   python m4f_summary.py runs/m4f_closed > table.md"""
import glob
import json
import os
import sys

import numpy as np


def rows(folder):
    out = []
    for f in sorted(glob.glob(f"{folder}/*.json")):
        r = json.load(open(f))
        z = np.load(f[:-5] + ".npz", allow_pickle=True)
        K0 = z["K_on"]
        Li = np.linalg.inv(np.linalg.cholesky(K0))
        low = lambda K: float(np.linalg.eigvalsh(Li @ K @ Li.T)[0])
        w = lambda v: float(v @ np.linalg.solve(K0, v))
        r["stability exact"] = low(K0 + z["T_exact"] + z["G_exact"])
        r["stability model"] = low(K0 + z["T_model"] + z["G_model"])
        r["drive residual"] = float(np.sqrt(w(z["d_x_residual"]) / w(z["d_es_exact"] + z["d_x_exact"])))
        out.append(r)
    return sorted(out, key=lambda r: (r["pair"], r["R"]))


if __name__ == "__main__":
    R = rows(sys.argv[1] if len(sys.argv) > 1 else "runs/m4f_closed")
    print("Level-4 energy in kJ/mol; the error columns are (variant - exact).\n")
    so = "model, second order" in R[0]
    print("| pair | R / A | exact | model | error | drive only | G only | Coulomb only | drive residual | lowest eigenvalue exact / model |"
          + (" model, second-order drive | error |" if so else ""))
    print("|---|---|---|---|---|---|---|---|---|---|" + ("---|---|" if so else ""))
    for r in R:
        e = r["exact"]
        print(f"| {r['pair']} | {r['R']:.2f} | {e:.2f} | {r['model']:.2f} | {r['model'] - e:+.2f} | {r['model drive, exact G'] - e:+.2f} | "
              f"{r['exact drive, model G'] - e:+.2f} | {r['model Coulomb only'] - e:+.2f} | {r['drive residual']:.2f} | "
              f"{r['stability exact']:.2f} / {r['stability model']:.2f} |"
              + (f" {r['model, second order']:.2f} | {r['model, second order'] - e:+.2f} |" if so else ""))
    print("\ndrive only: model d_es + d_x with the exact stiffness. G only: exact drive with the model on-site G. Coulomb only: closed-form d_es and T, "
          "rest exact. drive residual: |d_x exact - model| / |d exact| in the K_on^-1 metric. lowest eigenvalue: of K against K_on.")
