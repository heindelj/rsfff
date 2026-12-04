#!/usr/bin/env python3
"""Exact static stiffness of whole clusters (Fock operator held fixed; one Fock build, no response builds), to split
the error of the closed-form static G from the kernel part it does not contain.

    python cluster_static.py species_dir fits_dir runs/pieces_t/e2e2 runs/cluster_k4 [--max-sites 6] [--out runs/cluster_static.json]

Per frame, level-4 energy with the exact drive and: exact K4; exact static K + exact kernel part (= exact, a check);
closed-form static (all-order) + exact kernel part; exact static + nothing for the kernel part (K_on carries the free
ions' kernel); closed-form static alone (the model's 'all-order' stiffness).
"""
import argparse, glob, json, os, time
import numpy as np
import scipy.linalg as sla
import cluster_targets as ct
import g_split
import pair_targets as pt

ap = argparse.ArgumentParser()
ap.add_argument("species_dir"); ap.add_argument("fits_dir"); ap.add_argument("pieces"); ap.add_argument("k4")
ap.add_argument("--max-sites", type=int, default=6); ap.add_argument("--out", default="runs/cluster_static.json")
a = ap.parse_args()
cfg = json.load(open(f"{a.species_dir}/species.json"))["config"]
cfg["method"]["max_memory"] = 2500
fits = json.load(open(f"{a.fits_dir}/shells.json"))["species"]
sides, rows = {}, []
zero = lambda dms: np.zeros_like(np.asarray(dms))
for f in sorted(glob.glob(f"{a.pieces}/*.npz"), key=lambda f: len(np.load(f, allow_pickle=True)["symbols"])):
    name = os.path.basename(f)[:-4]
    z = np.load(f, allow_pickle=True)
    sym = [str(s) for s in z["symbols"]]
    if len(sym) > a.max_sites or not os.path.exists(f"{a.k4}/{name}.npz"):
        continue
    k = np.load(f"{a.k4}/{name}.npz")
    for s in set(sym):
        if s not in sides:
            sides[s] = pt.load_side(a.species_dir, a.fits_dir, fits, s)
    t0 = time.time()
    S_ = [sides[s] for s in sym]
    eng, space, Pm, C0, off, _ = ct.frozen_cluster(cfg, S_, z["coords"])
    E, g, st = space.energy_gradient()
    Ks = Pm.T @ space.hess_vec(st, Pm, zero)
    Ks = 0.5 * (Ks + Ks.T)
    free = sla.block_diag(*[0.5 * (g_split.free_static(cfg, X) + g_split.free_static(cfg, X).T) for X in S_])
    K_on, T, K4, d = z["K_on"], z["T"], k["K4"], k["d"]
    n = len(sym)
    Gst = Ks - free                                        # exact static G (on-site and between sites)
    Gker = K4 - K_on - T - Gst                             # exact kernel part of G
    Gmod = sla.block_diag(*[(z["Ges_pair"][i] + z["Gao_pair"][i]).sum(0)[:off[i + 1] - off[i], :off[i + 1] - off[i]] for i in range(n)]) + z["Goff"]
    if "Gcl" in z.files:                                   # the formula on the whole cluster
        Gmod = sla.block_diag(*[z["Ges_pair"][i].sum(0)[:off[i + 1] - off[i], :off[i + 1] - off[i]] for i in range(n)]) + z["Gcl"]
    on = sla.block_diag(*[np.ones((off[i + 1] - off[i],) * 2) for i in range(n)]).astype(bool)
    e = lambda G: pt.solve(K_on + T + G, d) * ct.KJ
    Li = np.linalg.inv(np.linalg.cholesky(K_on))
    nrm = lambda M: float(np.linalg.norm(Li @ M @ Li.T))
    r = {"name": name, "n": n, "exact": e(K4 - K_on - T), "exact static only": e(Gst), "closed static + exact kernel": e(Gmod + Gker),
         "closed static only": e(Gmod), "exact static on-site + exact kernel": e(Gst * on + Gker), "exact kernel only": e(Gker),
         "kernel on-site only + exact static": e(Gst + Gker * on),
         "|closed - exact static| / |exact static|: on-site": nrm((Gmod - Gst) * on) / nrm(Gst * on), "between": nrm((Gmod - Gst) * ~on) / nrm(Gst * ~on),
         "|kernel| / |static|": nrm(Gker) / nrm(Gst), "kernel between sites / kernel": nrm(Gker * ~on) / nrm(Gker)}
    rows.append(r)
    print(f"{name:32s} exact {r['exact']:8.2f}  exact static only {r['exact static only']:8.2f}  closed static + exact kernel {r['closed static + exact kernel']:8.2f}  "
          f"closed static only {r['closed static only']:8.2f}  static error on-site {r['|closed - exact static| / |exact static|: on-site']:.2f} between {r['between']:.2f}  "
          f"kernel/static {r['|kernel| / |static|']:.2f}  [{time.time() - t0:.0f} s]", flush=True)
    json.dump(rows, open(a.out, "w"), indent=1)
print()
for lo, hi in ((3, 3), (4, 4), (5, 6)):
    R = [r for r in rows if lo <= r["n"] <= hi]
    if R:
        print(f"{lo}-{hi} sites ({len(R)}): signed mean / mean abs error against exact, kJ/mol")
        for c in ("exact static only", "closed static + exact kernel", "closed static only", "kernel on-site only + exact static", "exact static on-site + exact kernel"):
            v = np.array([r[c] - r["exact"] for r in R])
            print(f"     {c:40s} {v.mean():6.2f} / {np.abs(v).mean():5.2f}")
