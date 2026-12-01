#!/usr/bin/env python3
"""On-site G split into a static part (the Fock operator held fixed while the orbitals rotate) and a kernel part
(the change of the response of the Fock operator, J - K/2 + f_xc, caused by the neighbour).

    python g_split.py species_wb97mv_tzvpd_m22i shell_fits Na-Cl:2.4,3.0
"""
import json
import sys

import numpy as np

import exchange_terms as et
import hierarchy as hy
import pair_targets as pt

KJ, BOHR = hy.KJ, pt.BOHR
zero = lambda dms: np.zeros_like(np.asarray(dms))


def free_static(cfg, X):
    """B^T K B of the free ion with the Fock operator held fixed."""
    if "free_static" in X:
        return X["free_static"]
    mol = hy.make_mol([(X["sym"], (0.0, 0.0, 0.0))], {0}, X["q"], cfg)
    eng = hy.Engine(mol, cfg)
    sp = X["sp"]
    C, T = sp["C_occ"], sp["targets"]
    mask = np.zeros((T.shape[1], C.shape[1]), bool)
    mask[:, int(sp["ncore"]):] = True
    space = hy.Space(eng, C, T, mask)
    st = space.state()
    st["F"] = sp["fock"]
    Bm = sp["Bm"]
    X["free_static"] = Bm.T @ space.hess_vec(st, Bm, zero)
    return X["free_static"]


def run(cfg, A, B, R_ang):
    t = pt.targets(cfg, A, B, R_ang / BOHR)
    fp, st = t["_frozen_pair"], t["_state"]
    Pm, nA = fp["Pm"], t["nA"]
    Ks = Pm.T @ fp["space"].hess_vec(st, Pm, zero)
    Ks = 0.5 * (Ks + Ks.T)
    free = [free_static(cfg, X) for X in (A, B)]
    G = t["G"]
    blocks = [slice(0, nA), slice(nA, None)]
    on = lambda M: sum(np.pad(M[b, b], [(b.start, M.shape[0] - (b.start + M[b, b].shape[0]))] * 2) for b in blocks)
    Gon = on(G)
    Gst = on(Ks)
    Gst[:nA, :nA] -= 0.5 * (free[0] + free[0].T)
    Gst[nA:, nA:] -= 0.5 * (free[1] + free[1].T)
    Gk = Gon - Gst
    Goff_static = Ks - on(Ks)
    e = lambda g: pt.solve(t["K_on"] + t["T"] + g, t["d"]) * KJ
    keep = np.abs(np.diag(t["K_on"])) > 1e-12
    nrm = lambda M: float(np.linalg.norm(M[np.ix_(keep, keep)]))
    return {"pair": f"{A['sym']}-{B['sym']}", "R": R_ang, "exact": e(G), "G = 0": e(0 * G), "on-site G": e(Gon),
            "static part only": e(Gst), "kernel part only": e(Gk), "static on-site + static inter-site": e(Gst + Goff_static),
            "|static| / |on-site G|": nrm(Gst) / nrm(Gon), "|kernel| / |on-site G|": nrm(Gk) / nrm(Gon),
            "|static inter-site - exact inter-site| / |exact inter-site|": nrm(Goff_static - (G - Gon)) / max(nrm(G - Gon), 1e-300)}


if __name__ == "__main__":
    cfg = json.load(open(f"{sys.argv[1]}/species.json"))["config"]
    fits = json.load(open(f"{sys.argv[2]}/shells.json"))["species"]
    rows = []
    for spec in sys.argv[3:]:
        pr, rs = spec.split(":")
        x, y = pr.split("-")
        A, B = pt.load_side(sys.argv[1], sys.argv[2], fits, x), pt.load_side(sys.argv[1], sys.argv[2], fits, y)
        for R in map(float, rs.split(",")):
            r = run(cfg, A, B, R)
            rows.append(r)
            print(f"{r['pair']} {R:.2f}: " + "  ".join(f"[{k}] {v:.2f}" for k, v in r.items() if k not in ("pair", "R")), flush=True)
    json.dump(rows, open("runs/g_split.json", "w"), indent=1)
