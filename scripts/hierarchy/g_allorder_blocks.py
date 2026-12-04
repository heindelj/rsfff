#!/usr/bin/env python3
"""Which block of the closed-form site-basis Fock matrix limits the static G: each block replaced by the exact one.

    python g_allorder_blocks.py species_dir fits_dir Na-Cl:2.4 Cl-Cl:3.2
"""
import json, sys
import numpy as np
import exchange_terms as et, pair_targets as pt, slater_kernels as sk, m4f_allorder as ao
import g_allorder as ga

cfg = json.load(open(f"{sys.argv[1]}/species.json"))["config"]
fits = json.load(open(f"{sys.argv[2]}/shells.json"))["species"]
species = sk.load(f"{sys.argv[2]}/shells.json")
ao.OCC_BLOCK = "fit"
for spec in sys.argv[3:]:
    pr, rs = spec.split(":")
    sa, sb = pr.split("-")
    A, B = pt.load_side(*sys.argv[1:3], fits, sa), pt.load_side(*sys.argv[1:3], fits, sb)
    if sa == sb:
        B = dict(B)
    for X in (A, B):
        et.monomer_matrices(cfg, X)
    for R in map(float, rs.split(",")):
        t = pt.targets(cfg, A, B, R / ga.BOHR)
        fp, st = t["_frozen_pair"], t["_state"]
        Rvec = np.array([0, 0, R / ga.BOHR])
        p = ga.site_blocks(cfg, A, B, species, Rvec)
        ns, no, nc = p["ns"], p["no"], p["nc"]
        nt = [ns[x] - no[x] for x in range(2)]
        C0, T = fp["C0"], fp["space"].T
        Phi = np.concatenate([C0[:, :no[0]], T[:, :nt[0]], C0[:, no[0]:], T[:, nt[0]:]], axis=1)
        Se, Fe = Phi.T @ fp["eng"].S @ Phi, Phi.T @ st["F"] @ Phi
        Ks, _ = ga.exact_check(t)
        nA = t["nA"]
        Bm = [X["sp"]["Bm"] for X in (A, B)]

        def G_of(S, F):
            H, _ = ga.hessian(S, F, p["C"], p["T"])
            to, oo = [0, nt[0], sum(nt)], [0, no[0], sum(no)]
            mo = [0, nA, len(Ks)]
            K = np.zeros_like(Ks)
            for x in range(2):
                for y in range(2):
                    blk = H[to[x]:to[x + 1], oo[x] + nc[x]:oo[x + 1]][:, :, to[y]:to[y + 1], oo[y] + nc[y]:oo[y + 1]]
                    K[mo[x]:mo[x + 1], mo[y]:mo[y + 1]] = Bm[x].T @ blk.reshape(blk.shape[0] * blk.shape[1], -1) @ Bm[y]
            return 0.5 * (K + K.T)

        a, b = slice(0, ns[0]), slice(ns[0], None)
        oa, ta = slice(0, no[0]), slice(no[0], ns[0])
        ob, tb = slice(ns[0], ns[0] + no[1]), slice(ns[0] + no[1], None)
        Li = np.linalg.inv(np.linalg.cholesky(t["K_on"] + 1e-14 * np.eye(len(Ks))))
        on = np.zeros_like(Ks, bool); on[:nA, :nA] = on[nA:, nA:] = True
        ref = G_of(Se, Fe)
        nrm = lambda M: float(np.linalg.norm(Li @ M @ Li.T))
        print(f"\n{pr} {R:.2f}: site-basis formula with exact matrices against the generator {np.abs(ref - Ks).max():.1e}")
        e = lambda K: pt.solve(K + (t["K4"] - Ks), t["d"]) * ga.KJ           # exact kernel part added back
        def report(tag, S, F):
            K = G_of(S, F)
            print(f"   {tag:58s} on-site {nrm((K - ref) * on) / nrm((ref - t['K_on']) * on):.3f}   between sites {nrm((K - ref) * ~on) / nrm(ref * ~on):.3f}   "
                  f"energy {e(K):8.2f} (exact {e(ref):.2f})")
        Fm, Sm = p["F"], p["S"]
        report("closed form (as is)", Sm, Fm)
        report("exact overlaps", Se, Fm)
        def swap(*blocks):
            F = Fm.copy()
            for r, c in blocks:
                F[r, c] = Fe[r, c]
            return F
        report("exact one-centre target-target", Sm, swap((ta, ta), (tb, tb)))
        report("exact one-centre target-occupied", Sm, swap((ta, oa), (oa, ta), (tb, ob), (ob, tb)))
        report("exact one-centre occupied-occupied", Sm, swap((oa, oa), (ob, ob)))
        report("exact one-centre (all)", Sm, swap((a, a), (b, b)))
        report("exact two-centre, target kets", Sm, swap((b, ta), (a, tb)))
        report("exact two-centre, occupied kets", Sm, swap((b, oa), (a, ob)))
        report("exact two-centre (all)", Sm, swap((a, b), (b, a)))
        report("exact one-centre + exact overlaps", Se, swap((a, a), (b, b)))
