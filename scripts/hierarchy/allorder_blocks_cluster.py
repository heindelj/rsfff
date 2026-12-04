#!/usr/bin/env python3
"""Which block of the closed-form all-order model carries the error of its many-body drive?

    python allorder_blocks_cluster.py species_wb97mv_tzvpd_m22i shell_fits runs/cluster_pieces/009_ct-mbe_ClNaCl.npz [more]

As allorder_blocks.py, on a cluster: each block of W (one_tv, one_oo, one_x, two, third) is replaced by the same
block from exact integrals, in the cluster and in each of its pairs, and the many-body drive (cluster minus pairs)
is compared with the exact one. Numbers: residual in kJ/mol (free-ion measure), to be read against 'many-body'.
"""
import itertools
import json
import os
import sys

import numpy as np

import cluster_targets as ct
import exchange_terms as et
import hierarchy as hy
import m4f_allorder as ao
import pair_targets as pt
import slater_kernels as sk

KJ, BOHR = hy.KJ, pt.BOHR
NAMES = ("one_tv", "one_oo", "one_x", "two", "third")


def exact_blocks(cfg, sides, coords):
    eng, space, Pm, C0, off, x = ct.frozen_cluster(cfg, sides, coords)
    mol, sl, occ_frag, t_frag, Tall = x["mol"], x["slices"], x["occ_frag"], x["t_frag"], x["Tall"]
    n, nao, S = len(sides), mol.nao, eng.S
    D = np.zeros((n, nao, nao))
    for k, X in enumerate(sides):
        D[k, sl[k, 0]:sl[k, 1], sl[k, 0]:sl[k, 1]] = X["sp"]["density"]
    J, Kx = eng.j(D), -0.5 * eng.kx(D)
    kin = mol.intor("int1e_kin")
    Vcl = [hy.scf.hf.get_hcore(hy.make_mol(x["atoms"], {k}, X["q"], cfg)) - kin + J[k] for k, X in enumerate(sides)]
    W_O = {k: np.zeros((C0.shape[1], C0.shape[1])) for k in NAMES + ("third_x",)}
    W_T = {k: np.zeros((Tall.shape[1], C0.shape[1])) for k in NAMES + ("third_x",)}
    for a in range(n):
        ca, ta = occ_frag == a, t_frag == a
        Ca = C0[:, ca]
        others = [c for c in range(n) if c != a]
        Vc, Kc = sum(Vcl[c] for c in others), sum(Kx[c] for c in others)
        W_T["one_tv"][np.ix_(ta, ca)] = Tall[:, ta].T @ Vc @ Ca
        W_O["one_oo"][np.ix_(ca, ca)] = Ca.T @ Vc @ Ca
        W_O["one_x"][np.ix_(ca, ca)] = Ca.T @ Kc @ Ca
        W_T["one_x"][np.ix_(ta, ca)] = Tall[:, ta].T @ Kc @ Ca
        for b in others:
            cb, tb = occ_frag == b, t_frag == b
            V2 = Vcl[b] + Kx[b]
            V3 = sum((Vcl[c] + Kx[c] for c in others if c != b), np.zeros_like(V2))
            W_O["two"][np.ix_(cb, ca)] = C0[:, cb].T @ V2 @ Ca
            W_T["two"][np.ix_(tb, ca)] = Tall[:, tb].T @ V2 @ Ca
            W_O["third"][np.ix_(cb, ca)] = C0[:, cb].T @ V3 @ Ca
            W_T["third"][np.ix_(tb, ca)] = Tall[:, tb].T @ V3 @ Ca
            K3 = sum((Kx[c] for c in others if c != b), np.zeros_like(V2))
            W_O["third_x"][np.ix_(cb, ca)] = C0[:, cb].T @ K3 @ Ca
            W_T["third_x"][np.ix_(tb, ca)] = Tall[:, tb].T @ K3 @ Ca
    return dict(W_O=W_O, W_T=W_T, parts=dict(C0=C0, Tall=Tall, occ_frag=occ_frag, t_frag=t_frag, Vcl=Vcl, Kx=Kx, n=n))


def ri_third(p, x, exchange=True, classical=True):
    """The 'third' block from exact one-centre blocks <P_a | V_c | i_a> pushed through the Slater overlaps (the
    expansion in a's site functions, with nothing else approximated)."""
    q = x["parts"]
    C0, Tall, occ_frag, t_frag, n = q["C0"], q["Tall"], q["occ_frag"], q["t_frag"], q["n"]
    oo, to, nocc = p["oo"], p["to"], p["nocc"]
    W_O, W_T = np.zeros_like(x["W_O"]["third"]), np.zeros_like(x["W_T"]["third"])
    for a in range(n):
        ca, ta = occ_frag == a, t_frag == a
        Phi_a = np.concatenate([C0[:, ca], Tall[:, ta]], axis=1)
        for b in range(n):
            if b == a:
                continue
            V3 = sum(((q["Vcl"][c] if classical else 0) + (q["Kx"][c] if exchange else 0) for c in range(n) if c not in (a, b)),
                     np.zeros_like(q["Vcl"][0]))
            blk = p["PI"][b, a][0] @ (Phi_a.T @ V3 @ C0[:, ca])
            W_O[oo[b]:oo[b + 1], oo[a]:oo[a + 1]] = blk[:nocc[b]]
            W_T[to[b]:to[b + 1], oo[a]:oo[a + 1]] = blk[nocc[b]:]
    return W_O, W_T


def ri_gaussian(p, x, cfg, sides, coords, images):
    """The same expansion with exact overlaps, optionally with r x (valence orbital) added to a's expansion set."""
    q = x["parts"]
    C0, Tall, occ_frag, t_frag, n = q["C0"], q["Tall"], q["occ_frag"], q["t_frag"], q["n"]
    eng, space, Pm, _, off, xx = ct.frozen_cluster(cfg, sides, coords)
    mol, S, sl = xx["mol"], eng.S, xx["slices"]
    oo, to, nocc = p["oo"], p["to"], p["nocc"]
    W_O, W_T = np.zeros_like(x["W_O"]["third"]), np.zeros_like(x["W_T"]["third"])
    Xb = np.asarray(coords) / BOHR
    for a in range(n):
        ca, ta = occ_frag == a, t_frag == a
        Phi_a = np.concatenate([C0[:, ca], Tall[:, ta]], axis=1)
        if images:
            with mol.with_common_orig(Xb[a]):
                r = mol.intor("int1e_r")
            Sa = S[sl[a, 0]:sl[a, 1], sl[a, 0]:sl[a, 1]]
            val = C0[:, ca][sl[a, 0]:sl[a, 1], p["ncore"][a]:]
            extra = np.zeros((mol.nao, 3 * val.shape[1]))
            for al in range(3):                      # r_alpha phi_i projected on a's own atomic functions
                extra[sl[a, 0]:sl[a, 1], al * val.shape[1]:(al + 1) * val.shape[1]] = np.linalg.solve(Sa, r[al][sl[a, 0]:sl[a, 1], sl[a, 0]:sl[a, 1]] @ val)
            Phi_a = np.concatenate([Phi_a, extra], axis=1)
        M = Phi_a.T @ S @ Phi_a
        w_, v_ = np.linalg.eigh(M)
        keep = w_ > 1e-8 * w_.max()
        Minv = (v_[:, keep] / w_[keep]) @ v_[:, keep].T
        for b in range(n):
            if b == a:
                continue
            cb, tb = occ_frag == b, t_frag == b
            V3 = sum((q["Vcl"][c] for c in range(n) if c not in (a, b)), np.zeros_like(q["Vcl"][0]))
            R = Minv @ (Phi_a.T @ V3 @ C0[:, ca])
            Phi_b = np.concatenate([C0[:, cb], Tall[:, tb]], axis=1)
            left = Phi_b.T @ S @ Phi_a @ R                                  # V_c i_a expanded on a
            right = (Phi_b.T @ V3 @ Phi_b) @ (Phi_b.T @ S @ C0[:, ca])      # <P_b| V_c expanded on b (b's set is orthonormal)
            mode = SIDE[0]
            if mode in ("gauged-none", "gauged-point", "gauged-sym"):
                # g is unchanged when a multiple of orbital k itself is added to W_k. Taking that multiple as -<k|V|k>,
                # the three-site element becomes <P_b | V - <i|V|i> | i_a>: the third sites' potential in the overlap
                # region relative to its value on the orbital. Here that reduced element is dropped (none), replaced
                # by its point-charge version (point), or the reference value is shared between the two sites (sym).
                Sbi = Phi_b.T @ S @ C0[:, ca]
                da = np.einsum("pq,pq->q", C0[:, ca], V3 @ C0[:, ca])
                blk = Sbi * da[None, :]
                if mode == "gauged-sym":
                    pa = sum(-sides[c_]["q"] / np.linalg.norm(Xb[a] - Xb[c_]) for c_ in range(n) if c_ not in (a, b))
                    pb = sum(-sides[c_]["q"] / np.linalg.norm(Xb[b] - Xb[c_]) for c_ in range(n) if c_ not in (a, b))
                    blk = blk + 0.5 * (pb - pa) * Sbi
                if mode == "gauged-point":
                    Vp, mu = np.zeros_like(S), 0.0
                    for c_ in range(n):
                        if c_ not in (a, b):
                            with mol.with_rinv_origin(Xb[c_]):
                                Vp -= sides[c_]["q"] * mol.intor("int1e_rinv")
                            mu += -sides[c_]["q"] / np.linalg.norm(Xb[a] - Xb[c_])
                    blk = blk + Phi_b.T @ (Vp - mu * S) @ C0[:, ca]
            elif mode in ("none", "point"):       # no third-site term at all / the exact integral with point charges for the third sites
                Vp = np.zeros_like(S)
                if mode == "point":
                    for c_ in range(n):
                        if c_ not in (a, b):
                            with mol.with_rinv_origin(Xb[c_]):
                                Vp -= sides[c_]["q"] * mol.intor("int1e_rinv") * -1.0 * -1.0
                blk = Phi_b.T @ Vp @ C0[:, ca]
            elif mode in ("a", "b", "ab"):
                blk = {"a": left, "b": right, "ab": 0.5 * (left + right)}[mode]
            elif mode == "mulliken":            # overlap times the mean of the potential on the two functions' own densities
                db = np.einsum("pq,pq->q", Phi_b, V3 @ Phi_b)
                da = np.einsum("pq,pq->q", C0[:, ca], V3 @ C0[:, ca])
                blk = 0.5 * (Phi_b.T @ S @ C0[:, ca]) * (db[:, None] + da[None, :])
            else:                                # moment matrices: V of the third sites expanded about the nucleus, point charges
                order = int(mode[-1])
                def moments(site, Phi):
                    v, g, H = 0.0, np.zeros(3), np.zeros((3, 3))
                    for c_ in range(n):
                        if c_ in (a, b):
                            continue
                        d = Xb[site] - Xb[c_]
                        rr = np.linalg.norm(d)
                        qc = sides[c_]["q"]
                        v += -qc / rr
                        g += qc * d / rr ** 3
                        H += qc * (np.eye(3) / rr ** 3 - 3 * np.outer(d, d) / rr ** 5)
                    with mol.with_common_orig(Xb[site]):
                        r1 = mol.intor("int1e_r")
                        r2 = mol.intor("int1e_rr").reshape(3, 3, mol.nao, mol.nao)
                    M = v * S + np.einsum("a,apq->pq", g, r1)
                    if order >= 2:
                        M = M + 0.5 * np.einsum("ab,abpq->pq", H, r2)
                    return M
                right_m = (Phi_b.T @ moments(b, Phi_b) @ Phi_b) @ (Phi_b.T @ S @ C0[:, ca])
                if mode.startswith("ab-moments"):          # a side as in the model, b side from moments
                    blk = 0.5 * (left + right_m)
                else:                                       # both sides from moments
                    left_m = Phi_b.T @ S @ Phi_a @ (Minv @ (Phi_a.T @ moments(a, Phi_a) @ C0[:, ca]))
                    blk = 0.5 * (left_m + right_m)
            W_O[oo[b]:oo[b + 1], oo[a]:oo[a + 1]] = blk[:nocc[b]]
            W_T[to[b]:to[b + 1], oo[a]:oo[a + 1]] = blk[nocc[b]:]
    return W_O, W_T


_CTX = {}
SIDE = ["a"]


def drive(p, x, swap):
    if swap and swap[0].startswith("gaussian"):
        if x["parts"]["n"] < 3:
            return ao.solve(p)
        SIDE[0] = swap[0].split()[-1]
        tO, tT = ri_gaussian(p, x, *_CTX["args"], images=False)
        return ao.solve(p, sum(p["W_O"][k] for k in NAMES if k != "third") + tO, sum(p["W_T"][k] for k in NAMES if k != "third") + tT)
    if swap and swap[0].startswith("ri"):
        if x["parts"]["n"] < 3:
            return ao.solve(p)
        if swap[0] == "ri mixed":                  # classical part through the expansion, exchange part exact
            tO, tT = ri_third(p, x, exchange=False)
            xq = x["parts"]
            eO, eT = ri_third(p, x, classical=False)
            # exact three-centre exchange = exact third - exact classical third; take it as (exact third) - (RI-free classical) is not available, so use the exact total minus the expanded classical part's exact counterpart
            WO = sum(p["W_O"][k] for k in NAMES if k != "third") + tO + x["W_O"]["third_x"]
            WT = sum(p["W_T"][k] for k in NAMES if k != "third") + tT + x["W_T"]["third_x"]
            return ao.solve(p, WO, WT)
        tO, tT = ri_third(p, x, exchange=(swap[0] == "ri exact one-centre"))
        WO = sum(p["W_O"][k] for k in NAMES if k != "third") + tO
        WT = sum(p["W_T"][k] for k in NAMES if k != "third") + tT
        return ao.solve(p, WO, WT)
    WO = sum((x if k in swap else p)["W_O"][k] for k in NAMES)
    WT = sum((x if k in swap else p)["W_T"][k] for k in NAMES)
    return ao.solve(p, WO, WT)


if __name__ == "__main__":
    sdn, fd = sys.argv[1:3]
    OUT = os.environ.get("BLOCKS_OUT", "runs/allorder_blocks_cluster.json")
    ao.OCC_BLOCK = "fit"
    cfg = json.load(open(f"{sdn}/species.json"))["config"]
    fits = json.load(open(f"{fd}/shells.json"))["species"]
    species = sk.load(f"{fd}/shells.json")
    sides, rows = {}, []
    variants = [(), ("third",), ("gaussian gauged-none",), ("gaussian gauged-sym",), ("gaussian gauged-point",)]
    for path in sys.argv[3:]:
        z = np.load(path, allow_pickle=True)
        sym = [str(s) for s in z["symbols"]]
        for s in set(sym):
            if s not in sides:
                sides[s] = pt.load_side(sdn, fd, fits, s)
                et.monomer_matrices(cfg, sides[s])
        n, off, co = len(sym), z["off"], z["coords"]
        Sd = [sides[s] for s in sym]
        p, x = ao.build(cfg, sides, species, sym, co), exact_blocks(cfg, Sd, co)
        pp = {}
        for i, j in itertools.combinations(range(n), 2):
            pp[i, j] = (ao.build(cfg, sides, species, [sym[i], sym[j]], [co[i], co[j]]), exact_blocks(cfg, [Sd[i], Sd[j]], [co[i], co[j]]))
        Ki = np.linalg.inv(z["K_on"])
        w = lambda v: 0.5 * float(v @ Ki @ v) * KJ
        row = {"name": os.path.basename(path)[:-4], "many-body": w(z["d_mb"])}
        for sw in variants:
            _CTX["args"] = (cfg, Sd, co)
            full = drive(p, x, sw)
            for (i, j), (q, y) in pp.items():
                d = drive(q, y, sw)
                full[i] = full[i] - d[0]
                full[j] = full[j] - d[1]
            row["closed" if not sw else "all exact" if sw == NAMES else "exact " + "+".join(sw)] = w(np.concatenate(full) - z["d_mb"])
        rows.append(row)
        print(row["name"], " | ".join(f"{k} {v:.3f}" for k, v in row.items() if k != "name"), flush=True)
        json.dump(rows, open(OUT, "w"), indent=1)
    keys = [k for k in rows[0] if k not in ("name", "many-body")]
    mb = sum(r["many-body"] for r in rows)
    print("unexplained:", {k: round(sum(r[k] for r in rows) / mb, 3) for k in keys})
