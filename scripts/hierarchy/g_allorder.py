#!/usr/bin/env python3
"""Static part of G to all orders in the pair overlap, in closed form from site quantities.

    python g_allorder.py species_wb97mv_tzvpd_m22i shell_fits Na-Cl:2.4,3.0 Cl-Cl:3.2,3.6 [--out runs/g_allorder.json]

With the Fock operator held fixed, E_s = 2 tr[F P(theta)], P = C sigma^-1 C^T, C = C0 + T theta. Its Hessian at the
frozen state, for rotations (t, i) and (u, j) on any sites:

    H(ti, uj) / 4 = A_tu sinv_ij - M_tu L_ij - Gam_tj Th_ui - Th_tj Gam_ui

    A   = T^T (1 - S P) F (1 - P S) T        Fock operator between targets, projected off the occupied space
    M   = T^T (S - S P S) T                  projected overlap of the targets
    L   = sinv C^T F C sinv
    Gam = T^T (1 - S P) F C sinv             (the drive, for every target / occupied combination)
    Th  = T^T S C sinv

`exact_check`: the formula with the exact matrices of the pair against the generator's Hessian-vector products.
`static_closed`: the same formula in the basis of the two ions' site functions, with F acting on a ket of ion a as
F_a + V_b (the additive field of the drive):

    <mu_a | F nu_a> = f_a + V_b between a's functions: occupied-occupied from the fitted products, target-valence from
                      the lifted classical drive, target-target the site potential phi (monopole), + exchange of b
                      resolved through b's site functions
    <mu_b | F nu_a> = <mu_b | F_a nu_a> + <mu_b | V_b nu_a>: eps S for an occupied ket; kinetic + image + v_xc resolved
                      for a target ket; V_b on the bra as in the drive (kinetic form / image form)

G_static = B^T [H - H_0] B + G_es on-site, B^T H B between sites. H_0 is the formula without overlap (sigma = 1, no
two-centre terms, classical one-centre potential only), whose projection is the first-order field term; that term is
taken instead from the fitted second-order densities (G_es), where the target-target potential is exact.
"""
import argparse
import json
import time

import numpy as np

import exchange_terms as et
import m4f
import m4f_allorder as ao
import occupied_density as od
import pair_targets as pt
import second_order_density as so2
import site_drive as sd
import slater_kernels as sk
import slater_orbitals as so

KJ, BOHR, NSL = 2625.4996, pt.BOHR, m4f.NSL


def hessian(S, F, C, T):
    """(nt, nocc, nt, nocc) static Hessian for all target / occupied combinations. F need not be symmetric: it is the
    matrix <mu | F nu> of an operator defined through its action on kets."""
    sinv = np.linalg.inv(C.T @ S @ C)
    P = C @ sinv @ C.T
    Ql, Qr = np.eye(len(S)) - S @ P, np.eye(len(S)) - P @ S
    A = T.T @ Ql @ F @ Qr @ T
    M = T.T @ (S - S @ P @ S) @ T
    L = sinv @ C.T @ F @ C @ sinv
    Gam = T.T @ Ql @ F @ C @ sinv
    Th = T.T @ S @ C @ sinv
    H = (np.einsum("tu,ij->tiuj", A, sinv) - np.einsum("tu,ij->tiuj", M, L)
         - np.einsum("tj,ui->tiuj", Gam, Th) - np.einsum("tj,ui->tiuj", Th, Gam))
    return 4.0 * H, 4.0 * Gam


def exact_check(t):
    """The formula with the pair's exact matrices against hess_vec with the response switched off. Returns the exact
    static K in the modes and the largest deviation."""
    fp, st = t["_frozen_pair"], t["_state"]
    sp_, Pm = fp["space"], fp["Pm"]
    zero = lambda dms: np.zeros_like(np.asarray(dms))
    Ks = Pm.T @ sp_.hess_vec(st, Pm, zero)
    H, _ = hessian(fp["eng"].S, st["F"], fp["C0"], sp_.T)
    Hm = H[sp_.tidx, sp_.oidx][:, sp_.tidx, sp_.oidx]
    Kf = Pm.T @ Hm @ Pm
    return 0.5 * (Ks + Ks.T), float(np.abs(Kf - Ks).max())


def site_blocks(cfg, A, B, species, Rvec, monopole="point"):
    """Everything of the pair in the combined site basis [a's functions, b's functions]."""
    ao._CFG = cfg
    X = (A, B)
    sym = [x["sym"] for x in X]
    st = [sd.site_matrices(cfg, x) for x in X]
    ft = [so.fit_species(cfg, x, NSL) for x in X]
    for x in X:
        od.fit_species(cfg, x)
    ns = [s["Phi"].shape[1] for s in st]
    no = [s["nocc"] for s in st]
    nc = [s["ncore"] for s in st]
    off = [0, ns[0], ns[0] + ns[1]]
    N = off[2]
    Rv = [np.asarray(Rvec), -np.asarray(Rvec)]
    R = float(np.linalg.norm(Rvec))
    PI = [so.pair_integrals(ft[x], ft[1 - x], Rv[x]) for x in range(2)]             # rows x, columns the other ion
    key = (sym[0], sym[1])
    if key not in ao._PAIR:
        ao._PAIR[key] = sk.Pair(species[sym[0]], species[sym[1]])
    _, dA, dB, _ = ao._PAIR[key].evaluate(Rv[0])
    S, F, F0 = np.eye(N), np.zeros((N, N)), np.zeros((N, N))
    fsite = [s["Phi"].T @ x["sp"]["fock"] @ s["Phi"] for s, x in zip(st, X)]
    for x in range(2):
        y = 1 - x
        a, b = slice(off[x], off[x + 1]), slice(off[y], off[y + 1])
        Sxy, Txy, Simg_x = PI[x]                       # <mu_x | nu_y>, kinetic, <V_x t_x | nu_y>
        Syx, Tyx, Simg_y = PI[y]
        S[a, b] = Sxy
        # ---- one-centre block: F on kets of x between functions of x
        d = np.zeros(m4f.lift(X[x]).shape[1])
        d[np.array(species[sym[x]].index)] = dA if x == 0 else dB
        tv = (m4f.lift(X[x]) @ d).reshape(ns[x] - no[x], no[x] - nc[x]) / 4.0
        Vcl = np.zeros((ns[x], ns[x]))
        Vcl[:no[x], :no[x]] = od.block(X[x], species[sym[y]], Rv[x], key=(sym[x], sym[y]))
        Vcl[no[x]:, nc[x]:no[x]] = tv
        Vcl[nc[x]:no[x], no[x]:] = tv.T
        sp_y = species[sym[y]]
        if monopole == "point":
            phi = -X[y]["q"] / R
        else:                                          # frozen potential of y at the nucleus of x, with penetration
            phi = -(sp_y.Z - sum(n_ * (1 - np.exp(-b_ * R) * (1 + 0.5 * b_ * R)) for n_, _, b_ in sp_y.shells)) / R
        Vcl[no[x]:, no[x]:] = phi * np.eye(ns[x] - no[x])
        F[a, a] = fsite[x] + Vcl + Sxy @ st[y]["Kx"] @ Sxy.T
        F0[a, a] = fsite[x] + Vcl
        # ---- two-centre block <mu_y | F nu_x> = <mu_y | F_x nu_x> + <mu_y | V_y nu_x>
        Fx = np.zeros((ns[y], ns[x]))
        Fx[:, :no[x]] = Syx[:, :no[x]] * st[x]["eps"][None, :]                      # occupied kets: eigenfunctions
        Fx[:, no[x]:] = Tyx[:, no[x]:] + Simg_x[:, :].T + Syx @ st[x]["vxc"][:, no[x]:]   # target kets: T + image + v_xc
        Vy = np.zeros((ns[y], ns[x]))
        Vy[:no[y]] = st[y]["eps"][:, None] * Syx[:no[y]] - Tyx[:no[y]] - st[y]["vxc"][:no[y], :] @ Syx   # kinetic form
        Vy[no[y]:] = Simg_y                                                          # image form
        F[b, a] = Fx + Vy
    occ = np.concatenate([np.arange(off[x], off[x] + no[x]) for x in range(2)])
    tar = np.concatenate([np.arange(off[x] + no[x], off[x + 1]) for x in range(2)])
    C, T = np.eye(N)[:, occ], np.eye(N)[:, tar]
    return dict(S=S, F=F, F0=F0, C=C, T=T, ns=ns, no=no, nc=nc, X=X, sym=sym)


def static_closed(cfg, A, B, species, Rvec, monopole="point"):
    """(N, N) closed-form static G in the modes (on-site blocks without G_es, and the blocks between sites), and the
    all-order drive of the same matrices (a consistency check against m4f_allorder)."""
    p = site_blocks(cfg, A, B, species, Rvec, monopole)
    no, nc, ns = p["no"], p["nc"], p["ns"]
    nt = [ns[x] - no[x] for x in range(2)]
    H, Gam = hessian(p["S"], p["F"], p["C"], p["T"])
    N = len(p["S"])
    C0 = p["C"]
    H0, _ = hessian(np.eye(N), p["F0"], C0, p["T"])
    to, oo = [0, nt[0], nt[0] + nt[1]], [0, no[0], no[0] + no[1]]
    Bm = [x["sp"]["Bm"] for x in p["X"]]
    nm = [b.shape[1] for b in Bm]
    mo = [0, nm[0], nm[0] + nm[1]]
    G = np.zeros((mo[2], mo[2]))
    d = np.zeros(mo[2])
    for x in range(2):
        tx, vx = slice(to[x], to[x + 1]), slice(oo[x] + nc[x], oo[x + 1])
        d[mo[x]:mo[x + 1]] = Bm[x].T @ Gam[tx, vx].ravel()
        for y in range(2):
            ty, vy = slice(to[y], to[y + 1]), slice(oo[y] + nc[y], oo[y + 1])
            blk = H[tx, vx][:, :, ty, vy]
            if x == y:
                blk = blk - H0[tx, vx][:, :, ty, vy]
            n1, n2 = blk.shape[0] * blk.shape[1], blk.shape[2] * blk.shape[3]
            G[mo[x]:mo[x + 1], mo[y]:mo[y + 1]] = Bm[x].T @ blk.reshape(n1, n2) @ Bm[y]
    return 0.5 * (G + G.T), d


def _same_site(ns):
    m = np.zeros((sum(ns), sum(ns)))
    m[:ns[0], :ns[0]] = 1.0
    m[ns[0]:, ns[0]:] = 1.0
    return m


def g_es(cfg, A, B, species, Rvec):
    X = (A, B)
    out = []
    for x in range(2):
        r2 = so2.fit_species(cfg, X[x], NSL)
        Rv = np.asarray(Rvec) if x == 0 else -np.asarray(Rvec)
        out.append(so2.g_electrostatic(r2, species[X[1 - x]["sym"]], Rv, key=(X[x]["sym"], X[1 - x]["sym"], NSL)))
    nA = out[0].shape[0]
    G = np.zeros((nA + out[1].shape[0],) * 2)
    G[:nA, :nA], G[nA:, nA:] = out
    return G


def free_static(cfg, X):
    if "free_static" not in X:
        import g_split
        g_split.free_static(cfg, X)
    return X["free_static"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("species_dir")
    ap.add_argument("fits_dir")
    ap.add_argument("pairs", nargs="+")
    ap.add_argument("--out", default="runs/g_allorder.json")
    a = ap.parse_args()
    cfg = json.load(open(f"{a.species_dir}/species.json"))["config"]
    fits = json.load(open(f"{a.fits_dir}/shells.json"))["species"]
    species = sk.load(f"{a.fits_dir}/shells.json")
    ao.OCC_BLOCK = "fit"
    rows = []
    for spec in a.pairs:
        pr, rs = spec.split(":")
        sa, sb = pr.split("-")
        A = pt.load_side(a.species_dir, a.fits_dir, fits, sa)
        B = pt.load_side(a.species_dir, a.fits_dir, fits, sb)
        if sa == sb:
            B = dict(B)
        for X in (A, B):
            et.monomer_matrices(cfg, X)
        for R in map(float, rs.split(",")):
            t0 = time.time()
            t = pt.targets(cfg, A, B, R / BOHR)
            Ks, dev = exact_check(t)
            nA = t["nA"]
            free = [free_static(cfg, X) for X in (A, B)]
            on = np.zeros_like(Ks, bool)
            on[:nA, :nA] = on[nA:, nA:] = True
            Gs = Ks.copy()                                   # exact static G: on-site minus the free ion, inter-site as is
            Gs[:nA, :nA] -= 0.5 * (free[0] + free[0].T)
            Gs[nA:, nA:] -= 0.5 * (free[1] + free[1].T)
            Rvec = np.array([0.0, 0.0, R / BOHR])
            Ges = g_es(cfg, A, B, species, Rvec)
            res = {"pair": pr, "R": R, "formula against the generator (max abs)": dev}
            e = lambda G, d=t["d"]: pt.solve(t["K_on"] + t["T"] + G, d) * KJ
            Li = np.linalg.inv(np.linalg.cholesky(t["K_on"] + 1e-14 * np.eye(len(Ks))))
            low = lambda G: float(np.linalg.eigvalsh(Li @ (t["K_on"] + t["T"] + G) @ Li.T).min())
            nrm = lambda M: float(np.linalg.norm(Li @ M @ Li.T))
            G = t["G"]
            res["energy"] = {"exact G": e(G), "no G": e(0 * G), "exact on-site G": e(G * on), "exact static, on-site": e(Gs * on),
                             "exact static, on-site + between sites": e(Gs)}
            res["lowest eigenvalue"] = {"exact G": low(G), "no G": low(0 * G), "exact static": low(Gs)}
            for mono in ("point", "frozen"):
                Gc, dc = static_closed(cfg, A, B, species, Rvec, mono)
                Gm = Gc + Ges
                tag = f"closed form ({mono})"
                res["energy"][tag + ", on-site"] = e(Gm * on)
                res["energy"][tag + ", on-site + between sites"] = e(Gm)
                res["lowest eigenvalue"][tag] = low(Gm)
                res[tag] = {"on-site error / exact static on-site": nrm((Gm - Gs) * on) / nrm(Gs * on),
                            "between-site error / exact static between sites": nrm((Gm - Gs) * ~on) / max(nrm(Gs * ~on), 1e-300),
                            "drive of the same matrices against exact / d_x":
                                float(np.sqrt((dc - t["d"]) @ np.linalg.solve(t["K_on"], dc - t["d"]) / (t["d_x"] @ np.linalg.solve(t["K_on"], t["d_x"]))))}
            # the model G in use until now (first order; electrostatic part only for like pairs)
            m = m4f.model(cfg, A, B, R, species, Rvec=Rvec)
            res["energy"]["first-order G (all terms)"] = e(m["G"])
            res["energy"]["es-like selection"] = e(m["G"] if A["q"] * B["q"] < 0 else Ges)
            res["lowest eigenvalue"]["first-order G"] = low(m["G"])
            rows.append(res)
            print(f"\n{pr} {R:.2f} A   [formula check {dev:.1e}; {time.time() - t0:.0f} s]")
            print("   level-4 energy with the exact drive (kJ/mol): " + "; ".join(f"{k} {v:.2f}" for k, v in res["energy"].items()))
            print("   lowest eigenvalue of K4 relative to K_on: " + "; ".join(f"{k} {v:.3f}" for k, v in res["lowest eigenvalue"].items()))
            for mono in ("point", "frozen"):
                print(f"   closed form ({mono}): " + "; ".join(f"{k} {v:.3f}" for k, v in res[f"closed form ({mono})"].items()), flush=True)
            json.dump(rows, open(a.out, "w"), indent=1)
