#!/usr/bin/env python3
"""Stage 1 of the contour formulation (claude/hierarchy_contour.md): reference energies at the fixed frozen Fock matrix.

    python contour_ref.py species_wb97mv_tzvpd_m22i shell_fits cluster_frames.json --k4 runs/cluster_k4 [--rows 0,2] [--out runs/contour_ref.json]

One Fock build at the frozen state of the cluster gives F0. In the site basis (occupied orbitals of every ion, then
their target functions) H = Phi^T F0 Phi, S = Phi^T S Phi. All energies are 2 tr[F0 P] - 2 tr[F0 P_frz] (kJ/mol), i.e.
the one-body part of the hierarchy with the response kernel left out, so that only the algebra is compared:

    pol2 / pol        second order (-1/2 g K0^-1 g, K0 the fixed-F0 Hessian) / all orders; own-site rotations of the valence
    pol2_modes        second order in the level-4 modes, -1/2 d (P^T K0 P)^-1 d
    all2 / all        the same with rotations into every site's target functions (adds charge transfer)
    band              unrestricted: lowest N_occ generalized eigenvalues of (H, S) = the contour / log-determinant value
                      (adds relaxation of the core orbitals)
    sites, pairs      `all` with the rotations restricted to one site, and to one pair minus its two sites (summed); every
                      other ion stays frozen but present, so its occupied orbitals remain in sigma and in the projection
    loops_resp        all - sites - pairs: the many-body response energy that is pure algebra (same F0 throughout)
    loops_frz         2 tr[sigma^-1 F_OO] minus its site and pair sub-block values (the cluster-wide E_orth part)
                      (Raw site blocks of H and S cannot be used for the response: without a neighbour's occupied
                      orbitals in the sub-block its potential has no Pauli partner and the levels collapse.)
    e4, e4_allorder   with the kernel: -1/2 d K4^-1 d from the stored exact K4, and the minimum over the modes of
                      [2 tr F0 P(Pz) - frozen] + 1/2 z (K4 - P^T K0 P) z   (static part to all orders, kernel at second order)
Diagnostics: smallest eigenvalue of S and the gap of (H, S) at N_occ.
"""
import argparse, glob, json, os, time
import numpy as np, scipy.linalg as sla, scipy.optimize as so, scipy.sparse.linalg as spl
import hierarchy as hy, pair_targets as pt, cluster_targets as ct

KJ = hy.KJ
zero = lambda dms: np.zeros_like(np.asarray(dms))


def second_order(space, st, g):
    A = spl.LinearOperator((space.n, space.n), matvec=lambda v: space.hess_vec(st, np.asarray(v).reshape(-1, 1), zero)[:, 0])
    x, info = spl.cg(A, -g, rtol=1e-9, maxiter=4000)
    return 0.5 * float(g @ x), x, info


def all_order(space, F, x0, e0):
    def f(th):
        st = space.state(th)
        return 2.0 * float(np.sum(F * st["P"])) - e0, space.gradient(st, F)
    r = so.minimize(f, x0, jac=True, method="L-BFGS-B", options=dict(maxiter=5000, maxcor=30, ftol=1e-15, gtol=1e-8))
    return float(r.fun), r.x, float(np.abs(r.jac).max())


def lowest(H, S, n):
    return 2.0 * float(sla.eigh(H, S, eigvals_only=True)[:n].sum())


def frame(cfg, sides, coords, K4=None):
    t0 = time.time()
    eng, space, Pm, C0, off, ex = ct.frozen_cluster(cfg, sides, coords)
    E, g, st = space.energy_gradient()
    F, S = st["F"], eng.S
    e0 = 2.0 * float(np.sum(F * st["P"]))
    out = dict(n=len(sides), nao=int(S.shape[0]), t_fock=time.time() - t0)
    # --- polarization (own-site rotations) -------------------------------------------------------------------
    e2, x2, info = second_order(space, st, g)
    ea, xa, gmax = all_order(space, F, x2, e0)
    d = Pm.T @ g
    K0m = Pm.T @ space.hess_vec(st, Pm, zero)
    K0m = 0.5 * (K0m + K0m.T)
    out.update(pol2=e2, pol=ea, pol2_modes=pt.solve(K0m, d), cg_info=int(info), gmax_pol=gmax, nrot_pol=int(space.n))
    # --- all rotation classes of the valence orbitals -----------------------------------------------------------
    Tall, occ_frag, t_frag = ex["Tall"], ex["occ_frag"], ex["t_frag"]
    occ_val = space.mask.any(axis=0)
    full = hy.Space(eng, C0, Tall, np.broadcast_to(occ_val[None, :], space.mask.shape).copy())
    gf = full.gradient(st, F)
    e2f, x2f, info = second_order(full, st, gf)
    eaf, _, gmaxf = all_order(full, F, x2f, e0)
    out.update(all2=e2f, all=eaf, gmax_all=gmaxf, nrot_all=int(full.n))
    # --- site basis: band energy, pair determinants, loops ------------------------------------------------------
    Phi = np.concatenate([C0, Tall], axis=1)
    frag = np.concatenate([occ_frag, t_frag])
    isocc = np.concatenate([np.ones(len(occ_frag), bool), np.zeros(len(t_frag), bool)])
    Hs, Ss = Phi.T @ F @ Phi, Phi.T @ S @ Phi
    nocc = int(isocc.sum())
    w = sla.eigh(Hs, Ss, eigvals_only=True)
    band = 2.0 * float(w[:nocc].sum())
    frz = lambda ix: 2.0 * float(np.trace(np.linalg.solve(Ss[np.ix_(ix, ix)], Hs[np.ix_(ix, ix)])))
    assert abs(frz(np.nonzero(isocc)[0]) - e0) < 1e-8
    nf = len(sides)
    sub = lambda fs, occ_only=False: np.nonzero(np.isin(frag, fs) & (isocc if occ_only else True))[0]
    eb = lambda fs: lowest(Hs[np.ix_(sub(fs), sub(fs))], Ss[np.ix_(sub(fs), sub(fs))], int(isocc[sub(fs)].sum()))
    site_f = [frz(sub([k], True)) for k in range(nf)]
    pair_f = sum(frz(sub([i, j], True)) - site_f[i] - site_f[j] for i in range(nf) for j in range(i + 1, nf))
    # response restricted to one site / one pair, every other ion frozen but present (its occupied orbitals stay in sigma)
    def restricted(fs):
        m = np.isin(t_frag, fs)[:, None] & (np.isin(occ_frag, fs) & occ_val)[None, :]
        sp_ = hy.Space(eng, C0, Tall, m)
        gg = sp_.gradient(st, F)
        e2_, x_, _ = second_order(sp_, st, gg)
        return np.array([e2_, all_order(sp_, F, x_, e0)[0]])
    site_r = [restricted([k]) for k in range(nf)]
    pair_r = sum(restricted([i, j]) - site_r[i] - site_r[j] for i in range(nf) for j in range(i + 1, nf))
    ps = sum(site_r) + pair_r
    out.update(band=band - e0, frz_minus_sites=e0 - sum(site_f), loops_frz=e0 - sum(site_f) - pair_f,
               sites2=float(sum(site_r)[0]), sites=float(sum(site_r)[1]), pairs2=float(pair_r[0]), pairs=float(pair_r[1]),
               loops_resp2=e2f - float(ps[0]), loops_resp=eaf - float(ps[1]),
               s_min=float(np.linalg.eigvalsh(Ss).min()), gap=float(w[nocc] - w[nocc - 1]), homo=float(w[nocc - 1]),
               nsite_fn=int(len(frag)), nocc=nocc)
    # --- with the stored exact stiffness (kernel at second order) ------------------------------------------------
    if K4 is not None:
        Gk = K4 - K0m
        def f(z):
            s = space.state(Pm @ z)
            return 2.0 * float(np.sum(F * s["P"])) - e0 + 0.5 * float(z @ Gk @ z), Pm.T @ space.gradient(s, F) + Gk @ z
        z0 = -np.linalg.solve(K4, d)
        r = so.minimize(f, z0, jac=True, method="L-BFGS-B", options=dict(maxiter=5000, maxcor=30, ftol=1e-15, gtol=1e-9))
        out.update(e4=pt.solve(K4, d), e4_allorder=float(r.fun), gmax_e4=float(np.abs(r.jac).max()),
                   kernel_share=float(np.trace(Gk) / np.trace(K4)))
    for k in ("pol2", "pol", "pol2_modes", "all2", "all", "band", "frz_minus_sites", "loops_frz", "sites2", "sites", "pairs2", "pairs",
              "loops_resp2", "loops_resp", "e4", "e4_allorder"):
        if k in out:
            out[k] *= KJ
    out["seconds"] = time.time() - t0
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("species_dir"); ap.add_argument("fits_dir"); ap.add_argument("frames")
    ap.add_argument("--k4", default=""); ap.add_argument("--rows", default=""); ap.add_argument("--out", default="runs/contour_ref.json")
    ap.add_argument("--max-sites", type=int, default=99)
    a = ap.parse_args()
    cfg = json.load(open(f"{a.species_dir}/species.json"))["config"]
    fits = json.load(open(f"{a.fits_dir}/shells.json"))["species"]
    frames = json.load(open(a.frames))
    k4 = {int(os.path.basename(p)[:3]): p for p in glob.glob(f"{a.k4}/*.npz")} if a.k4 else {}
    rows = [int(r) for r in a.rows.split(",")] if a.rows else sorted(k4, key=lambda r: (len(frames[r]["symbols"]), r))
    done = json.load(open(a.out)) if os.path.exists(a.out) else []
    have = {r["name"] for r in done}
    sides = {}
    for r in rows:
        f = frames[r]
        name = f"{r:03d}_{f['set']}_{''.join(f['symbols'])}"
        if name in have or len(f["symbols"]) > a.max_sites:
            continue
        for s in set(f["symbols"]):
            if s not in sides:
                sides[s] = pt.load_side(a.species_dir, a.fits_dir, fits, s)
        z = np.load(k4[r]) if r in k4 else None
        o = frame(cfg, [sides[s] for s in f["symbols"]], f["coords"], None if z is None else z["K4"])
        o["name"] = name
        if z is not None:
            o["e4_stored"] = float(z["e4"])
        done.append(o)
        json.dump(done, open(a.out, "w"), indent=1)
        print(f"{name:36s} pol {o['pol2']:8.2f} -> {o['pol']:8.2f} | all {o['all2']:8.2f} -> {o['all']:8.2f} | band {o['band']:8.2f} | loops frz "
              f"{o['loops_frz']:7.2f} resp {o['loops_resp2']:6.2f} -> {o['loops_resp']:6.2f} | e4 {o.get('e4', 0):8.2f} ({o.get('e4_stored', 0):8.2f}) -> {o.get('e4_allorder', 0):8.2f}"
              f" | smin {o['s_min']:.1e} gap {o['gap']:.3f} [{o['seconds']:.0f} s]", flush=True)
