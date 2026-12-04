#!/usr/bin/env python3
"""The ECP of a neighbour between a site's own functions, in the working basis.

    python ecp_block.py species_dir fits_dir F-Cs:2.35 I-Cs:3.36 Cl-Rb:2.79 [--n 4]

For l <= 2 the def2 ECP of Rb, Cs, I is one potential U_l(r) per channel. Separable form (ecp_separable.py):

    V_ecp = sum_l sum_m sum_kk' |b_lk C_lm> (M_l^-1)_kk' <b_lk' C_lm|,    b_lk = U_l g_k,   g_k = r^l exp(-gamma_k r^2)
    M_l,kk' = 4 pi / (2l + 1) int r^2 g_k U_l g_k' dr

The functions b_lk C_lm are one-centre functions of the ECP ion, fitted on Slater primitives r^(l+x) e^(-zeta r)
(x = 0, 1; NEXP even-tempered exponents) like the images of the targets, so <mu_a | V_ecp,b | nu_a> = Q M^-1 Q^T with
Q the overlaps of a's site functions with them (slater_orbitals.pair_integrals). `fit(sym)` returns the pieces in the
layout of a site-function fit: prims, coef, nsite, plus Minv.
"""
import argparse, json, math
import numpy as np
from scipy.optimize import minimize
import ecp_separable as es
import slater_orbitals as so

NPROJ, NEXP, XS = 4, 8, (0, 1)
_FIT = {}


def fit(sym, n=None):
    n = n or NPROJ
    if (sym, n) in _FIT:
        return _FIT[sym, n]
    U, _ = es.channels(sym)
    r = np.exp(np.linspace(np.log(1e-4), np.log(12.0), 1200))
    wr = np.gradient(r) * r * r
    prims, coefs, blocks, resid = {}, {}, [], {}
    for l in range(so.LMAX + 1):
        prims[l] = []
    index = []                                                # (l, k, m) of every function
    for l, Ul in sorted(U.items()):
        if l > so.LMAX:
            continue
        gam = es.projector_exponents(Ul, n)
        beta = np.array([sum(c * np.exp(-(a + g) * r * r) for _, a, c in Ul) for g in gam])       # b_lk / r^l
        M = np.array([[sum(ct * 0.5 * math.gamma(l + 1.5) / (g1 + g2 + at) ** (l + 1.5) for _, at, ct in Ul) for g2 in gam] for g1 in gam])
        M *= 4 * np.pi / (2 * l + 1)
        target = beta * r ** l
        nrm = np.sum(wr * target ** 2, axis=1)

        def solve(par, rcond=1e-10):
            par = np.clip(par, [-2.0, -4.0], [3.5, 1.5])
            z = np.exp(par[0]) * (1.0 + np.exp(par[1])) ** np.arange(NEXP)
            B = np.array([r ** (l + x) * np.exp(-zz * r) for zz in z for x in XS])
            Bw = B * np.sqrt(wr)
            scale = np.linalg.norm(Bw, axis=1)
            c, *_ = np.linalg.lstsq((Bw / scale[:, None]).T, (target * np.sqrt(wr)).T, rcond=rcond)
            c = (c / scale[:, None]).T
            return z, c, np.sum(wr * (c @ B - target) ** 2, axis=1)
        best = None
        for z0 in (0.8, 1.5, 3.0):
            for b0 in (0.4, 0.8):
                o = minimize(lambda p: float(np.log((solve(p)[2] / nrm).mean() + 1e-16)), [math.log(z0), math.log(b0)],
                             method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-4, maxiter=400))
                if best is None or o.fun < best.fun:
                    best = o
        z, c, res = solve(best.x, so.RCOND_FINAL or 1e-10)
        prims[l] = [(l, x, float(zz)) for zz in z for x in XS]
        coefs[l] = c
        resid[l] = float((res / nrm).max())
        blocks.append((l, np.linalg.pinv(M, rcond=1e-10)))
        index += [(l, k, m) for k in range(n) for m in range(2 * l + 1)]
    nf = len(index)
    coef = {l: np.zeros((nf, 2 * l + 1, len(prims[l]))) for l in prims}
    Minv = np.zeros((nf, nf))
    pos = {t: i for i, t in enumerate(index)}
    for l, Mi in blocks:
        for k in range(n):
            for m in range(2 * l + 1):
                coef[l][pos[l, k, m], m, :] = coefs[l][k]
                for k2 in range(n):
                    Minv[pos[l, k, m], pos[l, k2, m]] = Mi[k, k2]
    _FIT[sym, n] = dict(prims=prims, coef=coef, nsite=nf, nfun=nf, Minv=Minv, residual=resid, index=index)
    return _FIT[sym, n]


def has_ecp(sym):
    return sym in ("Rb", "Cs", "I", "Xe")


def block(fa, sym_b, Rvec, n=None):
    """(ns_a, ns_a) ECP of b (at Rvec from a) between the fitted site functions of a."""
    fe = fit(sym_b, n)
    Q, _, _ = so.pair_integrals({k: v for k, v in fa.items() if k not in ("img_prims", "img_coef")}, fe, np.asarray(Rvec))
    return Q @ fe["Minv"] @ Q.T


if __name__ == "__main__":
    import hierarchy as hy, pair_targets as pt, exchange_terms as et, site_drive as sd, m4f
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("species_dir"); ap.add_argument("fits_dir"); ap.add_argument("pairs", nargs="+"); ap.add_argument("--n", type=int, default=NPROJ)
    a = ap.parse_args()
    cfg = json.load(open(f"{a.species_dir}/species.json"))["config"]
    fits = json.load(open(f"{a.fits_dir}/shells.json"))["species"]
    KJ = 2625.4996
    for spec in a.pairs:
        pr, R = spec.split(":")
        sa, sb = pr.split("-")
        R = float(R)
        A, B = pt.load_side(a.species_dir, a.fits_dir, fits, sa), pt.load_side(a.species_dir, a.fits_dir, fits, sb)
        et.monomer_matrices(cfg, A)
        st = sd.site_matrices(cfg, A)
        fa = so.fit_species(cfg, A, m4f.NSL)
        atoms = [(sa, (0.0, 0.0, 0.0)), (sb, (0.0, 0.0, R))]
        mol = hy.make_mol(atoms, {0, 1}, A["q"] + B["q"], cfg)
        molb = hy.make_mol(atoms, {1}, B["q"], cfg)
        Vex = hy.scf.hf.get_hcore(molb) - molb.intor("int1e_kin") - molb.intor("int1e_nuc")
        na = mol.aoslice_by_atom()[0, 3]
        Phi = np.zeros((mol.nao, st["Phi"].shape[1]))
        Phi[:na] = st["Phi"]
        ve = Phi.T @ Vex @ Phi
        vg = Phi.T @ es.separable(mol, mol.atom_coord(1), sb, a.n) @ Phi
        v = block(fa, sb, np.array([0.0, 0.0, R / pt.BOHR]), a.n)
        no, nc = st["nocc"], st["ncore"]
        Bm, Kon = A["sp"]["Bm"], A["sp"]["Pi_inv"]
        drive = lambda w: Bm.T @ (4.0 * w[no:, nc:no]).ravel()
        mm = lambda d: float(d @ np.linalg.solve(Kon, d))
        de = drive(ve)
        fe = fit(sb, a.n)
        print(f"ECP of {sb} between the functions of {sa} at {R:.2f} A ({a.n} projectors per l; fit residuals {' '.join(f'{x:.1e}' for x in fe['residual'].values())}; "
              f"ECP drive worth {0.5 * mm(de) * KJ:.2f} kJ/mol, frozen {2 * np.trace(ve[:no, :no]) * KJ:.2f})")
        for tag, w in (("separable, Gaussian integrals", vg), ("separable, Slater working basis", v)):
            print(f"   {tag:34s} drive error / ECP drive {np.sqrt(mm(drive(w) - de) / mm(de)):.3f}   frozen-energy error {2 * np.trace((w - ve)[:no, :no]) * KJ:+.2f} kJ/mol   "
                  f"all site functions max error {np.abs(w - ve).max():.5f}", flush=True)
