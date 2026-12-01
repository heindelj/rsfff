#!/usr/bin/env python3
"""Coulomb terms of level 4 from the shell fits, against the exact ones from the species files.

    python shell_check.py species_wb97mv_tzvpd_m22i shell_fits --pairs Li-F:1.6 Na-Cl:2.4,3.0 [--set m22i]

For a pair A-B on the z axis three versions of the frozen electrostatic energy, of the electrostatic drive d_es on
every mode and of the mode-mode Coulomb coupling T are computed:

    exact    integrals over the atomic basis with the species files' density matrices (no SCF on the pair)
    radial   two-centre quadrature with the radial functions extracted from the same density matrices (checks the
             quadrature and that a mode is u(r) C_Lm)
    fit      the same quadrature with the shells and parents of shells.json (what a model with closed-form
             kernels evaluates)
    free     as fit, with the parents that carry one more exponent per mode

and, to separate the two sources of error, "shells only" (fitted frozen densities, exact mode densities) and
"modes only" (exact frozen densities, fitted mode densities).

Printed per pair: energies in kJ/mol, errors of d_es and T by mode kind, and the second-order induction energy
-1/2 d Pi d and its first Coulomb correction (Pi d) T (Pi d) / 2 with exact and fitted terms.
"""
import argparse
import json

import numpy as np
from pyscf import scf

import hierarchy as hy
import shell_fits as sf

KJ = hy.KJ
BOHR = sf.BOHR


Radial = sf.Radial


class TwoCentre:
    """Becke-partitioned quadrature for integrands with axial symmetry about the line A (origin) - B (0, 0, R)."""

    def __init__(self, R, nr=260, nc=140, rmin=1e-4, rmax=45.0):
        lr = np.linspace(np.log(rmin), np.log(rmax), nr)
        r = np.exp(lr)
        wr = np.gradient(lr) * r ** 3                       # r^2 dr = r^3 d ln r
        c, wc = np.polynomial.legendre.leggauss(nc)
        rr, cc = np.meshgrid(r, c, indexing="ij")
        w0 = 2 * np.pi * np.outer(wr, wc)
        pts = []
        for centre in (0.0, R):
            z = centre + rr * cc
            rho = rr * np.sqrt(1 - cc * cc)
            ra = np.sqrt(rho ** 2 + z ** 2)
            rb = np.sqrt(rho ** 2 + (z - R) ** 2)
            mu = (ra - rb) / R
            for _ in range(3):
                mu = 1.5 * mu - 0.5 * mu ** 3
            wa = 0.5 * (1 - mu)
            pts.append((ra, z / np.maximum(ra, 1e-300), rb, (z - R) / np.maximum(rb, 1e-300), w0 * (wa if centre == 0.0 else 1 - wa)))
        self.ra, self.ca, self.rb, self.cb, self.w = (np.concatenate([p[i].ravel() for p in pts]) for i in range(5))

    def integral(self, fa, La, fb, Lb, m):
        """int fa(r_A) Theta_{La m}(A) fb(r_B) Theta_{Lb m}(B) d^3r (the azimuthal integral is 2 pi for all m)."""
        return float(np.sum(self.w * fa(self.ra) * sf.theta_lm(La, m, self.ca) * fb(self.rb) * sf.theta_lm(Lb, m, self.cb)))


def load_species(species_dir, set_name, fits_dir, sym):
    sp = np.load(f"{species_dir}/{set_name}/{sym}.npz", allow_pickle=True)
    rad = np.load(f"{fits_dir}/{sym}.npz")
    modes = []
    for lab in sp["mode_label"]:
        _, kind, comp = str(lab).split("/")
        L, m, cs = sf.COMPONENT[comp]
        modes.append((kind, L, m, cs))
    return sp, rad, modes


def pair_exact(cfg, A, B, R):
    """E_elst, d_es (A's modes, B's modes), T (A x B) from integrals over the atomic basis."""
    atoms = [(A["sym"], (0.0, 0.0, 0.0)), (B["sym"], (0.0, 0.0, R * BOHR))]            # make_mol takes Angstrom
    mol = hy.make_mol(atoms, {0, 1}, A["q"] + B["q"], cfg)
    sl = mol.aoslice_by_atom()[:, 2:]
    nao = mol.nao

    def embed(M, k):
        out = np.zeros((nao, nao))
        out[sl[k, 0]:sl[k, 1], sl[k, 0]:sl[k, 1]] = M
        return out
    # nuclear Coulomb potential only (valence charge under an ECP); the ECP operator is not electrostatics
    Vn = [hy.make_mol(atoms, {k}, X["q"], cfg).intor("int1e_nuc") for k, X in enumerate((A, B))]
    D = [embed(X["sp"]["density"], k) for k, X in enumerate((A, B))]
    rho = [np.array([embed(M + M.T, k) for M in X["sp"]["mode_density"]]) for k, X in enumerate((A, B))]
    J = scf.hf.get_jk(mol, np.concatenate([np.array(D), rho[1]]), hermi=1, with_k=False)[0]
    JD, Jb = J[:2], J[2:]
    Z = mol.atom_charges()
    e = Z[0] * Z[1] / R + np.sum(D[0] * Vn[1]) + np.sum(D[1] * Vn[0]) + np.sum(D[0] * JD[1])
    dA = np.einsum("aij,ij->a", rho[0], Vn[1] + JD[1])
    dB = np.einsum("aij,ij->a", rho[1], Vn[0] + JD[0])
    T = np.einsum("aij,bij->ab", rho[0], Jb)
    return float(e), dA, dB, T, Z


def pair_model(A, B, R, Z, which, grid, frozen=None):
    """The same from radial functions: which = 'exact' (species-file radial functions), 'fit' (parents on the shell
    exponents) or 'free' (parents with one more exponent); frozen = 'exact' or 'fit' (default: fit unless which is
    exact) selects the frozen densities separately."""
    key = {"exact": "u_", "fit": "ufit_", "free": "ufree_"}[which]
    which = frozen or ("exact" if which == "exact" else "fit")
    fro, zc, nel, short = [], [], [], []
    for k, X in enumerate((A, B)):
        r = X["rad"]["r"]
        n = X["rad"]["n"] if which == "exact" else X["rad"]["n_shells"]
        f = Radial(r, n, 0)
        N = float(Z[k] - X["q"]) if which == "exact" else float(sum(s_["n"] for s_ in X["fit"]["shells"]))
        fro.append(f)
        nel.append(N)
        zc.append(N + X["q"])
        # short-ranged part of the electron potential: s(r) = N / r - v[n](r)
        short.append(lambda x, f=f, N=N: N / np.maximum(x, 1e-300) - f.pot(x))
    rad = [{kind: Radial(X["rad"]["r"], X["rad"][key + kind], L) for kind, L, m, cs in X["modes"]} for X in (A, B)]
    nuc = lambda x: 1.0 / np.maximum(x, 1e-300)
    Rv = np.array([R])
    # frozen electrostatics in penetration form: q q / R + Z_A s_B(R) + q_B s_A(R) - <n_A | s_B>
    e = (A["q"] * B["q"] / R + zc[0] * float(short[1](Rv)[0]) + B["q"] * float(short[0](Rv)[0])
         - grid.integral(fro[0].dens, 0, short[1], 0, 0))
    # drive: d = -int rho_mode phi_other, phi = q / r + s(r); the point-charge part is the mode's potential at the
    # other nucleus
    dA = np.zeros(len(A["modes"]))
    for i, (kind, L, m, cs) in enumerate(A["modes"]):
        if m == 0:
            f = rad[0][kind]
            dA[i] = -(B["q"] * float(f.pot(Rv)[0]) + grid.integral(f.dens, L, short[1], 0, 0))
    dB = np.zeros(len(B["modes"]))
    for i, (kind, L, m, cs) in enumerate(B["modes"]):
        if m == 0:
            f = rad[1][kind]
            dB[i] = -(A["q"] * (-1) ** L * float(f.pot(Rv)[0]) + grid.integral(short[0], 0, f.dens, L, 0))
    T = np.zeros((len(A["modes"]), len(B["modes"])))
    cache = {}
    for i, (ka, La, ma, ca) in enumerate(A["modes"]):
        for j, (kb, Lb, mb, cb) in enumerate(B["modes"]):
            if ma != mb or (ma > 0 and ca != cb):
                continue
            tag = (ka, kb, ma)
            if tag not in cache:
                cache[tag] = grid.integral(rad[0][ka].dens, La, rad[1][kb].pot, Lb, ma)
            T[i, j] = cache[tag]
    return float(e), dA, dB, T


def by_kind(modes, x, ref):
    out = {}
    for kind in dict.fromkeys(k for k, *_ in modes):
        idx = [i for i, md in enumerate(modes) if md[0] == kind]
        nrm = np.linalg.norm(ref[idx])
        out[kind] = (float(nrm), float(np.linalg.norm(x[idx] - ref[idx]) / nrm) if nrm > 0 else 0.0)
    return out


def check_pair(cfg, species_dir, set_name, fits_dir, fits, a, b, R_ang, validate=True):
    R = R_ang / BOHR
    A, B = ({"sym": s, "q": int(fits[s]["charge"]), "fit": fits[s]} for s in (a, b))
    for X in (A, B):
        X["sp"], X["rad"], X["modes"] = load_species(species_dir, set_name, fits_dir, X["sym"])
    e0, dA0, dB0, T0, Z = pair_exact(cfg, A, B, R)
    grid = TwoCentre(R)
    res = {"pair": f"{a}-{b}", "R": R_ang, "elst_exact": e0 * KJ}
    versions = {"fit": pair_model(A, B, R, Z, "fit", grid), "free": pair_model(A, B, R, Z, "free", grid),
                "shells only": pair_model(A, B, R, Z, "exact", grid, frozen="fit"),
                "modes only": pair_model(A, B, R, Z, "fit", grid, frozen="exact")}
    if validate:
        versions["radial"] = pair_model(A, B, R, Z, "exact", grid)
    PiA, PiB = A["sp"]["Pi"], B["sp"]["Pi"]
    nA = len(dA0)
    Pi = np.zeros((nA + len(dB0), nA + len(dB0)))
    Pi[:nA, :nA], Pi[nA:, nA:] = PiA, PiB

    def energies(dA, dB, T):
        d = np.concatenate([dA, dB])
        Tf = np.zeros_like(Pi)
        Tf[:nA, nA:], Tf[nA:, :nA] = T, T.T
        z = Pi @ d
        return -0.5 * float(d @ z) * KJ, 0.5 * float(z @ Tf @ z) * KJ
    res["induction_exact"], res["coupling_exact"] = energies(dA0, dB0, T0)
    for name, (e, dA, dB, T) in versions.items():
        i1, i2 = energies(dA, dB, T)
        i1x, _ = energies(dA, dB, T0)
        _, i2x = energies(dA0, dB0, T)
        res[name] = {"elst": e * KJ, "elst_error": (e - e0) * KJ, "induction": i1, "coupling": i2,
                     "coupling_T_only": i2x,
                     "d_es": {a: by_kind(A["modes"], dA, dA0), b + ("'" if a == b else ""): by_kind(B["modes"], dB, dB0)},
                     "T_rel_error": float(np.linalg.norm(T - T0) / np.linalg.norm(T0))}
        # T by kind pair
        tk = {}
        for ka in dict.fromkeys(k for k, *_ in A["modes"]):
            for kb in dict.fromkeys(k for k, *_ in B["modes"]):
                ia = [i for i, md in enumerate(A["modes"]) if md[0] == ka]
                ib = [i for i, md in enumerate(B["modes"]) if md[0] == kb]
                ref = T0[np.ix_(ia, ib)]
                if np.linalg.norm(ref) > 0:
                    tk[f"{ka}/{kb}"] = (float(np.linalg.norm(ref)), float(np.linalg.norm(T[np.ix_(ia, ib)] - ref) / np.linalg.norm(ref)))
        res[name]["T_by_kind"] = tk
    return res


def show(res):
    print(f"{res['pair']} {res['R']:.2f} A: elst exact {res['elst_exact']:10.2f}; -1/2 d Pi d {res['induction_exact']:9.2f}; "
          f"coupling {res['coupling_exact']:8.2f}")
    for name in ("shells only", "modes only"):
        v = res[name]
        print(f"   {name:11s}: induction error {v['induction'] - res['induction_exact']:+.2f}")
    for name in ("radial", "fit", "free"):
        if name not in res:
            continue
        v = res[name]
        print(f"   {name:6s} elst error {v['elst_error']:7.3f}   induction {v['induction']:9.2f} ({v['induction'] - res['induction_exact']:+.2f})   "
              f"coupling {v['coupling']:8.2f} ({v['coupling'] - res['coupling_exact']:+.2f}; T alone {v['coupling_T_only'] - res['coupling_exact']:+.2f})   "
              f"|dT|/|T| {v['T_rel_error']:.4f}")
        for s, kinds in v["d_es"].items():
            print(f"          d_es on {s:3s}: " + "  ".join(f"{k} {e:.3f}" for k, (n, e) in kinds.items()))
        if name != "radial":
            print("          T: " + "  ".join(f"{k} {e:.3f}" for k, (n, e) in v["T_by_kind"].items() if n > 0.02 * max(x[0] for x in v["T_by_kind"].values())))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("species_dir")
    ap.add_argument("fits_dir")
    ap.add_argument("--set", default="m22i")
    ap.add_argument("--pairs", nargs="+", required=True, help="A-B:R1,R2,... (Angstrom)")
    ap.add_argument("--no-validate", action="store_true", help="skip the quadrature with the exact radial functions")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = json.load(open(f"{a.species_dir}/species.json"))["config"]
    fits = json.load(open(f"{a.fits_dir}/shells.json"))["species"]
    allres = []
    for spec in a.pairs:
        pr, rs = spec.split(":")
        x, y = pr.split("-")
        for R in map(float, rs.split(",")):
            res = check_pair(cfg, a.species_dir, a.set, a.fits_dir, fits, x, y, R, validate=not a.no_validate)
            show(res)
            allres.append(res)
    if a.out:
        json.dump(allres, open(a.out, "w"), indent=1)
