#!/usr/bin/env python3
"""The one-centre exchange drive from site functions only, and the errors of each reduction.

    python site_drive.py species_wb97mv_tzvpd_m22i shell_fits Na-Cl:2.4,3.0 [--slater 4,6]

Site functions of an ion: its occupied orbitals and its targets (acceptor + response functions), orthonormal.
Per ion, in that basis (from the species file): orbital energies, V = F - T - v_xc, the exact-exchange matrix, v_xc.
Per pair: the overlap S between all site functions of the two ions and the kinetic integrals between occupied
orbitals. The additive part of d_x on the rotations (t, i) of ion A next to B is then

    exchange     sum_PQ S_tP K^B_PQ S_Qi                                  (P, Q: site functions of B)
    orth, 1st    - sum_j S_tj (eps_j S_ji - T_ji - sum_P vxc^B_jP S_Pi)   (j: occupied orbitals of B)
    orth, 2nd    - sum_j <V_A t | j> S_ji          (the image V_A t kept as a one-centre function of its own;
                                                    resolving it through A's site functions fails)

Levels compared (level-4 energy with the exact K4 and d_es; ECP operator as a two-centre integral throughout):
    exact | additive exact | atomic-basis resolution (exchange_terms.py) | site-function resolution |
    the same with valence orbitals only as j | site functions + true images |
    the same with all integrals from Slater fits with n exponents per l
"""
import argparse
import json

import numpy as np

import exchange_terms as et
import hierarchy as hy
import pair_targets as pt

KJ, BOHR = hy.KJ, pt.BOHR


def site_matrices(cfg, X):
    """One-centre matrices of an ion in its site-function basis."""
    if "site" in X:
        return X["site"]
    m = et.monomer_matrices(cfg, X)
    sp = X["sp"]
    Phi = np.concatenate([sp["C_occ"], sp["targets"]], axis=1)
    nocc, ncore = sp["C_occ"].shape[1], int(sp["ncore"])
    tr = lambda M: Phi.T @ M @ Phi
    X["site"] = dict(Phi=Phi, nocc=nocc, ncore=ncore, eps=m["eps"], V=tr(m["Vadd"]), Kx=tr(m["Kx"]),
                     vxc=tr(m["F"] - m["kin"] - m["Vadd"]), ortho=float(np.abs(tr(m["S"]) - np.eye(Phi.shape[1])).max()))
    return X["site"]


def drive_from_site(sa, sb, S, T, valence_j=False, Simg=None):
    """Additive exchange drive on the rotations of ion a (targets x valence) from site matrices and the pair
    integrals S (site functions of a x site functions of b) and T (same shape; only occupied-occupied is used)."""
    na, nb = sa["nocc"], sb["nocc"]
    val = slice(sa["ncore"], na)
    j = slice(sb["ncore"], nb) if valence_j else slice(0, nb)
    S_t, S_i = S[na:, :], S[val, :]                      # targets and valence orbitals of a against all of b
    exch = S_t @ sb["Kx"] @ S_i.T
    S_tj, S_ji = S_t[:, j], S_i[:, j].T
    W_ji = sb["eps"][j][:, None] * S_ji - T[val, j].T - sb["vxc"][j, :] @ S_i.T
    # <t| V_A |j>: through a's site functions, or as the overlap of the true image V_A t with j when it is given
    W_tj = sa["V"][na:, :] @ S[:, j] if Simg is None else Simg[:, j]
    return exch, -S_tj @ W_ji - W_tj @ S_ji


def analyse(cfg, A, B, R_ang, slater=None):
    t = et.decompose(cfg, A, B, R_ang / BOHR)
    fp, d, K4 = t["_frozen_pair"], t["pieces"], t["K4"]
    eng, mol, Pm, mask = fp["eng"], fp["mol"], fp["Pm"], fp["space"].mask
    S, kin, sl = eng.S, mol.intor("int1e_kin"), fp["slices"]
    sides = (A, B)
    site = [site_matrices(cfg, X) for X in sides]
    e = lambda v: pt.solve(K4, v) * KJ
    base = d["es"] + d["ecp"]
    row = {"pair": f"{A['sym']}-{B['sym']}", "R": R_ang, "exact": e(d["exact"]),
           "additive exact": e(base + d["exchange"] + d["orth1_add"]),
           "atomic-basis resolution": e(base + d["exchange_sep_noecp"] + d["orth1_kinetic"])}
    ref_vec = d["exchange"] + d["orth1_add"]

    def assemble(Sfun, Tfun, valence_j, Ifun=None):
        M = np.zeros(mask.shape)
        for a in range(2):
            b = 1 - a
            Sab, Tab = Sfun(a, b), Tfun(a, b)
            ex, orth = drive_from_site(site[a], site[b], Sab, Tab, valence_j, None if Ifun is None else Ifun(a, b))
            ta = np.nonzero(fp["t_frag"] == a)[0]
            oa = np.nonzero((fp["occ_frag"] == a) & fp["occ_val"])[0]
            M[np.ix_(ta, oa)] = ex + orth
        return Pm.T @ (4.0 * M[mask])
    aa = [slice(sl[k, 0], sl[k, 1]) for k in range(2)]
    gS = lambda a, b: site[a]["Phi"].T @ S[aa[a], aa[b]] @ site[b]["Phi"]
    gT = lambda a, b: site[a]["Phi"].T @ kin[aa[a], aa[b]] @ site[b]["Phi"]
    for name, vj in (("site functions", False), ("site functions, valence j", True)):
        v = assemble(gS, gT, vj)
        row[name] = e(base + v)
        row[name + " rel"] = float(np.linalg.norm(v - ref_vec) / np.linalg.norm(ref_vec))
    mono = [X["mono"] for X in sides]
    img = [np.linalg.solve(mono[k]["S"], mono[k]["Vadd"] @ site[k]["Phi"][:, site[k]["nocc"]:]) for k in range(2)]
    gI = lambda a, b: img[a].T @ S[aa[a], aa[b]] @ site[b]["Phi"]
    v = assemble(gS, gT, False, gI)
    row["site functions + images"] = e(base + v)
    row["site functions + images rel"] = float(np.linalg.norm(v - ref_vec) / np.linalg.norm(ref_vec))
    if slater:
        import slater_orbitals as so
        for n in slater:
            fits = [so.fit_species(cfg, X, n) for X in sides]
            Rvec = np.array([0.0, 0.0, R_ang / BOHR])
            cache = {}

            def ST(a, b):
                if (a, b) not in cache:
                    cache[a, b] = so.pair_integrals(fits[a], fits[b], Rvec if a == 0 else -Rvec)
                return cache[a, b]
            v = assemble(lambda a, b: ST(a, b)[0], lambda a, b: ST(a, b)[1], False, lambda a, b: ST(a, b)[2])
            row[f"Slater {n}"] = e(base + v)
            row[f"Slater {n} rel"] = float(np.linalg.norm(v - ref_vec) / np.linalg.norm(ref_vec))
            Sg, Ss = gS(0, 1), ST(0, 1)[0]
            row[f"Slater {n} max |dS|"] = float(np.abs(Sg - Ss).max())
            row[f"Slater {n} max |dT|"] = float(np.abs(gT(0, 1) - ST(0, 1)[1])[:site[0]["nocc"], :site[1]["nocc"]].max())
            row[f"Slater {n} fit"] = max(f["worst"] for f in fits)
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("species_dir")
    ap.add_argument("fits_dir")
    ap.add_argument("pairs", nargs="+")
    ap.add_argument("--slater", default="")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = json.load(open(f"{a.species_dir}/species.json"))["config"]
    fits = json.load(open(f"{a.fits_dir}/shells.json"))["species"]
    slater = [int(x) for x in a.slater.split(",") if x]
    rows, sides = [], {}
    for spec in a.pairs:
        pr, rs = spec.split(":")
        x, y = pr.split("-")
        for s_ in (x, y):
            sides.setdefault(s_, pt.load_side(a.species_dir, a.fits_dir, fits, s_))
        for R in map(float, rs.split(",")):
            r = analyse(cfg, sides[x], sides[y] if x != y else dict(sides[y]), R, slater)
            rows.append(r)
            print(f"{r['pair']} {R:.2f}: " + "  ".join(f"[{k}] {v:.2f}" if isinstance(v, float) and not k.endswith(("rel", "|")) else
                                                     f"[{k}] {v}" if not isinstance(v, float) else f"[{k}] {v:.3g}"
                                                     for k, v in r.items() if k not in ("pair", "R")), flush=True)
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)
