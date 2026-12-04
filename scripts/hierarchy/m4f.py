#!/usr/bin/env python3
"""Level 4 of a pair with every piece from closed-form kernels and site quantities, against the exact targets.

    python m4f.py species_wb97mv_tzvpd_m22i shell_fits runs/pairs/NaCl_2.40.npz [more] [--out runs/m4f_closed]

Model pieces (no calculation on the pair, except Gaussian integrals of the ECP operator where an ion has one):
    K_on        species file
    d_es, T     closed-form Coulomb kernels of the shell fits                       (slater_kernels.Pair)
    d_x         separable exact exchange + first-order orthogonality, Slater overlap and kinetic integrals;
                second order ("d_x2"): + tau s (phi_A + phi_B), the overlap factor times the site potentials
    G on-site   first-order static form from the same integrals + electrostatics of the fitted second-order densities
Written per geometry: exact and model d_x and G, and their differences (what a network would be asked for).
"""
import argparse
import json
import os
import time

import numpy as np

import exchange_terms as et
import g_first_order as gf
import hierarchy as hy
import pair_targets as pt
import second_order_density as so2
import site_drive as sd
import slater_kernels as sk
import slater_orbitals as so

KJ, BOHR = hy.KJ, pt.BOHR
NSL = 6
ECP = {"Rb", "Cs", "I", "Xe"}


def lift(X):
    """Rotation-level gradient from a mode-level drive: gamma = K Bm K_on^-1 d (exact for the probes that define the modes)."""
    if "lift" not in X:
        X["lift"] = X["sp"]["K"] @ X["sp"]["Bm"] @ np.linalg.inv(X["sp"]["Pi_inv"])
    return X["lift"]


def model(cfg, A, B, R_ang, species, Rvec=None, with_G=True):
    """Closed-form pieces of the pair A, B. Rvec (bohr, R_B - R_A) places B anywhere; default: on the z axis at R_ang.
    (The Gaussian ECP block is only set up for the z axis.)"""
    sides = (A, B)
    site = [sd.site_matrices(cfg, X) for X in sides]
    fits = [so.fit_species(cfg, X, NSL) for X in sides]
    rho2 = [so2.fit_species(cfg, X, NSL) for X in sides]
    Rv = np.array([0.0, 0.0, R_ang / BOHR]) if Rvec is None else np.asarray(Rvec, float)
    if Rvec is not None and {A["sym"], B["sym"]} & ECP:
        raise NotImplementedError("ECP block for a general orientation")
    key = (A["sym"], B["sym"])
    if key not in et._PAIRS:
        et._PAIRS[key] = sk.Pair(species[A["sym"]], species[B["sym"]])
    e_el, dA, dB, T = et._PAIRS[key].evaluate(Rv)
    nm = [X["sp"]["Bm"].shape[1] for X in sides]
    n = sum(nm)
    off = [0, nm[0]]
    d_es, Tf, d_x, G, o2 = np.zeros(n), np.zeros((n, n)), np.zeros(n), np.zeros((n, n)), np.zeros(n)
    ia, ib = np.array(species[A["sym"]].index), nm[0] + np.array(species[B["sym"]].index)
    d_es[ia], d_es[ib] = dA, dB
    Tf[np.ix_(ia, ib)] = T
    Tf[np.ix_(ib, ia)] = T.T
    # Gaussian integrals of the ECP operator only
    vecp = [None, None]
    if {A["sym"], B["sym"]} & ECP:
        atoms = [(A["sym"], (0.0, 0.0, 0.0)), (B["sym"], (0.0, 0.0, R_ang))]
        mol = hy.make_mol(atoms, {0, 1}, A["q"] + B["q"], cfg)
        kin = mol.intor("int1e_kin")
        sl = mol.aoslice_by_atom()[:, 2:]
        for k, X in enumerate(sides):
            if X["sym"] in ECP:
                molk = hy.make_mol(atoms, {k}, X["q"], cfg)
                full = hy.scf.hf.get_hcore(molk) - kin - molk.intor("int1e_nuc")
                o = 1 - k
                vecp[k] = site[o]["Phi"].T @ full[sl[o, 0]:sl[o, 1], sl[o, 0]:sl[o, 1]] @ site[o]["Phi"]   # between the other ion's site functions
    for a in range(2):
        b = 1 - a
        sa, sb = site[a], site[b]
        Sab, Tab, Simg = so.pair_integrals(fits[a], fits[b], Rv if a == 0 else -Rv)
        na, nb = sa["nocc"], sb["nocc"]
        Bm = sides[a]["sp"]["Bm"]
        ex, orth = sd.drive_from_site(sa, sb, Sab, Tab, False, Simg)
        M = ex + orth
        if vecp[b] is not None:
            M = M + vecp[b][na:, sa["ncore"]:na]
        d_x[off[a]:off[a] + nm[a]] = Bm.T @ (4.0 * M).ravel()
        # second order, reduced to site potentials: g2 / 4 = tau s (phi_A + phi_B); stored without the potentials
        o2[off[a]:off[a] + nm[a]] = Bm.T @ (4.0 * Sab[na:, :nb] @ Sab[sa["ncore"]:na, :nb].T).ravel()
        if not with_G:
            continue
        VB = Sab @ sb["Kx"] @ Sab.T + (vecp[b] if vecp[b] is not None else 0.0)
        s_ = Sab[:, :nb]
        U = np.zeros((nb, Sab.shape[0]))
        U[:, :na] = (sa["eps"][:, None] * s_[:na] - Tab[:na, :nb] - sa["vxc"][:na, :] @ s_).T
        U[:, na:] = Simg[:, :nb].T
        Y = (sb["eps"][None, :] * s_ - Tab[:, :nb] - Sab @ sb["vxc"][:, :nb]).T
        fA = sa["Phi"].T @ sides[a]["sp"]["fock"] @ sa["Phi"]
        blk = sum(gf.g_block(sa, Bm, VB, s_, U + Y, fA).values())
        blk = blk + so2.g_electrostatic(rho2[a], species[sides[b]["sym"]], Rv if a == 0 else -Rv,
                                        key=(sides[a]["sym"], sides[b]["sym"], NSL))
        G[off[a]:off[a] + nm[a], off[a]:off[a] + nm[a]] = blk
    # for the pair alone phi_A + phi_B = -(q_A + q_B) / R (point charges): zero for a neutral pair
    phi = -(A["q"] + B["q"]) / np.linalg.norm(Rv)
    return dict(electrostatic=e_el, d_es=d_es, T=Tf, d_x=d_x, G=G, o2=o2, d_x2=d_x + phi * o2)


def compare(cfg, sides, path, species):
    z = np.load(path, allow_pickle=True)
    name = os.path.basename(path)[:-4]
    R_ang = float(z["R"]) * BOHR
    syms = name.rsplit("_", 1)[0]
    a = next(s for s in sorted(sides, key=len, reverse=True) if syms.startswith(s))
    b = syms[len(a):]
    A, B = sides[a], (dict(sides[b]) if a == b else sides[b])
    t0 = time.time()
    m = model(cfg, A, B, R_ang, species)
    dt = time.time() - t0
    nA = int(z["nA"])
    K_on, G, T, d, d_es, d_x = (z[k] for k in ("K_on", "G", "T", "d", "d_es", "d_x"))
    Gon = np.zeros_like(G)
    Gon[:nA, :nA], Gon[nA:, nA:] = G[:nA, :nA], G[nA:, nA:]
    e = lambda K, v: pt.solve(K, v) * KJ
    row = {"name": name, "pair": f"{a}-{b}", "R": R_ang, "seconds": dt,
           "exact": e(K_on + T + G, d), "model": e(K_on + m["T"] + m["G"], m["d_es"] + m["d_x"]),
           "model, G = 0": e(K_on + m["T"], m["d_es"] + m["d_x"]),
           "model drive, exact G": e(K_on + T + G, m["d_es"] + m["d_x"]),
           "exact drive, model G": e(K_on + T + m["G"], d),
           "model Coulomb only": e(K_on + m["T"] + G, m["d_es"] + d_x),
           "model, second order": e(K_on + m["T"] + m["G"], m["d_es"] + m["d_x2"]),
           "second-order drive, exact G": e(K_on + T + G, m["d_es"] + m["d_x2"]),
           "rel d_x second order": float(np.linalg.norm(m["d_x2"] - d_x) / max(np.linalg.norm(d_x), 1e-300)),
           "electrostatic exact": float(z["electrostatic"]) * KJ, "electrostatic model": m["electrostatic"] * KJ,
           "rel d_x": float(np.linalg.norm(m["d_x"] - d_x) / max(np.linalg.norm(d_x), 1e-300)),
           "rel G": float(np.linalg.norm(m["G"] - Gon) / max(np.linalg.norm(Gon), 1e-300))}
    arrays = dict(labels=z["labels"], nA=nA, R=R_ang, K_on=K_on, d_es_exact=d_es, d_es_model=m["d_es"], T_exact=T, T_model=m["T"],
                  d_x_exact=d_x, d_x_model=m["d_x"], d_x_residual=d_x - m["d_x"], o2=m["o2"], d_x_model2=m["d_x2"], G_exact=G, G_model=m["G"],
                  G_residual=G - m["G"])
    return row, arrays


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("species_dir")
    ap.add_argument("fits_dir")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default="runs/m4f_closed")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg = json.load(open(f"{a.species_dir}/species.json"))["config"]
    fits = json.load(open(f"{a.fits_dir}/shells.json"))["species"]
    species = sk.load(f"{a.fits_dir}/shells.json")
    sides = {}
    for path in a.files:
        syms = os.path.basename(path).rsplit("_", 1)[0]
        for s_ in fits:
            if s_ in syms and s_ not in sides:
                pass
        # the two symbols: longest match first
        first = next(s_ for s_ in sorted(fits, key=len, reverse=True) if syms.startswith(s_))
        second = syms[len(first):]
        for s_ in (first, second):
            if s_ not in sides:
                sides[s_] = pt.load_side(a.species_dir, a.fits_dir, fits, s_)
                et.monomer_matrices(cfg, sides[s_])
        row, arrays = compare(cfg, sides, path, species)
        np.savez_compressed(f"{a.out}/{row['name']}.npz", **arrays)
        json.dump(row, open(f"{a.out}/{row['name']}.json", "w"), indent=1)
        print(f"{row['pair']:6s} {row['R']:5.2f}: exact {row['exact']:8.2f}  model {row['model']:8.2f}  (G = 0 {row['model, G = 0']:8.2f}; "
              f"model drive + exact G {row['model drive, exact G']:8.2f}; exact drive + model G {row['exact drive, model G']:8.2f})  "
              f"elst {row['electrostatic model'] - row['electrostatic exact']:+.2f}  rel d_x {row['rel d_x']:.2f}  rel G {row['rel G']:.2f}  [{row['seconds']:.0f} s]",
              flush=True)
