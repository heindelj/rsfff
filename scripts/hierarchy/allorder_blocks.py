#!/usr/bin/env python3
"""Which block of the closed-form all-order pair drive carries its error?

    python allorder_blocks.py species_wb97mv_tzvpd_m22i shell_fits runs/pairs/NaCl_2.40.npz [more] [--occ fit]

The closed-form W of m4f_allorder.py is split into its blocks, and each is replaced in turn by the same block from
exact integrals over the atomic basis (additive field: nuclei + Coulomb + exact exchange of the neighbour):

    one_tv   targets x occupied, own site, classical        (model: the mode-level d_es lifted to rotations)
    one_oo   occupied x occupied, own site, classical       (model: point charge, or fitted occupied products)
    one_x    own site, exchange                             (model: separable S K S^T)
    two      rows on the neighbour                          (model: kinetic form / image form)
    overlap  sigma and tau                                  (model: Slater fits)

Printed: level-4 energy with the exact stiffness, and the drive error relative to d_x (K_on^-1 metric).
"""
import argparse
import json
import os

import numpy as np

import exchange_terms as et
import hierarchy as hy
import m4f_allorder as ao
import pair_targets as pt
import slater_kernels as sk

KJ, BOHR = hy.KJ, pt.BOHR


def exact_blocks(cfg, A, B, R_bohr):
    fp = pt.frozen_pair(cfg, A, B, R_bohr)
    eng, mol, C0, Tall, sl, occ_frag = fp["eng"], fp["mol"], fp["C0"], fp["Tall"], fp["slices"], fp["occ_frag"]
    t_frag = np.concatenate([[k] * X["sp"]["targets"].shape[1] for k, X in enumerate((A, B))])
    S, nao = eng.S, mol.nao
    atoms = [(A["sym"], (0.0, 0.0, 0.0)), (B["sym"], (0.0, 0.0, R_bohr * BOHR))]
    D = np.zeros((2, nao, nao))
    for k, X in enumerate((A, B)):
        D[k, sl[k, 0]:sl[k, 1], sl[k, 0]:sl[k, 1]] = X["sp"]["density"]
    J, Kx = eng.j(D), -0.5 * eng.kx(D)
    kin = mol.intor("int1e_kin")
    Vcl = [hy.scf.hf.get_hcore(hy.make_mol(atoms, {k}, X["q"], cfg)) - kin + J[k] for k, X in enumerate((A, B))]
    names = ("one_tv", "one_oo", "one_x", "two", "third")
    W_O = {k: np.zeros((C0.shape[1], C0.shape[1])) for k in names}
    W_T = {k: np.zeros((Tall.shape[1], C0.shape[1])) for k in names}
    for a in range(2):
        b = 1 - a
        ca, cb, ta, tb = occ_frag == a, occ_frag == b, t_frag == a, t_frag == b
        Ca = C0[:, ca]
        W_T["one_tv"][np.ix_(ta, ca)] = Tall[:, ta].T @ Vcl[b] @ Ca
        W_O["one_oo"][np.ix_(ca, ca)] = Ca.T @ Vcl[b] @ Ca
        W_O["one_x"][np.ix_(ca, ca)] = Ca.T @ Kx[b] @ Ca
        W_T["one_x"][np.ix_(ta, ca)] = Tall[:, ta].T @ Kx[b] @ Ca
        W_O["two"][np.ix_(cb, ca)] = C0[:, cb].T @ (Vcl[b] + Kx[b]) @ Ca
        W_T["two"][np.ix_(tb, ca)] = Tall[:, tb].T @ (Vcl[b] + Kx[b]) @ Ca
    return dict(sigma=C0.T @ S @ C0, tau=Tall.T @ S @ C0, W_O=W_O, W_T=W_T)


def analyse(cfg, sides, species, path):
    z = np.load(path, allow_pickle=True)
    name = os.path.basename(path)[:-4]
    syms = name.rsplit("_", 1)[0]
    a = next(s for s in sorted(sides, key=len, reverse=True) if syms.startswith(s))
    b = syms[len(a):]
    R = float(z["R"])
    A, B = sides[a], (dict(sides[b]) if a == b else sides[b])
    loc = {a: A, b: B} if a != b else {a: A}
    p = ao.build(cfg, sides, species, [a, b], [(0, 0, 0), (0, 0, R * BOHR)])
    x = exact_blocks(cfg, A, B, R)
    K4 = z["K_on"] + z["T"] + z["G"]
    Ki = np.linalg.inv(z["K_on"])
    w = lambda v: float(np.sqrt(v @ Ki @ v))

    def run(swap=(), overlap=False):
        q = dict(p)
        if overlap:
            q["sigma"], q["tau"] = x["sigma"], x["tau"]
        WO = sum((x if k in swap else p)["W_O"][k] for k in p["W_O"])
        WT = sum((x if k in swap else p)["W_T"][k] for k in p["W_T"])
        d = np.concatenate(ao.solve(q, WO, WT))
        return pt.solve(K4, d) * KJ, w(d - z["d"]) / w(z["d_x"])
    blocks = ("one_tv", "one_oo", "one_x", "two")
    row = {"name": name, "exact": pt.solve(K4, z["d"]) * KJ, "closed form": run()}
    for k in blocks:
        row[f"exact {k}"] = run((k,))
    row["exact overlap"] = run((), True)
    row["exact W"] = run(blocks)
    row["all exact"] = run(blocks, True)
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("species_dir")
    ap.add_argument("fits_dir")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--occ", default="point")
    ap.add_argument("--out", default="runs/allorder_blocks.json")
    a = ap.parse_args()
    ao.OCC_BLOCK = a.occ
    cfg = json.load(open(f"{a.species_dir}/species.json"))["config"]
    fits = json.load(open(f"{a.fits_dir}/shells.json"))["species"]
    species = sk.load(f"{a.fits_dir}/shells.json")
    sides, rows = {}, []
    for path in a.files:
        syms = os.path.basename(path).rsplit("_", 1)[0]
        first = next(s for s in sorted(fits, key=len, reverse=True) if syms.startswith(s))
        for s in (first, syms[len(first):]):
            if s not in sides:
                sides[s] = pt.load_side(a.species_dir, a.fits_dir, fits, s)
                et.monomer_matrices(cfg, sides[s])
        row = analyse(cfg, sides, species, path)
        rows.append(row)
        print(f"{row['name']:11s} exact {row['exact']:7.2f} | " + " | ".join(f"{k} {v[0]:.2f} ({v[1]:.2f})" for k, v in row.items() if isinstance(v, tuple)), flush=True)
        json.dump(rows, open(a.out, "w"), indent=1)
