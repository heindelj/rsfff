#!/usr/bin/env python3
"""Exact level-4 targets of a pair from the species files, without the full K and without any SCF.

    python pair_targets.py species_wb97mv_tzvpd_m22i shell_fits Na-Cl:2.0,2.4,3.0 [--out runs/pairs]

One Fock build at the frozen (antisymmetrized) state gives the gradient g; one response build per mode gives K P_m.
From these

    d = P_m^T g            d_x = d - d_es            K4 = P_m^T K P_m            G = K4 - K_on - T

with d_es and T the exact Coulomb terms of shell_check.pair_exact (species files alone). Also returned: the frozen
energy and its electrostatic part, the level-4 polarization energy, and what each term is worth in it.
"""
import argparse
import json
import os
import time

import numpy as np
import scipy.linalg as sla

import hierarchy as hy
import shell_check as sc
import shell_fits as sf

KJ, BOHR = hy.KJ, sf.BOHR


def frozen_pair(cfg, A, B, R):
    """Pair objects at the frozen state: molecule, engine, rotation space (polarization only), mode matrix."""
    atoms = [(A["sym"], (0.0, 0.0, 0.0)), (B["sym"], (0.0, 0.0, R * BOHR))]
    mol = hy.make_mol(atoms, {0, 1}, A["q"] + B["q"], cfg)
    eng = hy.Engine(mol, cfg)
    sl = mol.aoslice_by_atom()[:, 2:]
    occ, tar, occ_frag, occ_val, t_frag = [], [], [], [], []
    for k, X in enumerate((A, B)):
        sp = X["sp"]
        C, T = np.zeros((mol.nao, sp["C_occ"].shape[1])), np.zeros((mol.nao, sp["targets"].shape[1]))
        C[sl[k, 0]:sl[k, 1]], T[sl[k, 0]:sl[k, 1]] = sp["C_occ"], sp["targets"]
        occ.append(C)
        tar.append(T)
        nocc, ncore = C.shape[1], int(sp["ncore"])
        occ_frag += [k] * nocc
        occ_val += [False] * ncore + [True] * (nocc - ncore)
        t_frag += [k] * T.shape[1]
    C0, Tall = np.concatenate(occ, axis=1), np.concatenate(tar, axis=1)
    occ_frag, occ_val, t_frag = np.array(occ_frag), np.array(occ_val), np.array(t_frag)
    mask = (t_frag[:, None] == occ_frag[None, :]) & occ_val[None, :]
    space = hy.Space(eng, C0, Tall, mask)
    rf = t_frag[space.tidx]
    nm = [X["sp"]["Bm"].shape[1] for X in (A, B)]
    Pm = np.zeros((space.n, sum(nm)))
    off = 0
    for k, X in enumerate((A, B)):
        Pm[rf == k, off:off + nm[k]] = X["sp"]["Bm"]
        off += nm[k]
    return dict(mol=mol, eng=eng, space=space, Pm=Pm, C0=C0, Tall=Tall, occ_frag=occ_frag, occ_val=occ_val, t_frag=t_frag,
                slices=sl, nm=nm)


def targets(cfg, A, B, R, kernel="full"):
    t0 = time.time()
    fp = frozen_pair(cfg, A, B, R)
    eng, space, Pm = fp["eng"], fp["space"], fp["Pm"]
    E, g, st = space.energy_gradient()
    S = eng.S
    w, v = np.linalg.eigh(fp["C0"].T @ S @ fp["C0"])
    C_orth = fp["C0"] @ (v / np.sqrt(w)) @ v.T
    resp = eng.resp_full(C_orth) if kernel == "full" else eng.resp_jk
    KP = space.hess_vec(st, Pm, resp)
    K4 = Pm.T @ KP
    K4 = 0.5 * (K4 + K4.T)
    e_el, dA, dB, T, Z = sc.pair_exact(cfg, A, B, R)
    nA = fp["nm"][0]
    d_es = np.concatenate([dA, dB])
    Tf = np.zeros_like(K4)
    Tf[:nA, nA:], Tf[nA:, :nA] = T, T.T
    K_on = sla.block_diag(A["sp"]["Pi_inv"], B["sp"]["Pi_inv"])
    d = Pm.T @ g
    e_frag = float(A["sp"]["energy"]) + float(B["sp"]["energy"])
    out = dict(R=R, frozen=E - e_frag, electrostatic=e_el, d=d, d_es=d_es, d_x=d - d_es, K4=K4, K_on=K_on, T=Tf,
               G=K4 - K_on - Tf, builds=eng.nbuild, seconds=time.time() - t0,
               labels=np.array([str(l) for X in (A, B) for l in X["sp"]["mode_label"]]), nA=nA)
    out["_frozen_pair"], out["_state"], out["_g"] = fp, st, g
    return out


def solve(K, d):
    """-1/2 d K^-1 d on the modes that exist (He has empty quadrupole and octupole modes)."""
    keep = np.abs(np.diag(K)) > 1e-12
    return -0.5 * float(d[keep] @ np.linalg.solve(K[np.ix_(keep, keep)], d[keep]))


def summary(t):
    K4, d, des, dx, K_on, T, G = (t[k] for k in ("K4", "d", "d_es", "d_x", "K_on", "T", "G"))
    return {"R": t["R"] * BOHR, "frozen": t["frozen"] * KJ, "electrostatic": t["electrostatic"] * KJ,
            "pauli": (t["frozen"] - t["electrostatic"]) * KJ, "level4": solve(K4, d) * KJ,
            "without_dx": solve(K4, des) * KJ, "without_G": solve(K_on + T, d) * KJ,
            "G_onsite_only": solve(K_on + T + sla.block_diag(G[:t["nA"], :t["nA"]], G[t["nA"]:, t["nA"]:]), d) * KJ,
            "builds": t["builds"], "seconds": t["seconds"]}


def load_side(species_dir, fits_dir, fits, sym, set_name="m22i"):
    X = {"sym": sym, "q": int(fits[sym]["charge"]), "fit": fits[sym]}
    X["sp"], X["rad"], X["modes"] = sc.load_species(species_dir, set_name, fits_dir, sym)
    return X


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("species_dir")
    ap.add_argument("fits_dir")
    ap.add_argument("pairs", nargs="+")
    ap.add_argument("--out", default="runs/pairs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg = json.load(open(f"{a.species_dir}/species.json"))["config"]
    fits = json.load(open(f"{a.fits_dir}/shells.json"))["species"]
    for spec in a.pairs:
        pr, rs = spec.split(":")
        x, y = pr.split("-")
        A, B = load_side(a.species_dir, a.fits_dir, fits, x), load_side(a.species_dir, a.fits_dir, fits, y)
        for R in map(float, rs.split(",")):
            t = targets(cfg, A, B, R / BOHR)
            s = summary(t)
            np.savez_compressed(f"{a.out}/{x}{y}_{R:.2f}.npz", **{k: v for k, v in t.items() if not k.startswith("_")})
            print(f"{pr} {R:.2f}: frozen {s['frozen']:9.2f} (elst {s['electrostatic']:9.2f}, rest {s['pauli']:8.2f})  level 4 "
                  f"{s['level4']:8.2f}  without d_x {s['without_dx']:8.2f}  without G {s['without_G']:8.2f}  G on-site only "
                  f"{s['G_onsite_only']:8.2f}   [{s['builds']} builds, {s['seconds']:.0f} s]", flush=True)
