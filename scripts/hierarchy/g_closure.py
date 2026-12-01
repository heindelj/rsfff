#!/usr/bin/env python3
"""On-site G as the neighbour's one-electron operator acting on the second-order density of a pair of modes.

    python g_closure.py species_wb97mv_tzvpd_m22i shell_fits Na-Cl:2.4,3.0

A rotation theta of ion A changes its density at second order by 2 (T theta theta^T T^T - C theta^T theta C^T). In a
fixed one-electron operator V of the neighbour that is the stiffness change

    G_ab = 4 [ tr(X_a^T V_tt X_b) - tr(X_a V_ii X_b^T) ]        X_a: mode a as a (targets x valence) matrix

evaluated for V = electrostatic potential of B; + ECP and exact exchange of B; + the first-order orthogonality
operator -(P_B V_B + V_A P_B), symmetrized; and for the whole change of the Fock operator F - F_A.
"""
import json
import sys

import numpy as np

import hierarchy as hy
import pair_targets as pt

KJ, BOHR = hy.KJ, pt.BOHR


def run(cfg, A, B, R_ang):
    t = pt.targets(cfg, A, B, R_ang / BOHR)
    fp, st = t["_frozen_pair"], t["_state"]
    eng, mol, C0, Tall = fp["eng"], fp["mol"], fp["C0"], fp["Tall"]
    S, F, sl = eng.S, st["F"], fp["slices"]
    nao = mol.nao
    kin = mol.intor("int1e_kin")
    atoms = [(A["sym"], (0.0, 0.0, 0.0)), (B["sym"], (0.0, 0.0, R_ang))]
    sides = (A, B)

    def embed(M, k):
        out = np.zeros((nao, nao))
        out[sl[k, 0]:sl[k, 1], sl[k, 0]:sl[k, 1]] = M
        return out
    Dk = np.array([embed(X["sp"]["density"], k) for k, X in enumerate(sides)])
    Jk, Kxk = eng.j(Dk), -0.5 * eng.kx(Dk)
    ves, vadd = [], []
    for k, X in enumerate(sides):
        molk = hy.make_mol(atoms, {k}, X["q"], cfg)
        vn = molk.intor("int1e_nuc")
        ves.append(vn + Jk[k])
        vadd.append(hy.scf.hf.get_hcore(molk) - kin + Jk[k] + Kxk[k])
    nA, nm = t["nA"], fp["nm"]
    G = {k: np.zeros_like(t["G"]) for k in ("es", "additive", "additive + orthogonality", "F - F_A")}
    off = 0
    for a in range(2):
        b = 1 - a
        ta = np.nonzero(fp["t_frag"] == a)[0]
        oa = np.nonzero((fp["occ_frag"] == a) & fp["occ_val"])[0]
        ob = np.nonzero(fp["occ_frag"] == b)[0]
        Ta, Ca, Cb = Tall[:, ta], C0[:, oa], C0[:, ob]
        PbS = Cb @ Cb.T @ S
        O = -(PbS.T @ vadd[b] + vadd[a] @ PbS)
        Fa = embed(sides[a]["sp"]["fock"], a)
        ops = {"es": ves[b], "additive": vadd[b], "additive + orthogonality": vadd[b] + 0.5 * (O + O.T)}
        Bm = sides[a]["sp"]["Bm"]
        X = [Bm[:, m].reshape(len(ta), len(oa)) for m in range(nm[a])]
        for name, V in ops.items():
            Vtt, Vii = Ta.T @ V @ Ta, Ca.T @ V @ Ca
            blk = np.array([[4.0 * (np.sum(xa * (Vtt @ xb)) - np.sum((xa @ Vii) * xb)) for xb in X] for xa in X])
            G[name][off:off + nm[a], off:off + nm[a]] = blk
        # whole field: F - F_A is defined on A's own functions only (A's block of the pair basis)
        aa = slice(sl[a, 0], sl[a, 1])
        dF = (F - Fa)[aa, aa]
        Vtt, Vii = Ta[aa].T @ dF @ Ta[aa], Ca[aa].T @ dF @ Ca[aa]
        G["F - F_A"][off:off + nm[a], off:off + nm[a]] = np.array(
            [[4.0 * (np.sum(xa * (Vtt @ xb)) - np.sum((xa @ Vii) * xb)) for xb in X] for xa in X])
        off += nm[a]
    Gex = t["G"]
    Gon = np.zeros_like(Gex)
    Gon[:nA, :nA], Gon[nA:, nA:] = Gex[:nA, :nA], Gex[nA:, nA:]
    e = lambda g: pt.solve(t["K_on"] + t["T"] + g, t["d"]) * KJ
    row = {"pair": f"{A['sym']}-{B['sym']}", "R": R_ang, "exact": e(Gex), "G = 0": e(0 * Gex), "exact on-site G": e(Gon)}
    keep = np.abs(np.diag(t["K_on"])) > 1e-12
    for name, g in G.items():
        row[name] = e(g)
        row[name + " rel"] = float(np.linalg.norm((g - Gon)[np.ix_(keep, keep)]) / np.linalg.norm(Gon[np.ix_(keep, keep)]))
    return row


if __name__ == "__main__":
    cfg = json.load(open(f"{sys.argv[1]}/species.json"))["config"]
    fits = json.load(open(f"{sys.argv[2]}/shells.json"))["species"]
    rows = []
    for spec in sys.argv[3:]:
        pr, rs = spec.split(":")
        x, y = pr.split("-")
        A, B = pt.load_side(sys.argv[1], sys.argv[2], fits, x), pt.load_side(sys.argv[1], sys.argv[2], fits, y)
        for R in map(float, rs.split(",")):
            r = run(cfg, A, B, R)
            rows.append(r)
            print(f"{r['pair']} {R:.2f}: exact {r['exact']:.2f}  G=0 {r['G = 0']:.2f}  exact on-site {r['exact on-site G']:.2f} | "
                  + "  ".join(f"[{k}] {r[k]:.2f} ({r[k + ' rel']:.2f})" for k in ("es", "additive", "additive + orthogonality", "F - F_A")), flush=True)
    json.dump(rows, open("runs/g_closure.json", "w"), indent=1)
