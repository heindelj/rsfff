#!/usr/bin/env python3
"""The ECP of a neighbour between a site's own functions: separable form against the exact integrals.

    python ecp_separable.py species_dir fits_dir Cs-F:2.35 F-Cs:2.35 Cs-I:3.36 I-Cs:3.36 Li-I:2.39

"A-B:R": the ECP of B between the site functions of A. For l <= 2 the def2 ECP is one potential U_l(r) per channel
(the local part cancels inside the semilocal terms); the local part U_L acts on l >= 3 only and is dropped.

    V_ecp ~ sum_l sum_m sum_kk' |U_l g_k Y_lm> (M_l^-1)_kk' <U_l g_k' Y_lm|,   M_l,kk' = <g_k| U_l |g_k'>

g_k = r^l exp(-gamma_k r^2), gamma_k even-tempered. Exact on the span of the g_k Y_lm. Everything here with Gaussian
integrals (PySCF), to test the form and the number of projectors before any Slater fit.
"""
import json, sys
import numpy as np
from math import gamma as Gam
from pyscf import gto
import hierarchy as hy
import pair_targets as pt
import slater_kernels as sk

BOHR, KJ = pt.BOHR, 2625.4996


def channels(sym, name="def2-tzvpd"):
    """{l: [(power, exponent, coefficient)]} of the total potential of each channel l <= lmax: semilocal + local."""
    e = gto.basis.load_ecp(name, sym)
    terms = {}
    for l, tl in e[1]:
        terms[l] = [(k - 2, a, c) for k, t in enumerate(tl) for a, c in t]
    out = {}
    for l in sorted(k for k in terms if k >= 0):
        acc = {}
        for p, a, c in terms[l] + terms.get(-1, []):
            acc[(p, round(a, 10))] = acc.get((p, round(a, 10)), 0.0) + c
        out[l] = [(p, a, c) for (p, a), c in acc.items() if abs(c) > 1e-10]
    return out, terms.get(-1, [])


def projector_exponents(U, n, ratio=3.0):
    """n exponents: geometric, centred on the range of the potential's own exponents."""
    a = np.array([t[1] for t in U])
    mid = np.sqrt(a.min() * a.max())
    return mid * ratio ** (np.arange(n) - (n - 1) / 2.0)


def separable(molA_pair, coordB, sym_b, n):
    """(nao, nao) separable ECP of B (at coordB, bohr) in the AO basis of molA_pair."""
    U, _ = channels(sym_b)
    V = np.zeros((molA_pair.nao, molA_pair.nao))
    for l, Ul in U.items():
        assert all(p == 0 for p, _, _ in Ul), "only r^0 terms handled"
        gam = projector_exponents(Ul, n)
        # images U_l g_k = sum_t c_t r^l exp(-(a_t + gamma_k) r^2): primitive shells on a ghost centre
        exps = np.array([[a + g for _, a, _ in Ul] for g in gam])                       # (n, nterm)
        basis = [[l, [float(x), 1.0]] for x in exps.ravel()]
        ghost = gto.M(atom=[("ghost-H", tuple(coordB))], basis={"ghost-H": basis}, unit="Bohr", verbose=0, spin=0)
        S = gto.intor_cross("int1e_ovlp", molA_pair, ghost).reshape(molA_pair.nao, n, len(Ul), 2 * l + 1)
        norm = np.array([[gto.gto_norm(l, x) for x in row] for row in exps])            # PySCF shells are normalized
        c = np.array([t[2] for t in Ul])
        Q = np.einsum("uktm,kt,t->ukm", S, 1.0 / norm, c)                               # <mu | U_l g_k Y_lm>
        M = np.array([[sum(ct * 0.5 * Gam(l + 1.5) / (g1 + g2 + at) ** (l + 1.5) for _, at, ct in Ul) for g2 in gam] for g1 in gam])
        Mi = np.linalg.pinv(M, rcond=1e-10)
        V += np.einsum("ukm,kj,vjm->uv", Q, Mi, Q)
    return V


if __name__ == "__main__":
    sd_, fd_ = sys.argv[1:3]
    cfg = json.load(open(f"{sd_}/species.json"))["config"]
    fits = json.load(open(f"{fd_}/shells.json"))["species"]
    for spec in sys.argv[3:]:
        pr, R = spec.split(":")
        sa, sb = pr.split("-")
        R = float(R)
        A, B = pt.load_side(sd_, fd_, fits, sa), pt.load_side(sd_, fd_, fits, sb)
        atoms = [(sa, (0.0, 0.0, 0.0)), (sb, (0.0, 0.0, R))]
        mol = hy.make_mol(atoms, {0, 1}, A["q"] + B["q"], cfg)
        molb = hy.make_mol(atoms, {1}, B["q"], cfg)
        Vex = hy.scf.hf.get_hcore(molb) - molb.intor("int1e_kin") - molb.intor("int1e_nuc")     # ECP of B alone, pair basis
        sl = mol.aoslice_by_atom()[:, 2:]
        na = sl[0, 1]
        Phi = np.zeros((mol.nao, A["sp"]["C_occ"].shape[1] + A["sp"]["targets"].shape[1]))
        Phi[:na] = np.concatenate([A["sp"]["C_occ"], A["sp"]["targets"]], axis=1)
        no, nc = A["sp"]["C_occ"].shape[1], int(A["sp"]["ncore"])
        Bm, Kon = A["sp"]["Bm"], A["sp"]["Pi_inv"]
        ve = Phi.T @ Vex @ Phi
        drive = lambda v: Bm.T @ (4.0 * v[no:, nc:no]).ravel()
        de = drive(ve)
        m = lambda d: float(d @ np.linalg.solve(Kon, d))
        print(f"\nECP of {sb} between the functions of {sa} at {R:.2f} A: occupied block max {np.abs(ve[:no, :no]).max():.4f} Hartree, "
              f"drive worth {0.5 * m(de) * KJ:.2f} kJ/mol on the free ion; frozen energy 2 tr[V]_occ = {2 * np.trace(ve[:no, :no]) * KJ:.2f} kJ/mol")
        # resolution through B's own site functions (the form that failed before)
        PhiB = np.zeros((mol.nao, B["sp"]["C_occ"].shape[1] + B["sp"]["targets"].shape[1]))
        PhiB[na:] = np.concatenate([B["sp"]["C_occ"], B["sp"]["targets"]], axis=1)
        Sab = Phi.T @ mol.intor("int1e_ovlp") @ PhiB
        vr = Sab @ (PhiB.T @ Vex @ PhiB) @ Sab.T
        rows = [("through B's site functions", vr)]
        for n in (2, 3, 4, 5, 6):
            rows.append((f"separable, {n} projectors per l", Phi.T @ separable(mol, mol.atom_coord(1), sb, n) @ Phi))
        for tag, v in rows:
            dd = drive(v) - de
            print(f"   {tag:34s} drive error / ECP drive {np.sqrt(m(dd) / m(de)):.3f}   occupied block max error {np.abs(v[:no, :no] - ve[:no, :no]).max():.5f}   "
                  f"frozen-energy error {2 * np.trace((v - ve)[:no, :no]) * KJ:+.2f} kJ/mol   all site functions max error {np.abs(v - ve).max():.5f}")
