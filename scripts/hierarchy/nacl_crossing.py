"""NaCl from the closed-shell (ionic) to the open-shell (radical) diabat, Hartree-Fock level.

Diabats = antisymmetrized products of free fragments in a given charge and spin state:
    I   Na+ (closed)  Cl- (closed)                       one closed-shell determinant
    C   Na (3s)       Cl (3p_z hole), spins opposite     two determinants C1, C2 (spin flip); singlet = C1 + C2
    T   the same with parallel spins                     one determinant
Frozen (level F) and polarized (level 1: each fragment's orbitals relaxed in its own virtual space, per spin).
Non-orthogonal CI in {I, C1, C2} gives the two singlet adiabats and the coupling. Reference: state-averaged
CASSCF(2,2) in the full basis.
"""
import sys

import numpy as np
import scipy.linalg as sla
from pyscf import gto, mcscf, scf

import radicals as rd

BASIS = "def2-tzvpd"
EV = 27.211386
ANG = 1.8897261246257702


def atom(sym, charge, spin, irrep_nelec=None):
    """Atom in C2v symmetry so that every orbital is sigma (A1), pi_x (B1), pi_y (B2) or delta (A1, A2).
    Radicals are unrestricted, so that the frozen radical fragments already carry their spin polarization."""
    mol = gto.M(atom=f"{sym} 0 0 0", basis=BASIS, charge=charge, spin=spin, verbose=0, symmetry="C2v")
    mf = scf.UHF(mol) if spin else scf.RHF(mol)
    mf.conv_tol = 1e-11
    if irrep_nelec:
        mf.irrep_nelec = irrep_nelec
    mf.kernel()
    assert mf.converged
    if spin:
        mf.orb = [(mf.mo_coeff[s], mf.mo_occ[s] > 0, np.asarray(scf.hf_symm.get_orbsym(mol, mf.mo_coeff[s]))) for s in range(2)]
    else:
        mf.orb = [(mf.mo_coeff, mf.mo_occ > 0, np.asarray(scf.hf_symm.get_orbsym(mol, mf.mo_coeff)))] * 2
    return mol, mf


def fragments(log):
    fr = {}
    fr["Na+"] = atom("Na", 1, 0)
    fr["Cl-"] = atom("Cl", -1, 0)
    fr["Na"] = atom("Na", 0, 1, {"A1": (4, 3), "B1": (1, 1), "B2": (1, 1)})          # 3s is A1
    fr["Cl"] = atom("Cl", 0, 1, {"A1": (5, 4), "B1": (2, 2), "B2": (2, 2)})          # hole in 3p_z (A1)
    mol, mf = fr["Cl"]
    Sa = mol.intor("int1e_ovlp")
    dspin = sum(C[:, o] @ C[:, o].T * sg for (C, o, _), sg in zip(mf.orb, (1, -1)))
    pz = [i for i, s_ in enumerate(mol.ao_labels()) if "pz" in s_]
    wpz = np.trace((dspin @ Sa)[np.ix_(pz, pz)])
    E = {k: v[1].e_tot for k, v in fr.items()}
    gap = E["Na+"] + E["Cl-"] - E["Na"] - E["Cl"]
    log(f"free fragments (UHF/RHF, {BASIS}): Na+ {E['Na+']:.6f}  Na {E['Na']:.6f}  Cl- {E['Cl-']:.6f}  Cl {E['Cl']:.6f}")
    log(f"  IP(Na) {(E['Na+'] - E['Na']) * EV:.3f} eV   EA(Cl) {(E['Cl'] - E['Cl-']) * EV:.3f} eV   "
        f"ionic - radical asymptote IP - EA = {gap * EV:.3f} eV   point-charge crossing 1/(IP - EA) = {1 / gap / ANG:.2f} A")
    log(f"  Cl atom: spin population in p_z functions {wpz:.3f}")
    return fr, E, gap


def build(R, fr):
    mol = gto.M(atom=[["Cl", (0, 0, 0)], ["Na", (0, 0, R)]], basis=BASIS, unit="Angstrom", verbose=0)
    ncl = fr["Cl-"][0].nao

    def emb(M, which):
        out = np.zeros((mol.nao, M.shape[1]))
        if which == "Cl":
            out[:ncl] = M
        else:
            out[ncl:] = M
        return out
    return mol, emb


def diabat(fr, emb, kind):
    """Occupied orbitals and fragment-blocked targets (own virtual space, per spin, same C2v irrep) of a diabat."""
    def parts(key, spin_up):
        C, occ, sym = fr[key][1].orb[0 if spin_up else 1]
        return (C[:, occ], sym[occ]), (C[:, ~occ], sym[~occ])
    if kind == "I":
        sel = [(parts("Cl-", True), parts("Na+", True))] * 2
    elif kind == "C1":                                                        # Cl up (3p_z alpha), Na down
        sel = [(parts("Cl", True), parts("Na", False)), (parts("Cl", False), parts("Na", True))]
    elif kind == "T":                                                         # both up
        sel = [(parts("Cl", True), parts("Na", True)), (parts("Cl", False), parts("Na", False))]
    C0, T, mask = [], [], []
    for s in range(2):
        (clo, clv), (nao_, nav) = sel[s]
        C0.append(np.column_stack([emb(clo[0], "Cl"), emb(nao_[0], "Na")]))
        T.append(np.column_stack([emb(clv[0], "Cl"), emb(nav[0], "Na")]))
        so, st = np.concatenate([clo[1], nao_[1]]), np.concatenate([clv[1], nav[1]])
        fo = np.array([0] * clo[0].shape[1] + [1] * nao_[0].shape[1])
        ft = np.array([0] * clv[0].shape[1] + [1] * nav[0].shape[1])
        mask.append((ft[:, None] == fo[None, :]) & (st[:, None] == so[None, :]))
    return C0, T, mask


def two_state(H, O):
    """Singlet block of the non-orthogonal CI in {I, C1, C2}."""
    # spin-adapt: C+ = C1 + C2, C- = C1 - C2; the one that couples to I is the singlet
    U = np.array([[1, 0, 0], [0, 1, 1], [0, 1, -1]], float).T
    Ht, Ot = U.T @ H @ U, U.T @ O @ U
    s = 1 if abs(Ht[0, 1]) >= abs(Ht[0, 2]) else 2
    t = 3 - s
    idx = [0, s]
    Hs, Os = Ht[np.ix_(idx, idx)], Ot[np.ix_(idx, idx)]
    n = np.sqrt(np.diag(Os))
    Hs, Os = Hs / np.outer(n, n), Os / np.outer(n, n)
    w = sla.eigh(Hs, Os, eigvals_only=True)
    V = (Hs[0, 1] - Os[0, 1] * (Hs[0, 0] + Hs[1, 1]) / 2) / (1 - Os[0, 1] ** 2)
    ET = Ht[t, t] / Ot[t, t]
    leak = abs(Ht[0, t]) / max(abs(Ht[0, s]), 1e-300)
    return dict(HII=Hs[0, 0], HCC=Hs[1, 1], HIC=Hs[0, 1], SIC=Os[0, 1], V=V, E1=w[0], E2=w[1], ET=ET, leak=leak)


def references(R, bs_guess):
    """Full-basis references: RHF, broken-symmetry UHF started from the radical determinant, and the
    state-specific ground-state CASSCF(2,2) with the sigma pair (Cl 3p_z, Na 3s) active."""
    mol = gto.M(atom=[["Cl", (0, 0, 0)], ["Na", (0, 0, R)]], basis=BASIS, unit="Angstrom", verbose=0, symmetry="C2v")
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-10
    mf.kernel()
    orbsym = np.asarray(scf.hf_symm.get_orbsym(mol, mf.mo_coeff))
    nocc = mol.nelectron // 2
    a1 = np.nonzero(orbsym == 0)[0]
    homo_s, lumo_s = a1[a1 < nocc][-1], a1[a1 >= nocc][0]
    mc = mcscf.CASSCF(mf, 2, 2)
    mc.fcisolver.wfnsym = "A1"
    mc.fix_spin_(ss=0)
    mc.conv_tol = 1e-9
    mc.kernel(mc.sort_mo([homo_s + 1, lumo_s + 1]))
    Sd = mf.get_ovlp()
    na_ao = [i for i, s_ in enumerate(mol.ao_labels()) if s_.startswith("1 Na")]
    act = mc.mo_coeff[:, mc.ncore:mc.ncore + 2]
    w_na = [float(act[na_ao, k] @ (Sd @ act[:, k])[na_ao]) for k in range(2)]
    molu = gto.M(atom=[["Cl", (0, 0, 0)], ["Na", (0, 0, R)]], basis=BASIS, unit="Angstrom", verbose=0)
    uhf = scf.UHF(molu)
    uhf.conv_tol = 1e-10
    uhf.max_cycle = 200
    S = uhf.get_ovlp()
    dm = [C @ np.linalg.inv(C.T @ S @ C) @ C.T for C in bs_guess]
    uhf.kernel(dm0=np.array(dm))
    return mf.e_tot, (uhf.e_tot if uhf.converged else np.nan), mc.e_tot, mc.converged, max(w_na)


def run(Rs, log):
    fr, E, gap = fragments(log)
    e_ion = E["Na+"] + E["Cl-"]
    f = lambda e: (e - e_ion) * EV
    log("\nenergies in eV relative to Na+ + Cl-.  I: ionic diabat, C: radical-pair singlet, T: triplet; "
        "frz = frozen free fragments, pol = each fragment relaxed in its own virtual space")
    log("  R(A) |  I_frz   C_frz   T_frz  V_frz(meV) |  I_pol   C_pol   T_pol |  C - I   V(meV)    S_IC |"
        "  E1(NOCI) E2(NOCI) |    RHF  UHF(BS)  CAS(2,2) | E1(NOCI) - CAS (meV)  Na weight of the 2nd active orbital")
    rows = []
    for R in Rs:
        mol, emb = build(R, fr)
        eng = rd.UEngine(mol)
        res = {}
        for level in ("frz", "pol"):
            dets, Edet = {}, {}
            for kind in ("I", "C1", "T"):
                C0, T, mask = diabat(fr, emb, kind)
                sp = rd.USpace(eng, C0, T, mask)
                if level == "frz":
                    Edet[kind], C = sp.energy_gradient()[0], C0
                else:
                    Edet[kind], _, C, gm = sp.minimize()
                dets[kind] = C
            dets["C2"] = [dets["C1"][1], dets["C1"][0]]
            H, O = rd.noci_matrices(eng, [dets["I"], dets["C1"], dets["C2"]])
            ts = two_state(H, O)
            ts.update(Tdet=Edet["T"], BS=Edet["C1"], dets=dets)
            res[level] = ts
        fz, pl = res["frz"], res["pol"]
        erhf, euhf, ecas, conv, wna = references(R, pl["dets"]["C1"])
        rows.append(dict(R=R, frz={k: v for k, v in fz.items() if k != "dets"},
                         pol={k: v for k, v in pl.items() if k != "dets"}, rhf=erhf, uhf=euhf, cas=ecas, cas_na_weight=wna))
        log(f"  {R:4.1f} | {f(fz['HII']):7.3f} {f(fz['HCC']):7.3f} {f(fz['ET']):7.3f} {fz['V'] * EV * 1e3:9.1f}  | "
            f"{f(pl['HII']):7.3f} {f(pl['HCC']):7.3f} {f(pl['Tdet']):7.3f} | {(pl['HCC'] - pl['HII']) * EV:7.3f} "
            f"{pl['V'] * EV * 1e3:8.1f} {pl['SIC']:7.4f} | {f(pl['E1']):8.3f} {f(pl['E2']):8.3f} | {f(erhf):7.3f} "
            f"{f(euhf):7.3f} {f(ecas):8.3f}  | {(pl['E1'] - ecas) * EV * 1e3:10.1f}  {wna:10.2f}"
            f"{'' if conv else ' (CAS not converged)'}{'' if pl['leak'] < 1e-6 else ' leak %.1e' % pl['leak']}")
    return rows, gap, e_ion


if __name__ == "__main__":
    out = open("runs/nacl_crossing.log", "w")

    def log(msg):
        print(msg, flush=True)
        print(msg, file=out, flush=True)
    Rs = [float(x) for x in sys.argv[1:]] or [2.4, 3.0, 4.0, 5.0, 5.5, 6.0, 6.5, 7.0, 8.0, 10.0]
    rows, gap, e_ion = run(Rs, log)
    import json
    json.dump(dict(rows=rows, gap=gap, e_ion=e_ion), open('runs/nacl_crossing.json', 'w'), indent=1, default=float)
