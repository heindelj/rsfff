"""Can the ions' site functions carry the radical diabat?

(1) Asymptote: the neutral atoms built from the ions' orbitals. Cl = Cl- orbitals with one beta 3p removed,
    Na = Na+ orbitals plus the valence virtual (3s); relaxed only in the ion's site space (response functions,
    and the hole). Error against the free UHF atom = what the radical diabat loses in the ion-derived site basis.
(2) Coupling: the frontier element of the closed-shell generator (g / 4 for the 3p_z -> valence-virtual
    rotation) against the diabatic coupling V of the non-orthogonal CI; for a closed-shell / open-shell-singlet
    pair V = sqrt(2) W.
"""
import json
import sys

import numpy as np
from pyscf import gto, scf

import hierarchy as hy
import radicals as rd

EV = 27.211386
BASIS = "def2-tzvpd"
REG = ["dipole", "quadrupole", "breathing"]
INT = REG + ["coulomb", "ifield", "igradient"]


def ion_fragment(sym, charge, radial, probes):
    cfg = hy.deep_update(hy.DEFAULTS, {"method": {"basis": BASIS}, "site": {"probes": probes, "radial": {"default": radial}},
                                       "modes": {"probes": REG}})
    return hy.prepare_fragment(0, {"atoms": [0], "charge": charge}, [(sym, (0.0, 0.0, 0.0))], cfg, lambda *_: None)


def atom_in_ion_space(fr, kind, valence_only=True):
    eng = rd.UEngine(fr.mol)
    resp = fr.T[:, [k == "resp" for k in fr.tkind]]
    vv = fr.T[:, [k == "vv" for k in fr.tkind]]
    occ = fr.C_occ
    nfro = fr.ncore if valence_only else 0
    if kind == "Cl":                                    # remove one beta 3p electron
        Ca, Cb, hole = occ, occ[:, :-1], occ[:, -1:]
        Ta, Tb = resp, np.column_stack([resp, hole])
    else:                                               # add the 3s (valence virtual) alpha electron
        Ca, Cb = np.column_stack([occ, vv]), occ
        Ta, Tb = resp, np.column_stack([resp, vv])
    masks = []
    for C, T in ((Ca, Ta), (Cb, Tb)):
        m = np.ones((T.shape[1], C.shape[1]), bool)
        m[:, :nfro] = False
        masks.append(m)
    sp = rd.USpace(eng, (Ca, Cb), (Ta, Tb), masks)
    e0 = sp.energy_gradient()[0]
    e1, _, _, gm = sp.minimize()
    return e0, e1


def uhf_atom(sym):
    mol = gto.M(atom=f"{sym} 0 0 0", basis=BASIS, spin=1, verbose=0, symmetry="C2v")
    mf = scf.UHF(mol)
    mf.conv_tol = 1e-11
    mf.irrep_nelec = {"A1": (5, 4), "B1": (2, 2), "B2": (2, 2)} if sym == "Cl" else {"A1": (4, 3), "B1": (1, 1), "B2": (1, 1)}
    return mf.kernel()


def asymptote(log):
    eref = {"Cl": uhf_atom("Cl"), "Na": uhf_atom("Na")}
    log("radical atoms in the ions' site space: error against the free UHF atom, eV (unrelaxed -> relaxed)")
    for radial, probes, name in (({"s": 1, "p": 1, "d": 1}, REG, "9 functions, multipole probes"),
                                 ({"s": 2, "p": 2, "d": 1}, INT, "13 functions, + interior probes"),
                                 ({"s": 2, "p": 2, "d": 2}, INT, "18 functions, + interior probes")):
        line = f"  {name:34s}"
        tot = 0.0
        for sym, ch in (("Cl", -1), ("Na", 1)):
            fr = ion_fragment(sym, ch, radial, probes)
            e0, e1 = atom_in_ion_space(fr, sym)
            _, e1c = atom_in_ion_space(fr, sym, valence_only=False)
            line += f"  {sym}: {(e0 - eref[sym]) * EV:6.3f} -> {(e1 - eref[sym]) * EV:6.3f} (cores free {(e1c - eref[sym]) * EV:6.3f})"
            tot += (e1 - eref[sym]) * EV
        log(line + f"   sum {tot:6.3f}")


def coupling(log):
    import nacl_crossing as nc
    cl = ion_fragment("Cl", -1, {"s": 1, "p": 1, "d": 1}, REG)
    na = ion_fragment("Na", 1, {"s": 1, "p": 1, "d": 1}, REG)
    fr, E, gap = nc.fragments(lambda *_: None)
    S = cl.eng.S
    pzao = [i for i, s_ in enumerate(cl.mol.ao_labels()) if "pz" in s_]
    Ppz = S[:, pzao] @ np.linalg.inv(S[np.ix_(pzao, pzao)]) @ S[pzao, :]

    def align(Cp):                                   # the degenerate 3p orbitals come in an arbitrary rotation
        w, v = np.linalg.eigh(Cp.T @ Ppz @ Cp)
        return v
    v = align(cl.C_occ[:, 6:9])
    occ_cl = np.column_stack([cl.C_occ[:, :6], cl.C_occ[:, 6:9] @ v])          # 3p_z last
    vv = na.T[:, [k == "vv" for k in na.tkind]]
    log("\ncoupling of the ionic and the radical-pair singlet, meV. W: frontier element g/4 of the 3p_z -> valence-virtual "
        "rotation from the closed-shell generator. B = (H_IC - S_IC H_II) / sqrt(1 - S_IC^2), V = symmetric (Lowdin) coupling")
    log("  R(A)  sqrt(2) W | radical pair in the ions' orbitals: B      V   C-I gap(eV) | free-fragment diabats: B      V   C-I gap(eV)")
    for R in (3.0, 4.0, 5.0, 6.0, 7.0, 8.0):
        cfg = hy.deep_update(hy.DEFAULTS, {
            "system": {"atoms": f"Cl 0 0 0; Na 0 0 {R}"}, "method": {"basis": BASIS},
            "levels": {"level0": False, "level1": False, "level2": False, "dispersion": False},
            "output": {"prefix": "runs/_tmp_coupling", "save_hessian": False, "save_site_matrices": False}})
        cfg["fragment"] = [{"atoms": [0], "charge": -1}, {"atoms": [1], "charge": 1}]
        _, arr, frags = hy.run(cfg, out=open("/dev/null", "w"))
        sel = arr["rot_class"] == 2
        gi = {int(o): g for o, g in zip(arr["rot_occ"][sel], arr["g"][sel])}
        ug = align(frags[0].C_occ[:, 6:9])[:, -1]
        W = abs(sum(ug[k] * gi[6 + k] for k in range(3))) / 4
        mol, emb = nc.build(R, fr)
        eng = rd.UEngine(mol)
        occ = np.column_stack([emb(occ_cl, "Cl"), emb(na.C_occ, "Na")])
        cb = np.column_stack([emb(occ_cl[:, :-1], "Cl"), emb(na.C_occ, "Na"), emb(vv, "Na")])
        out = []
        dets = {k: nc.diabat(fr, emb, k)[0] for k in ("I", "C1")}
        for trio in ([(occ, occ), (occ, cb), (cb, occ)], [dets["I"], dets["C1"], [dets["C1"][1], dets["C1"][0]]]):
            H, O = rd.noci_matrices(eng, trio)
            ts = nc.two_state(H, O)
            out.append((abs(ts["HIC"] - ts["SIC"] * ts["HII"]) / np.sqrt(1 - ts["SIC"] ** 2) * EV * 1e3,
                        abs(ts["V"]) * EV * 1e3, (ts["HCC"] - ts["HII"]) * EV))
        log(f"  {R:4.1f}  {np.sqrt(2) * W * EV * 1e3:9.1f} | {out[0][0]:38.1f} {out[0][1]:6.1f} {out[0][2]:9.3f}   | "
            f"{out[1][0]:23.1f} {out[1][1]:6.1f} {out[1][2]:9.3f}")


if __name__ == "__main__":
    out = open("runs/nacl_site_space.log", "w")

    def log(msg):
        print(msg, flush=True)
        print(msg, file=out, flush=True)
    asymptote(log)
    coupling(log)
