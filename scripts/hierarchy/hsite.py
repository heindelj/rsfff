"""Site functions of the hydrogen atom (1s and natural response shells) for the H2+ and H2 studies."""
import numpy as np
from pyscf import gto

import hierarchy as hy

ANG = hy.ANG


def h_site_functions(basis, radial, probes=("dipole", "quadrupole", "breathing"), extra_probes=(), extra_radial=None):
    """Free H atom in `basis`: returns (1s, response functions, labels, atom mol). One electron, so exact."""
    cfg = hy.deep_update(hy.DEFAULTS, {"method": {"basis": basis}, "site": {
        "radial": {"default": radial}, "extra_probes": list(extra_probes), "extra_radial": {"default": extra_radial or {}}}})
    probes = tuple(probes) + tuple(extra_probes)
    mol = gto.M(atom="H 0 0 0", basis=basis, spin=1, verbose=0)
    S, h = mol.intor("int1e_ovlp"), mol.intor("int1e_kin") + mol.intor("int1e_nuc")
    w, v = np.linalg.eigh(S)
    X = v / np.sqrt(w)
    e, c = np.linalg.eigh(X.T @ h @ X)
    C = X @ c
    c0, Cvir = C[:, :1], C[:, 1:]

    class Fr:
        pass
    fr = Fr()
    fr.mol, fr.C_val = mol, c0
    eng = Fr()
    eng.mol, eng.cfg, eng.S = mol, cfg, S
    ops, labels = hy.probe_operators(eng, list(probes), "hirshfeld")
    fr.gen_labels = labels
    K = np.diag(e[1:] - e[0])                                   # one electron: uncoupled response is exact
    G = np.array([(Cvir.T @ o @ c0).ravel() for o in ops]).T
    raw, rlabels = hy.natural_response(fr, eng, cfg, K, G, Cvir, lambda *_: None)
    Xr = raw - c0 @ (c0.T @ S @ raw)
    o = Xr.T @ S @ Xr
    wv, vv = np.linalg.eigh(o)
    Xr = Xr @ (vv / np.sqrt(wv)) @ vv.T
    return c0[:, 0], Xr, rlabels, mol, e[0]


def dimer(R_ang, basis, c1s, Xr, nelec):
    """Two H nuclei on z; site vectors a, b, X_A, X_B in the dimer AO basis."""
    mol = gto.M(atom=[["H", (0, 0, 0)], ["H", (0, 0, R_ang)]], basis=basis, unit="Angstrom",
                charge=2 - nelec, spin=nelec % 2, verbose=0)
    n = len(c1s)
    z = np.zeros(n)
    a, b = np.concatenate([c1s, z]), np.concatenate([z, c1s])
    XA = np.concatenate([Xr, np.zeros_like(Xr)])
    XB = np.concatenate([np.zeros_like(Xr), Xr])
    return mol, a, b, XA, XB
