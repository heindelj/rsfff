"""Exact pieces of the frozen energy of a cluster of closed-shell fragments, and the level-4 drive, from monomer files.

No SCF: the fragments' occupied orbitals come from the species files of the monomer stage
(``scripts/hierarchy/species.py``: ``<species_dir>/<set>/<symbol>.npz`` and ``species.json``), the cluster needs two
Fock builds and a few exchange / exchange-correlation builds. With D_sum = sum_A D_A (the free fragments' densities),
D_0 = 2 C sigma^-1 C^T (the frozen, antisymmetrized state) and dD = D_0 - D_sum, in the partition the closed-form model
uses (a fragment's semilocal potential acts only on its own orbitals)::

    E_frz - sum E_A = es + ecp + x + orthjk + jk2 + s_xc
    es      Coulomb interaction of the frozen densities and nuclei
    ecp     sum_{A != B} tr[D_A V_ecp(B)]: the neighbours' ECPs on the frozen densities (0 without ECPs)
    x       exact (range-separated) exchange between the fragments
    orthjk  2 tr[(sigma^-1 - 1) W_O]: first-order energy of dD in the neighbours' Coulomb, exchange, ECP and kinetic terms
    jk2     Coulomb + exchange of dD with itself
    s_xc    everything semilocal: xc_nadd + dvx + xc2

All energies are in kJ/mol. :func:`split` does one set of sites; :func:`frame_record` does a cluster and every pair of
it at the cluster's coordinates (the pair values are training targets of their own, and ``mb_<piece>`` = cluster - sum of
pairs is the strictly many-body part), and returns the level-4 drive of the cluster and of the pairs from the same Fock
builds in the format of ``scripts/hierarchy/cluster_targets.py --drive-only``. :func:`write_record` / :func:`read_record`
keep one ``<name>.json`` (scalars) and ``<name>.npz`` (drive targets) per frame.

One fragment per atom for now (the monomer files are those of atomic ions and noble gases).

Backend: the molecule comes from :func:`rsfff.qcgen.backend.make_mol` (def2 ECPs by basis name); the mean-field object is
plain pyscf on the CPU whatever the backend, because the pieces call ``nr_rks``, ``get_k(omega=...)`` and the ECP
integrals directly and that path has not been checked against gpu4pyscf.
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np

from .backend import make_mol

KJ = 2625.499639
PIECES = ("frozen", "es", "ecp", "x", "orthjk", "jk2", "s_xc", "xc_nadd", "dvx", "xc2", "j2", "k2", "grid")

__all__ = ["KJ", "PIECES", "load_method", "load_species", "split", "frame_record", "write_record", "read_record"]


# ---------------------------------------------------------------------------
# monomer files
# ---------------------------------------------------------------------------
def load_method(species_dir) -> dict:
    """The method block of the monomer stage (xc, basis, grid_level, nlc, ...): ``species.json`` -> config.method."""
    return json.loads((Path(species_dir) / "species.json").read_text())["config"]["method"]


def load_species(species_dir, symbol, set_name="m22i") -> dict:
    z = np.load(Path(species_dir) / set_name / f"{symbol}.npz")
    return dict(sym=symbol, q=int(z["charge"]), C=z["C_occ"], E=float(z["energy"]), T=z["targets"], Bm=z["Bm"],
                ncore=int(z["ncore"]), Pi_inv=z["Pi_inv"], labels=[str(l) for l in z["mode_label"]])


# ---------------------------------------------------------------------------
# one molecule: Fock builds and the pieces of the functional
# ---------------------------------------------------------------------------
class _Engine:
    def __init__(self, symbols, coords_ang, charge, method):
        from pyscf import dft

        self.mol = make_mol(symbols, coords_ang, charge=charge, basis=method["basis"], ecp="auto" if method.get("ecp") else None)
        self.mol.max_memory = method.get("max_memory", 6000)
        mf = dft.RKS(self.mol)
        mf.xc = method["xc"]
        mf.grids.level = method.get("grid_level", 4)
        if not method.get("nlc", False):
            mf.nlc = 0
        self.mf = mf
        self.S, self.h = mf.get_ovlp(), mf.get_hcore()
        self.omega, self.alpha, self.hyb = mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=0)
        mf.grids.build()

    def fock(self, D):
        veff = self.mf.get_veff(self.mol, D)
        return self.h + veff, float(self.mf.energy_tot(D, self.h, veff))

    def j(self, D):
        return np.asarray(self.mf.get_j(self.mol, D, hermi=1))

    def kx(self, dms):
        """The functional's exact-exchange operator (short-range fraction + long-range part) of a stack of densities."""
        dms = np.asarray(dms)
        vk = np.zeros_like(dms)
        if abs(self.hyb) > 1e-12:
            vk += self.hyb * np.asarray(self.mf.get_k(self.mol, dms, hermi=1)).reshape(dms.shape)
        if abs(self.omega) > 1e-12 and abs(self.alpha - self.hyb) > 1e-12:
            vk += (self.alpha - self.hyb) * np.asarray(self.mf.get_k(self.mol, dms, hermi=1, omega=self.omega)).reshape(dms.shape)
        return vk

    def xc(self, D):
        """(Exc, vxc) of the semilocal part on the molecule's grid."""
        _, exc, vxc = self.mf._numint.nr_rks(self.mol, self.mf.grids, self.mf.xc, D)
        return float(exc), np.asarray(vxc)


_MONO_XC: dict = {}


def _mono_exc(X, method):
    """Semilocal Exc of the free fragment on its own grid (what its stored energy contains)."""
    key = (X["sym"], method["xc"], method["basis"], method.get("grid_level", 4))
    if key not in _MONO_XC:
        eng = _Engine([X["sym"]], [(0.0, 0.0, 0.0)], X["q"], method)
        _MONO_XC[key] = eng.xc(2 * X["C"] @ X["C"].T)[0]
    return _MONO_XC[key]


def _ecp_cross(mol, DA):
    if not mol.has_ecp():
        return 0.0
    full, tot = mol._ecpbas.copy(), 0.0
    for b in sorted(set(full[:, 0])):
        m = mol.copy()
        m._ecpbas = full[full[:, 0] == b]
        V = m.intor("ECPscalar")
        tot += sum(float(np.sum(D * V)) for a, D in enumerate(DA) if a != b)
    return tot


def _drive(eng, sides, sl, C0, F0):
    """d = P^T g: the gradient of the frozen state along the valence -> target rotations, in the collective modes."""
    S, nao = eng.S, eng.mol.nao
    tar, occ_frag, occ_val, t_frag = [], [], [], []
    for k, X in enumerate(sides):
        Tk = np.zeros((nao, X["T"].shape[1]))
        Tk[sl[k, 0]:sl[k, 1]] = X["T"]
        tar.append(Tk)
        nocc = X["C"].shape[1]
        occ_frag += [k] * nocc
        occ_val += [False] * X["ncore"] + [True] * (nocc - X["ncore"])
        t_frag += [k] * Tk.shape[1]
    occ_frag, occ_val, t_frag = np.array(occ_frag), np.array(occ_val), np.array(t_frag)
    Tall = np.concatenate(tar, axis=1)
    mask = (t_frag[:, None] == occ_frag[None, :]) & occ_val[None, :]
    sinv = np.linalg.inv(C0.T @ S @ C0)
    FCs = F0 @ C0 @ sinv
    g = (Tall.T @ (4.0 * (FCs - S @ (C0 @ sinv @ C0.T) @ FCs)))[mask]
    rf = t_frag[np.nonzero(mask)[0]]
    off = np.concatenate([[0], np.cumsum([X["Bm"].shape[1] for X in sides])])
    Pm = np.zeros((int(mask.sum()), off[-1]))
    for k, X in enumerate(sides):
        Pm[rf == k, off[k]:off[k + 1]] = X["Bm"]
    return Pm.T @ g, off


def split(method, sides, coords_ang, with_drive=False):
    """The pieces (kJ/mol) of one set of sites; with ``with_drive`` also ``(d, off)`` (atomic units)."""
    eng = _Engine([X["sym"] for X in sides], coords_ang, sum(X["q"] for X in sides), method)
    mol = eng.mol
    sl = mol.aoslice_by_atom()[:, 2:]
    cols = []
    for k, X in enumerate(sides):
        C = np.zeros((mol.nao, X["C"].shape[1]))
        C[sl[k, 0]:sl[k, 1]] = X["C"]
        cols.append(C)
    DA = np.array([2 * C @ C.T for C in cols])
    C0 = np.concatenate(cols, axis=1)
    Dsum = DA.sum(0)
    sinv = np.linalg.inv(C0.T @ eng.S @ C0)
    D0 = 2 * C0 @ sinv @ C0.T
    dD = D0 - Dsum
    Fs, Es = eng.fock(Dsum)
    F0, E0 = eng.fock(D0)
    exc_s, v_s = eng.xc(Dsum)
    exc_0, _ = eng.xc(D0)
    xca = [eng.xc(D) for D in DA]
    KA = eng.kx(DA)
    eA = sum(X["E"] for X in sides)
    x = -0.25 * (np.sum(Dsum * KA.sum(0)) - sum(np.sum(D * K) for D, K in zip(DA, KA)))
    xc_nadd = exc_s - sum(a[0] for a in xca)
    grid = sum(a[0] for a in xca) - sum(_mono_exc(X, method) for X in sides)
    ecp = _ecp_cross(mol, DA)
    second = E0 - Es - np.sum(dD * Fs)
    j2 = 0.5 * np.sum(dD * eng.j(dD))
    k2 = -0.25 * np.sum(dD * eng.kx(dD[None])[0])
    Mo = sinv - np.eye(len(sinv))
    dvx = 2.0 * np.sum(Mo * (C0.T @ np.concatenate([(v_s - a[1]) @ C for a, C in zip(xca, cols)], axis=1)))
    xc2 = second - j2 - k2
    out = dict(frozen=E0 - eA, es=Es - eA - x - xc_nadd - grid - ecp, ecp=ecp, x=x, orthjk=np.sum(dD * Fs) - dvx, jk2=j2 + k2,
               s_xc=xc_nadd + dvx + xc2, xc_nadd=xc_nadd, dvx=dvx, xc2=xc2, j2=j2, k2=k2, grid=grid,
               xc_tot=exc_0 - sum(a[0] for a in xca))
    out = {k: float(v) * KJ for k, v in out.items()}
    return (out, _drive(eng, sides, sl, C0, F0)) if with_drive else out


# ---------------------------------------------------------------------------
# one frame: the cluster and its pairs
# ---------------------------------------------------------------------------
def frame_record(species_dir, symbols, coords_ang, drive=True, pairs=True, set_name="m22i", method=None, species=None):
    """``(summary, arrays)`` of one frame.

    summary (JSON-able): symbols, coords, n, the cluster's pieces, ``mb_<piece>`` and ``pairs`` (a list of
    ``{i, j, <pieces>}``) when ``pairs``, the method and the wall time. arrays: with ``drive``, the fields of
    ``cluster_targets.py --drive-only`` (symbols, coords, off, K_on, d, d_pair, d_pairsum, d_mb, frozen (Hartree),
    has_stiffness, labels); ``d_pair`` / ``d_mb`` need ``pairs``.
    """
    import scipy.linalg as sla

    t0 = time.time()
    method = dict(method or load_method(species_dir))
    species = species if species is not None else {}
    for s in set(symbols):
        if s not in species:
            species[s] = load_species(species_dir, s, set_name)
    sides = [species[s] for s in symbols]
    coords = np.asarray(coords_ang, float).reshape(-1, 3)
    n = len(sides)
    c = split(method, sides, coords, with_drive=drive)
    c, (d, off) = c if drive else (c, (None, None))
    summary = dict(symbols=list(symbols), coords=coords.tolist(), n=n, **c)
    arrays = {}
    if drive:
        arrays = dict(symbols=np.array(symbols), coords=coords, off=off, K_on=sla.block_diag(*[X["Pi_inv"] for X in sides]), d=d,
                      frozen=c["frozen"] / KJ, has_stiffness=False, labels=np.array([l for X in sides for l in X["labels"]]))
    if pairs and n > 2:
        ps, plist = {k: 0.0 for k in c}, []
        if drive:
            d_pair, d_sum = np.zeros((n, n, int(np.diff(off).max()))), np.zeros(off[-1])
        for u, v in itertools.combinations(range(n), 2):
            p = split(method, [sides[u], sides[v]], coords[[u, v]], with_drive=drive)
            if drive:
                p, (dp, po) = p
                for (a, b), lo in (((u, v), slice(po[0], po[1])), ((v, u), slice(po[1], po[2]))):
                    d_pair[a, b, :lo.stop - lo.start] = dp[lo]
                    d_sum[off[a]:off[a + 1]] += dp[lo]
            plist.append(dict(i=u, j=v, **p))
            for k in ps:
                ps[k] += p[k]
        summary.update({f"mb_{k}": c[k] - ps[k] for k in c}, pairs=plist)
        if drive:
            arrays.update(d_pair=d_pair, d_pairsum=d_sum, d_mb=d - d_sum)
    elif drive and n == 2:
        nmax = int(np.diff(off).max())
        d_pair = np.zeros((2, 2, nmax))
        d_pair[0, 1, :off[1]], d_pair[1, 0, :off[2] - off[1]] = d[:off[1]], d[off[1]:]
        arrays.update(d_pair=d_pair, d_pairsum=d.copy(), d_mb=np.zeros_like(d))
    summary.update(method={k: method[k] for k in ("xc", "basis", "grid_level", "nlc") if k in method}, set=set_name,
                   seconds=round(time.time() - t0, 1))
    return summary, arrays


def write_record(folder, name, summary, arrays=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps(dict(name=name, **summary), indent=1))
    if arrays:
        np.savez_compressed(folder / f"{name}.npz", **arrays)


def read_record(folder, name):
    folder = Path(folder)
    summary = json.loads((folder / f"{name}.json").read_text())
    npz = folder / f"{name}.npz"
    return summary, (dict(np.load(npz, allow_pickle=False)) if npz.exists() else {})
