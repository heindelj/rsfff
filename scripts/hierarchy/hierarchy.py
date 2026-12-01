#!/usr/bin/env python3
"""Reference levels of the cmm hierarchy from PySCF, driven by a TOML config.

    python hierarchy.py config.toml [--set section.key=value ...] [--check]

Monomer stage (per fragment): SCF, valence orbitals, response functions, valence virtuals, on-site
stiffness K_ff, inverse mass (A-B)_ff, probes G, collective modes.
Cluster stage (no cluster SCF except level 0): frozen level F, levels 1, 2, 3, 4, zero-point dispersion,
and the matrix elements that serve as targets for the network and for the empirical forms.

Conventions (as in the theory notes): rotations theta_{chi i} add target function chi to valence orbital i,
C(theta) = C0 + T theta, D = 2 C (C^T S C)^-1 C^T, g = dE/dtheta, K = d2E/dtheta2 = 4 (A + B).
Collective modes are written in moment variables m (electron convention: m_dipole = change of <r>), so that
the drive of the dipole mode by a distant charge is the electric field and K_on is the inverse polarizability.
Output arrays are in atomic units. See README.md for the list of arrays.
"""
import argparse
import json
import sys
import time
import tomllib

import numpy as np
import scipy.linalg as sla
from scipy.optimize import minimize
from pyscf import ao2mo, dft, gto, scf
from pyscf.data import radii
from pyscf.lo import iao, orth

KJ = 2625.499639
ANG = 1.8897261246257702
LNAME = "spdfgh"

DEFAULTS = {
    "system": {"atoms": "", "xyz": "", "unit": "angstrom"},
    "method": {"xc": "hf", "basis": "def2-tzvpd", "ecp": "", "density_fit": False, "auxbasis": "",
               "conv_tol": 1e-10, "grid_level": 4, "nlc": False, "max_memory": 6000},
    "site": {
        "response": "natural",          # natural: shells from the probe response; full: all virtuals of the fragment
        "probes": ["dipole", "quadrupole", "breathing"],   # probes that generate the response functions
        "radial": {"default": {"s": 1, "p": 1, "d": 1}},   # response shells per atom: element -> {l: count}
        "extra_probes": [],             # a second group of probes (e.g. the interior ones) that adds shells
        "extra_radial": {"default": {}},  # in the complement of the first: element -> {l: count}
        "valence": "auto",              # auto: outer s and p shell for single atoms, chemical core for molecules;
                                        # outer_sp | chemcore | all        (per-fragment `ncore` overrides)
        "acceptor": "valence_virtual",  # valence_virtual | radical | lumo | none   (per-fragment override allowed)
                                        # radical: the singly occupied orbital of the reduced atom (monatomic cations)
        "nlumo": 1,
        "partition": "hirshfeld",       # hirshfeld | becke   (atoms in a multi-atom fragment)
        "lindep": 1e-6,
    },
    "modes": {"probes": ["charge", "dipole", "quadrupole", "breathing"]},
    "rotations": {"polarization": True, "ct_response": True, "ct_frontier": True},
    "levels": {"kernel": "jk",          # response kernel in K for DFT: jk (Coulomb + exact exchange) | full
               "level0": True, "level1": True, "level2": True, "dispersion": True, "counterpoise": False,
               "vv10": False,           # also evaluate the functional's VV10 energy at the frozen and SCF densities
               "gtol": 1e-7},
    "output": {"prefix": "hierarchy", "save_hessian": True, "save_site_matrices": True},
}


# ----------------------------------------------------------------------------------------------------------
# configuration, molecules, mean field
# ----------------------------------------------------------------------------------------------------------
def deep_update(base, new):
    out = dict(base)
    for k, v in new.items():
        out[k] = deep_update(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def load_config(path, overrides=()):
    with open(path, "rb") as f:
        user = tomllib.load(f)
    cfg = deep_update(DEFAULTS, {k: v for k, v in user.items() if k != "fragment"})
    cfg["fragment"] = user.get("fragment", [])
    for item in overrides:
        key, val = item.split("=", 1)
        sec, name = key.split(".", 1)
        cfg[sec][name] = tomllib.loads(f"x = {val}")["x"]
    return cfg


def read_atoms(cfg):
    s = cfg["system"]
    if s["xyz"]:
        lines = open(s["xyz"]).read().strip().splitlines()[2:]
    else:
        lines = [ln for ln in s["atoms"].replace(";", "\n").splitlines() if ln.strip()]
    scale = 1.0 if s["unit"].lower().startswith("a") else 1.0 / ANG
    atoms = []
    for ln in lines:
        w = ln.split()
        atoms.append((w[0], tuple(float(x) * scale for x in w[1:4])))
    return atoms


def make_mol(atoms, real, charge, cfg):
    """atoms: [(symbol, xyz in Angstrom)]; real: indices that are real atoms, the others are ghosts."""
    m = cfg["method"]
    spec = [((sym if i in real else "ghost-" + sym), xyz) for i, (sym, xyz) in enumerate(atoms)]
    kw = dict(atom=spec, charge=charge, basis=m["basis"], unit="Angstrom", verbose=0, max_memory=m["max_memory"])
    if m["ecp"]:
        kw["ecp"] = {sym: m["ecp"] for i, (sym, _) in enumerate(atoms) if i in real and gto.charge(sym) > 36}
    return gto.M(**kw)


def make_mf(mol, cfg):
    m = cfg["method"]
    if m["xc"].lower() in ("hf", "rhf"):
        mf = scf.RHF(mol)
    else:
        mf = dft.RKS(mol)
        mf.xc = m["xc"]
        mf.grids.level = m["grid_level"]
        if not m["nlc"]:
            mf.nlc = 0
    if m["density_fit"]:
        mf = mf.density_fit(auxbasis=m["auxbasis"] or None)
    mf.conv_tol = m["conv_tol"]
    mf.max_cycle = 200
    return mf


def nlc_energy(mol, cfg, D):
    """VV10 energy of the functional at the density D (not self-consistent): E_xc with minus without it."""
    m = cfg["method"]
    out = []
    for on in (True, False):
        mf = dft.RKS(mol)
        mf.xc = m["xc"]
        mf.grids.level = m["grid_level"]
        if not on:
            mf.nlc = 0
        elif not mf.do_nlc():
            return 0.0
        out.append(float(mf.get_veff(mol, D).exc))
    return out[0] - out[1]


class Engine:
    """Fock builds and response kernels on one molecule (fragment or cluster)."""

    def __init__(self, mol, cfg):
        self.mol, self.cfg = mol, cfg
        self.mf = make_mf(mol, cfg)
        self.S = self.mf.get_ovlp()
        self.h = self.mf.get_hcore()
        self.is_dft = hasattr(self.mf, "xc")
        if self.is_dft:
            self.omega, self.alpha, self.hyb = self.mf._numint.rsh_and_hybrid_coeff(self.mf.xc, spin=0)
            if self.mf.grids.coords is None:
                self.mf.grids.build()
        else:
            self.omega, self.alpha, self.hyb = 0.0, 1.0, 1.0
        self.nbuild = 0

    def fock(self, D):
        veff = self.mf.get_veff(self.mol, D)
        self.nbuild += 1
        return self.h + veff, self.mf.energy_tot(D, self.h, veff)

    def _chunks(self, dms, n=24):
        dms = np.asarray(dms)
        if dms.ndim == 2:
            dms = dms[None]
        for i in range(0, len(dms), n):
            yield dms[i:i + n]

    def j(self, dms):
        out = [np.asarray(self.mf.get_j(self.mol, c, hermi=1)).reshape(c.shape) for c in self._chunks(dms)]
        self.nbuild += sum(len(o) for o in out)
        return np.concatenate(out)

    def kx(self, dms):
        """Exact-exchange operator of the functional, K_eff (HF: K)."""
        out = []
        for c in self._chunks(dms):
            vk = np.zeros_like(c)
            if abs(self.hyb) > 1e-12:
                vk += self.hyb * np.asarray(self.mf.get_k(self.mol, c, hermi=1)).reshape(c.shape)
            if abs(self.omega) > 1e-12 and abs(self.alpha - self.hyb) > 1e-12:
                vk += (self.alpha - self.hyb) * np.asarray(
                    self.mf.get_k(self.mol, c, hermi=1, omega=self.omega)).reshape(c.shape)
            out.append(vk)
        return np.concatenate(out)

    def resp_jk(self, dms):
        dms = np.asarray(dms)
        if dms.ndim == 2:
            dms = dms[None]
        return self.j(dms) - 0.5 * self.kx(dms)

    def resp_full(self, C_orth):
        """J - K_eff/2 + f_xc at the density of the orthonormal occupied orbitals C_orth."""
        if not self.is_dft:
            return self.resp_jk
        mo_occ = 2.0 * np.ones(C_orth.shape[1])
        vind = self.mf.gen_response(mo_coeff=C_orth, mo_occ=mo_occ, hermi=1)

        def f(dms):
            dms = np.asarray(dms)
            if dms.ndim == 2:
                dms = dms[None]
            out = [np.asarray(vind(c)).reshape(c.shape) for c in self._chunks(dms)]
            self.nbuild += len(dms)
            return np.concatenate(out)
        return f

    def xc_potential(self, D):
        if not self.is_dft:
            return np.zeros_like(D)
        _, _, vxc = self.mf._numint.nr_rks(self.mol, self.mf.grids, self.mf.xc, D)
        return vxc


# ----------------------------------------------------------------------------------------------------------
# rotation space: energy, gradient, Hessian
# ----------------------------------------------------------------------------------------------------------
class Space:
    """Occupied orbitals C0 (nao, nocc), target functions T (nao, nt), allowed rotations mask (nt, nocc)."""

    def __init__(self, eng, C0, T, mask):
        self.eng, self.C0, self.T, self.mask = eng, C0, T, mask
        self.n = int(mask.sum())
        self.tidx, self.oidx = np.nonzero(mask)

    def mat(self, v):
        M = np.zeros(self.mask.shape)
        M[self.mask] = v
        return M

    def state(self, theta=None):
        S = self.eng.S
        C = self.C0 if theta is None else self.C0 + self.T @ self.mat(theta)
        sinv = np.linalg.inv(C.T @ S @ C)
        P = C @ sinv @ C.T
        return dict(C=C, sinv=sinv, P=P, D=2 * P)

    def gradient(self, st, F):
        S = self.eng.S
        FCs = F @ st["C"] @ st["sinv"]
        Gc = 4.0 * (FCs - S @ st["P"] @ FCs)
        return (self.T.T @ Gc)[self.mask]

    def energy_gradient(self, theta=None):
        st = self.state(theta)
        F, E = self.eng.fock(st["D"])
        st["F"] = F
        return E, self.gradient(st, F), st

    def hess_vec(self, st, V, resp):
        """K V for the columns of V (n, nvec), at the state st (which must carry F)."""
        S, T = self.eng.S, self.T
        C, sinv, P, F = st["C"], st["sinv"], st["P"], st["F"]
        FCs = F @ C @ sinv
        Csi = C @ sinv
        out = np.zeros_like(V)
        nchunk = 24
        for i0 in range(0, V.shape[1], nchunk):
            vs = V[:, i0:i0 + nchunk].T
            dC = np.array([T @ self.mat(v) for v in vs])                     # (k, nao, nocc)
            A = np.einsum("kmi,ni->kmn", dC @ sinv, C)                       # dC sinv C^T
            QA = A - np.einsum("mn,knl->kml", P @ S, A)
            dP = QA + QA.transpose(0, 2, 1)
            dF = resp(2.0 * dP)
            dsig = np.einsum("kmi,mj->kij", dC, S @ C)
            dsig = dsig + dsig.transpose(0, 2, 1)
            X = (-np.einsum("mn,knl->kml", S, dP) @ FCs
                 + self._qt(dF @ Csi, S, P)
                 + self._qt(np.einsum("mn,kni->kmi", F, dC) @ sinv, S, P)
                 - self._qt(np.einsum("mi,kij->kmj", FCs, dsig) @ sinv, S, P))
            dG = 4.0 * np.einsum("mt,kmi->kti", T, X)
            out[:, i0:i0 + nchunk] = dG[:, self.mask].T
        return out

    @staticmethod
    def _qt(X, S, P):
        return X - np.einsum("mn,kni->kmi", S @ P, X)

    def hessian(self, st, resp):
        K = self.hess_vec(st, np.eye(self.n), resp)
        return 0.5 * (K + K.T), float(np.abs(K - K.T).max())


def sym_inv_sqrt(M, tol):
    w, v = np.linalg.eigh(M)
    keep = w > tol * w.max()
    return (v[:, keep] / np.sqrt(w[keep])), keep


def psd_sqrt(M):
    w, v = np.linalg.eigh(M)
    return (v * np.sqrt(np.clip(w, 0, None))) @ v.T, w.min()


def pinv_sym(M, rcond=1e-9):
    w, v = np.linalg.eigh(0.5 * (M + M.T))
    keep = np.abs(w) > rcond * np.abs(w).max()
    return (v[:, keep] / w[keep]) @ v[:, keep].T


def solve_psd(K, g):
    """-K^-1 g and the energy -1/2 g K^-1 g; falls back to a pseudo-inverse if K is not positive definite."""
    try:
        cf = sla.cho_factor(K)
        x = -sla.cho_solve(cf, g)
    except np.linalg.LinAlgError:
        x = -pinv_sym(K) @ g
    return x, 0.5 * float(g @ x)


# ----------------------------------------------------------------------------------------------------------
# probes
# ----------------------------------------------------------------------------------------------------------
def becke_weights(mol, coords):
    R = mol.atom_coords()
    nat = mol.natm
    rad = np.array([radii.BRAGG[z] if z > 0 else 1.0 for z in mol.atom_charges()])
    d = np.linalg.norm(coords[:, None, :] - R[None], axis=2)
    Pw = np.ones((len(coords), nat))
    for a in range(nat):
        for b in range(nat):
            if a == b:
                continue
            mu = (d[:, a] - d[:, b]) / np.linalg.norm(R[a] - R[b])
            chi = rad[a] / rad[b]
            u = (chi - 1) / (chi + 1)
            aab = np.clip(u / (u * u - 1), -0.5, 0.5)
            nu = mu + aab * (1 - mu * mu)
            for _ in range(3):
                nu = 1.5 * nu - 0.5 * nu ** 3
            Pw[:, a] *= 0.5 * (1 - nu)
    return Pw / Pw.sum(1, keepdims=True)


def hirshfeld_weights(mol, coords, ao):
    res = scf.atom_hf.get_atm_nrhf(mol)
    sl = mol.aoslice_by_atom()
    rho = np.zeros((len(coords), mol.natm))
    for a in range(mol.natm):
        _, _, c, occ = res[mol.atom_symbol(a)]
        phi = ao[:, sl[a, 2]:sl[a, 3]] @ c[:, occ > 0]
        rho[:, a] = (phi ** 2) @ occ[occ > 0]
    return rho / np.maximum(rho.sum(1, keepdims=True), 1e-300)


def multipole_functions(x, kinds):
    """Values of the probe functions at displacements x (n, 3); returns (list of arrays, labels)."""
    X, Y, Z = x.T
    r2 = X * X + Y * Y + Z * Z
    s3 = np.sqrt(3.0)
    table = {
        "charge": [("q", np.ones_like(X))],
        "dipole": [("x", X), ("y", Y), ("z", Z)],
        "quadrupole": [("q20", 0.5 * (3 * Z * Z - r2)), ("q21c", s3 * X * Z), ("q21s", s3 * Y * Z),
                       ("q22c", 0.5 * s3 * (X * X - Y * Y)), ("q22s", s3 * X * Y)],
        "breathing": [("r2", r2)],
        "octupole": [("q30", 0.5 * Z * (5 * Z * Z - 3 * r2)),
                     ("q31c", np.sqrt(3 / 8) * X * (5 * Z * Z - r2)), ("q31s", np.sqrt(3 / 8) * Y * (5 * Z * Z - r2)),
                     ("q32c", 0.5 * np.sqrt(15) * Z * (X * X - Y * Y)), ("q32s", np.sqrt(15) * X * Y * Z),
                     ("q33c", np.sqrt(5 / 8) * X * (X * X - 3 * Y * Y)),
                     ("q33s", np.sqrt(5 / 8) * Y * (3 * X * X - Y * Y))],
    }
    # trace of the third moment: the dipole-symmetry moment that a potential with a source inside the atom drives
    table["r2dipole"] = [("r2" + n_, r2 * v_) for n_, v_ in table["dipole"]]
    # interior (irregular) harmonics R_Lm / r^(2L+1): the potentials of sources inside the atom (penetration)
    rs = np.maximum(np.sqrt(r2), 1e-12)
    table["coulomb"] = [("1/r", 1.0 / rs)]
    table["ifield"] = [(n_ + "/r3", v_ / rs ** 3) for n_, v_ in table["dipole"]]
    table["igradient"] = [(n_ + "/r5", v_ / rs ** 5) for n_, v_ in table["quadrupole"]]
    out = []
    for k in kinds:
        out += [(k, name, val) for name, val in table[k]]
    return out


def probe_operators(eng, kinds, partition):
    """AO matrices of the atom-distributed probes w_A(r) R_Lm(r - R_A); labels (atom, kind, component)."""
    mol = eng.mol
    grids = dft.gen_grid.Grids(mol)
    grids.level = max(eng.cfg["method"]["grid_level"], 4)
    grids.build()
    coords, wts = grids.coords, grids.weights
    ao = dft.numint.eval_ao(mol, coords)
    if mol.natm == 1:
        W = np.ones((len(coords), 1))
        kinds = [k for k in kinds if k != "charge"]
    elif partition == "becke":
        W = becke_weights(mol, coords)
    else:
        W = hirshfeld_weights(mol, coords, ao)
    ops, labels = [], []
    R = mol.atom_coords()
    for a in range(mol.natm):
        for kind, name, val in multipole_functions(coords - R[a], kinds):
            ops.append((ao * (wts * W[:, a] * val)[:, None]).T @ ao)
            labels.append((a, kind, name))
    return np.array(ops), labels


# ----------------------------------------------------------------------------------------------------------
# monomer stage
# ----------------------------------------------------------------------------------------------------------
class Fragment:
    pass


def n_core_orbitals(mol, nocc, rule="auto"):
    from pyscf.data.elements import chemcore
    if rule == "all":
        return 0
    if rule == "outer_sp" or (rule == "auto" and mol.natm == 1):
        return nocc - min(4, nocc) if nocc > 1 else 0          # ns np (1s for He, Li+)
    nc = chemcore(mol)
    if nocc - nc <= 0:                       # closed-shell cation: the outermost closed shell is the valence
        nc = max(nocc - 4, 0) if nocc > 1 else 0
    return nc


def radial_shells(mol, atom, l):
    """[(ao indices over m)] for every contracted radial function of angular momentum l on the atom."""
    out = []
    loc = mol.ao_loc_nr()
    for b in range(mol.nbas):
        if mol.bas_atom(b) != atom or mol.bas_angular(b) != l:
            continue
        for c in range(mol.bas_nctr(b)):
            out.append(loc[b] + c * (2 * l + 1) + np.arange(2 * l + 1))
    return out


def natural_response(fr, eng, cfg, K_full, G_full, Cvir, log):
    """Atom-centred response shells from the one-centre parts of the first-order orbitals.

    The probes in [site] probes generate the first shells ([site.radial]); the probes in [site] extra_probes then
    add [site.extra_radial] further shells in the complement of the first, so the larger set contains the smaller."""
    mol, S = fr.mol, eng.S
    nvir, nval = Cvir.shape[1], fr.C_val.shape[1]
    U = -np.linalg.solve(K_full, G_full)                       # (nrot, nprobe)
    Pi = -G_full.T @ U
    kinds = [lab[1] for lab in fr.gen_labels]
    wk = {}
    for k in set(kinds):
        sel = [i for i, kk in enumerate(kinds) if kk == k]
        wk[k] = 1.0 / np.sqrt(max(np.trace(Pi[np.ix_(sel, sel)]) / len(sel), 1e-12))
    sc = cfg["site"]
    extra = set(sc.get("extra_probes", []))
    groups = [[p for p in range(U.shape[1]) if kinds[p] not in extra], [p for p in range(U.shape[1]) if kinds[p] in extra]]
    vec_groups = []
    for g in groups:
        vs = [wk[kinds[p]] * (Cvir @ U[:, p].reshape(nvir, nval)) for p in g]
        vec_groups.append(np.concatenate(vs, axis=1) if vs else np.zeros((mol.nao, 0)))
    rad_cfgs = [sc["radial"], sc.get("extra_radial", {"default": {}})]
    funcs, labels = [], []
    for a in range(mol.natm):
        sym = mol.atom_pure_symbol(a)
        wants = [rc.get(sym, rc.get("default", {})) for rc in rad_cfgs]
        for l, lname in enumerate(LNAME):
            counts = [int(w.get(lname, 0)) for w in wants]
            shells = radial_shells(mol, a, l)
            if not shells or sum(counts) == 0:
                continue
            idx0 = np.array([s[0] for s in shells])
            Sl = S[np.ix_(idx0, idx0)]
            sh, _ = psd_sqrt(Sl)
            chosen = np.zeros((len(shells), 0))                 # in the orthonormal radial basis
            kept = []
            for vecs, count in zip(vec_groups, counts):
                if count == 0 or vecs.shape[1] == 0:
                    continue
                Rl = np.zeros((len(shells), len(shells)))
                for m in range(2 * l + 1):
                    cm = vecs[[s[m] for s in shells], :]
                    Rl += cm @ cm.T
                Rt = sh @ Rl @ sh
                Q = np.eye(len(shells)) - chosen @ chosen.T     # complement of what is already kept
                w, v = np.linalg.eigh(Q @ Rt @ Q)
                order = np.argsort(w)[::-1][:count]
                # a shell the probes do not generate (e.g. a second s' of a 1s^2 ion) would be numerical noise
                order = order[w[order] > 1e-8 * max(np.trace(Rt), 1e-300)]
                chosen = np.column_stack([chosen, v[:, order]])
                kept.append(f"{len(order)} ({w[order].sum() / max(np.trace(Rt), 1e-300):.3f})")
            for n in range(chosen.shape[1]):
                u = np.linalg.solve(sh, chosen[:, n])
                u /= np.sqrt(u @ Sl @ u)
                for m in range(2 * l + 1):
                    f = np.zeros(mol.nao)
                    f[[s[m] for s in shells]] = u
                    funcs.append(f)
                    labels.append((a, lname + "'" * (n + 1), m))
            log(f"    atom {a} {mol.atom_symbol(a)} {lname}': kept (weight) " + " + ".join(kept)
                + f" of {len(shells)} radial functions")
    return np.array(funcs).T, labels


def valence_virtuals(mol, S, C_occ):
    a = orth.vec_lowdin(iao.iao(mol, C_occ), S)
    V = a - C_occ @ (C_occ.T @ S @ a)
    w, v = np.linalg.eigh(V.T @ S @ V)          # eigenvalues are 0 (occupied part) or 1
    keep = w > 1e-4
    return V @ (v[:, keep] / np.sqrt(w[keep]))


def radical_orbital(fr, atoms, cfg):
    """Acceptor of a monatomic cation: the singly occupied orbital of the atom with one more electron
    (restricted open shell, same method and basis), with the cation's occupied orbitals projected out."""
    if fr.mol.natm != 1 or fr.charge <= 0:
        return np.zeros((fr.mol.nao, 0))
    m = cfg["method"]
    spec_atoms = [atoms[i] for i in fr.atoms]
    kw = dict(atom=spec_atoms, charge=fr.charge - 1, spin=1, basis=m["basis"], unit="Angstrom", verbose=0)
    if m["ecp"]:
        kw["ecp"] = {sym: m["ecp"] for sym, _ in spec_atoms if gto.charge(sym) > 36}
    mol = gto.M(**kw)
    if m["xc"].lower() in ("hf", "rhf"):
        mf = scf.ROHF(mol)
    else:
        mf = dft.ROKS(mol)
        mf.xc = m["xc"]
        mf.grids.level = m["grid_level"]
        if not m["nlc"]:
            mf.nlc = 0
    mf.conv_tol = 1e-9
    mf.kernel()
    phi = mf.mo_coeff[:, mf.mo_occ == 1]
    S = fr.eng.S
    V = phi - fr.C_occ @ (fr.C_occ.T @ S @ phi)
    fr.e_radical = float(mf.e_tot)
    return V / np.sqrt(np.einsum("mi,mn,ni->i", V, S, V))


def find_bonds(mol):
    R = mol.atom_coords()
    bonds = []
    for i in range(mol.natm):
        for j in range(i + 1, mol.natm):
            rc = radii.COVALENT[mol.atom_charge(i)] + radii.COVALENT[mol.atom_charge(j)]
            if np.linalg.norm(R[i] - R[j]) < 1.25 * rc:
                bonds.append((i, j))
    return bonds


def prepare_fragment(k, spec, atoms, cfg, log):
    fr = Fragment()
    fr.index, fr.atoms, fr.charge = k, list(spec["atoms"]), int(spec.get("charge", 0))
    fr.opts = spec
    fr.mol = make_mol([atoms[i] for i in fr.atoms], set(range(len(fr.atoms))), fr.charge, cfg)
    assert fr.mol.nelectron % 2 == 0, "closed-shell fragments only"
    eng = fr.eng = Engine(fr.mol, cfg)
    mf = eng.mf
    mf.kernel()
    assert mf.converged, f"fragment {k} SCF not converged"
    fr.e_tot = float(mf.e_tot)
    S = eng.S
    nocc = fr.mol.nelectron // 2
    ncore = int(spec.get("ncore", n_core_orbitals(fr.mol, nocc, cfg["site"]["valence"])))
    C = mf.mo_coeff
    fr.C_occ, fr.C_core, fr.C_val, Cvir = C[:, :nocc], C[:, :ncore], C[:, ncore:nocc], C[:, nocc:]
    fr.nocc, fr.ncore, fr.nval = nocc, ncore, nocc - ncore
    fr.D = 2 * fr.C_occ @ fr.C_occ.T
    fr.F = mf.get_fock()
    name = "".join(fr.mol.atom_symbol(i) for i in range(fr.mol.natm))
    log(f"  fragment {k} [{name}, charge {fr.charge:+d}]: E = {fr.e_tot:.8f}  nao {fr.mol.nao}  core {ncore}  "
        f"valence {fr.nval}  virtual {Cvir.shape[1]}")

    def resp_at(C_occ):
        return eng.resp_full(C_occ) if cfg["levels"]["kernel"] == "full" else eng.resp_jk
    resp = resp_at(fr.C_occ)

    # probes: those that generate the response functions and those that define the modes
    sc = cfg["site"]
    gen_kinds = list(sc["probes"]) + list(sc.get("extra_probes", []))
    mode_kinds = list(spec.get("modes", cfg["modes"]["probes"]))        # per-fragment `modes` overrides [modes] probes
    all_kinds = [k_ for k_ in ["charge", "dipole", "quadrupole", "breathing", "octupole", "r2dipole", "coulomb", "ifield",
                               "igradient"]
                 if k_ in gen_kinds or k_ in mode_kinds]
    ops, labels = probe_operators(eng, all_kinds, sc["partition"])
    with fr.mol.with_common_orig((0, 0, 0)):
        rdip = fr.mol.intor("int1e_r")

    def on_site_space(T):
        mask = np.zeros((T.shape[1], nocc), bool)
        mask[:, ncore:] = True
        return Space(eng, fr.C_occ, T, mask)

    def probe_grad(T, op_list):
        return np.array([4.0 * (T.T @ o @ fr.C_val).ravel() for o in op_list]).T

    # reference: full virtual space of the fragment (also the source of the natural response functions)
    sp_full = on_site_space(Cvir)
    st = sp_full.state()
    st["F"] = fr.F
    t0 = time.time()
    K_full, asym = sp_full.hessian(st, resp)
    d_full = probe_grad(Cvir, rdip)
    fr.alpha_full = d_full.T @ np.linalg.solve(K_full, d_full)
    log(f"    full fragment response space: {sp_full.n} rotations ({time.time() - t0:.1f} s), "
        f"alpha_iso {np.trace(fr.alpha_full) / 3:.3f}")

    acceptor = spec.get("acceptor", sc["acceptor"])
    if acceptor == "valence_virtual":
        try:
            V = valence_virtuals(fr.mol, S, fr.C_occ)
        except Exception as err:                       # PySCF's MINAO set stops at argon
            if fr.mol.natm != 1:
                raise
            log(f"    valence virtuals unavailable ({type(err).__name__}); using the radical's orbital as acceptor")
            acceptor = "radical"
    if acceptor == "radical":
        V = radical_orbital(fr, atoms, cfg)
    elif acceptor == "valence_virtual":
        pass
    elif acceptor == "lumo":
        V = Cvir[:, :int(spec.get("nlumo", sc["nlumo"]))]
    else:
        V = np.zeros((fr.mol.nao, 0))

    if sc["response"] == "full":
        X = Cvir - V @ (V.T @ S @ Cvir)
        u, _ = sym_inv_sqrt(X.T @ S @ X, sc["lindep"])
        X = X @ u
        xlabels = [(-1, "virt", i) for i in range(X.shape[1])]
        fr.raw_response, fr.raw_labels = X, xlabels
    else:
        sel = [i for i, lab in enumerate(labels) if lab[1] in gen_kinds]
        fr.gen_labels = [labels[i] for i in sel]
        raw, rlabels = natural_response(fr, eng, cfg, K_full, probe_grad(Cvir, ops[sel]), Cvir, log)
        fr.raw_response, fr.raw_labels = raw, rlabels
        X = raw - fr.C_occ @ (fr.C_occ.T @ S @ raw)
        X = X - V @ (V.T @ S @ X)
        o = X.T @ S @ X
        w = np.linalg.eigvalsh(o)
        if w.min() > 1e-3 * w.max():
            wv, vv = np.linalg.eigh(o)
            X = X @ (vv / np.sqrt(wv)) @ vv.T               # symmetric: keeps the labels
            xlabels = rlabels
        else:
            u, _ = sym_inv_sqrt(o, sc["lindep"])
            X = X @ u
            xlabels = [(-1, "resp", i) for i in range(X.shape[1])]
            log(f"    response functions nearly dependent: {raw.shape[1]} -> {X.shape[1]} (labels dropped)")
    fr.T = np.concatenate([V, X], axis=1)
    fr.tkind = ["vv"] * V.shape[1] + ["resp"] * X.shape[1]
    fr.tlabel = [(-1, "vv", i) for i in range(V.shape[1])] + list(xlabels)
    fr.nt = fr.T.shape[1]

    # on-site stiffness, probes, modes
    sp = on_site_space(fr.T)
    st = sp.state()
    st["F"] = fr.F
    fr.K, asym = sp.hessian(st, resp)
    fr.g0 = sp.gradient(st, fr.F)
    d = probe_grad(fr.T, rdip)
    fr.dip = d / 4.0
    fr.alpha = d.T @ np.linalg.solve(fr.K, d)
    sel = [i for i, lab in enumerate(labels) if lab[1] in mode_kinds]
    fr.mode_labels = [labels[i] for i in sel]
    fr.mode_ops = ops[sel]
    fr.G = probe_grad(fr.T, fr.mode_ops)
    KinvG = np.linalg.solve(fr.K, fr.G)
    fr.Pi = fr.G.T @ KinvG
    fr.Pi_inv = pinv_sym(fr.Pi)
    fr.Bm = KinvG @ fr.Pi_inv                                   # theta = Bm m, m the induced moments
    fr.nmode = fr.Bm.shape[1]
    kmin = np.linalg.eigvalsh(fr.K).min()
    log(f"    site space: {V.shape[1]} valence virtual + {X.shape[1]} response functions, {sp.n} rotations; "
        f"|g| at the free fragment {np.abs(fr.g0).max():.1e}; K min eig {kmin:.3f}; asym {asym:.1e}")
    log(f"    alpha_iso in the site space {np.trace(fr.alpha) / 3:.3f} = "
        f"{np.trace(fr.alpha) / np.trace(fr.alpha_full):.3f} of the full fragment space; "
        f"{fr.nmode} mode probes, rank {np.linalg.matrix_rank(fr.Pi, tol=1e-9 * np.abs(fr.Pi).max())}")

    # inverse mass A - B and the analytic A + B (the latter only as a check of the Hessian code)
    Cv, T = fr.C_val, fr.T
    nv, nt = fr.nval, fr.nt

    def eris():
        ovov = ao2mo.general(fr.mol, (Cv, T, Cv, T), compact=False).reshape(nv, nt, nv, nt)
        oovv = ao2mo.general(fr.mol, (Cv, Cv, T, T), compact=False).reshape(nv, nv, nt, nt)
        return ovov, oovv
    ovov, oovv = eris()
    kx_ovov, kx_oovv = eng.hyb * ovov, eng.hyb * oovv
    if abs(eng.omega) > 1e-12:
        with fr.mol.with_range_coulomb(eng.omega):
            lo, loo = eris()
        kx_ovov = kx_ovov + (eng.alpha - eng.hyb) * lo
        kx_oovv = kx_oovv + (eng.alpha - eng.hyb) * loo
    Ftt, Foo = T.T @ fr.F @ T, Cv.T @ fr.F @ Cv
    delta = np.einsum("ij,ab->aibj", np.eye(nv), Ftt) - np.einsum("ab,ij->aibj", np.eye(nt), Foo)
    ex_ib_ja = np.einsum("ibja->aibj", kx_ovov)
    ex_ij_ab = np.einsum("ijab->aibj", kx_oovv)
    n = nt * nv
    fr.AmB = (delta + ex_ib_ja - ex_ij_ab).reshape(n, n)
    fr.AmB = 0.5 * (fr.AmB + fr.AmB.T)
    ApB = (delta + 4 * np.einsum("iajb->aibj", ovov) - ex_ij_ab - ex_ib_ja).reshape(n, n)
    fr.apb_check = float(np.abs(fr.K / 4 - ApB).max()) if (not eng.is_dft or cfg["levels"]["kernel"] == "jk") else None
    # spectrum, C6, mode frequencies
    Mh, mmin = psd_sqrt(fr.AmB)
    fr.AmB_sqrt = Mh
    w2, Uo = np.linalg.eigh(Mh @ (fr.K / 4) @ Mh)
    fr.w2 = w2
    tt = Uo.T @ (Mh @ fr.dip)
    x, wt = np.polynomial.legendre.leggauss(120)
    om = 0.5 * (1 + x) / (1 - x)
    jac = 1.0 / (1 - x) ** 2
    aiso = np.array([4 * np.einsum("nx,n,nx->", tt, 1 / (w2 + o * o), tt) / 3 for o in om])
    fr.C6 = 3 / np.pi * np.sum(wt * jac * aiso ** 2)
    fr.alpha_iw = (om, aiso)
    Bz = np.linalg.solve(fr.K, fr.G)
    ks, ms = Bz.T @ (fr.K / 4) @ Bz, Bz.T @ np.linalg.solve(fr.AmB, Bz)
    fr.Bz = Bz
    wm_, vm_ = np.linalg.eigh(ms)
    keep = wm_ > 1e-9 * max(wm_.max(), 1e-300)
    Vk = vm_[:, keep] / np.sqrt(wm_[keep])
    fr.mode_freq = np.sqrt(np.clip(np.linalg.eigvalsh(Vk.T @ ks @ Vk), 0, None)) if keep.any() else np.array([])
    chk = "" if fr.apb_check is None else f"; |K/4 - (A+B)| {fr.apb_check:.1e}"
    log(f"    A-B min eig {mmin:.3f}; lowest oscillator {np.sqrt(max(w2.min(), 0)):.3f} Eh; C6 {fr.C6:.2f}{chk}")

    # flow stiffness on the bond graph (multi-atom fragments with charge probes)
    fr.flow = None
    qsel = [i for i, lab in enumerate(fr.mode_labels) if lab[1] == "charge"]
    if fr.mol.natm > 1 and qsel:
        bonds = find_bonds(fr.mol)
        Dm = np.zeros((fr.mol.natm, len(bonds)))
        for e, (i, j) in enumerate(bonds):
            Dm[i, e], Dm[j, e] = -1.0, 1.0
        Piq = fr.Pi[np.ix_(qsel, qsel)]
        if len(bonds) == fr.mol.natm - 1:
            Dp = np.linalg.pinv(Dm)
            kappa = np.linalg.inv(Dp @ Piq @ Dp.T)
            Rat = fr.mol.atom_coords()
            fr.flow = dict(bonds=bonds, kappa=kappa, Pi_q=Piq, alpha_flow=Rat.T @ Piq @ Rat)
            log(f"    bond-flow stiffness kappa (Eh/e^2), bonds {bonds}: diag {np.round(np.diag(kappa), 4)}; "
                f"flow share of alpha_iso {np.trace(fr.flow['alpha_flow']) / np.trace(fr.alpha):.3f}")
        else:
            fr.flow = dict(bonds=bonds, Pi_q=Piq)
    return fr


# ----------------------------------------------------------------------------------------------------------
# cluster stage
# ----------------------------------------------------------------------------------------------------------
def run(cfg, check=False, out=sys.stdout):
    def log(msg=""):
        print(msg, file=out, flush=True)

    t_start = time.time()
    timing, marks = {}, [time.time(), 0]

    def lap(name, eng_=None):
        now = time.time()
        nb = (eng_.nbuild if eng_ is not None else 0)
        timing[name] = {"seconds": now - marks[0], "builds": nb - marks[1] if eng_ is not None else None}
        marks[0], marks[1] = now, nb
    atoms = read_atoms(cfg)
    specs = cfg["fragment"]
    assert specs, "the config needs [[fragment]] entries"
    covered = sorted(i for s in specs for i in s["atoms"])
    assert covered == list(range(len(atoms))), "fragments must cover every atom exactly once"
    lv = cfg["levels"]
    log(f"method {cfg['method']['xc']} / {cfg['method']['basis']}; response space '{cfg['site']['response']}'; "
        f"kernel '{lv['kernel']}'")
    log("monomer stage")
    frags = [prepare_fragment(k, s, atoms, cfg, log) for k, s in enumerate(specs)]
    nf = len(frags)
    lap("monomer_stage")
    timing["monomer_stage"]["builds"] = sum(f.eng.nbuild for f in frags)

    # ---- cluster objects -------------------------------------------------------------------------------
    mol = make_mol(atoms, set(range(len(atoms))), sum(f.charge for f in frags), cfg)
    eng = Engine(mol, cfg)
    S = eng.S
    sl = mol.aoslice_by_atom()
    for f in frags:
        f.ao = np.concatenate([np.arange(sl[a, 2], sl[a, 3]) for a in f.atoms])

    def embed(f, M):
        out_ = np.zeros((mol.nao, M.shape[1]))
        out_[f.ao] = M
        return out_
    occ_blocks, occ_frag, occ_val, T_blocks, t_frag, t_kind = [], [], [], [], [], []
    for f in frags:
        occ_blocks.append(embed(f, f.C_occ))
        occ_frag += [f.index] * f.nocc
        occ_val += [False] * f.ncore + [True] * f.nval
        T_blocks.append(embed(f, f.T))
        t_frag += [f.index] * f.nt
        t_kind += f.tkind
    C0 = np.concatenate(occ_blocks, axis=1)
    Tall = np.concatenate(T_blocks, axis=1)
    occ_frag, occ_val, t_frag = np.array(occ_frag), np.array(occ_val), np.array(t_frag)
    t_resp = np.array([k_ == "resp" for k_ in t_kind])
    same = t_frag[:, None] == occ_frag[None, :]
    rot = cfg["rotations"]
    cls = np.full(same.shape, -1)
    cls[same & occ_val[None, :]] = 0                                          # polarization
    cls[~same & occ_val[None, :] & t_resp[:, None]] = 1                       # short-range CT
    cls[~same & occ_val[None, :] & ~t_resp[:, None]] = 2                      # frontier CT
    enabled = [rot["polarization"], rot["ct_response"], rot["ct_frontier"]]
    mask = np.zeros(same.shape, bool)
    for c in range(3):
        if enabled[c]:
            mask |= cls == c
    sp = Space(eng, C0, Tall, mask)
    rcls = cls[mask]
    r_tf, r_of = t_frag[sp.tidx], occ_frag[sp.oidx]
    ipol = np.nonzero(rcls == 0)[0]
    names = {0: "polarization", 1: "short-range CT", 2: "frontier CT"}
    log(f"cluster stage: nao {mol.nao}, occupied {C0.shape[1]}, targets {Tall.shape[1]}, rotations "
        + ", ".join(f"{names[c]} {int((rcls == c).sum())}" for c in range(3)))

    res = {"energies": {}, "ledger": {}}
    E = res["energies"]
    e_frag = sum(f.e_tot for f in frags)

    # ---- level F ---------------------------------------------------------------------------------------
    E_frz_tot, g, st0 = sp.energy_gradient()
    H0, D0 = st0["F"], st0["D"]
    Dk = np.array([embed(f, embed(f, f.D).T) for f in frags])                 # free-fragment densities
    Jk = eng.j(Dk)
    Kxk = eng.kx(Dk)
    kin = mol.intor("int1e_kin")
    # Coulomb potential of each fragment's nuclei (valence charges where an ECP is used). The ECP's own operator is
    # kept apart: it is a core-orthogonality term, not electrostatics, and is counted with exchange repulsion.
    Vcore, Vecp = [], []
    for f in frags:
        molk = make_mol(atoms, set(f.atoms), f.charge, cfg)
        vnuc = molk.intor("int1e_nuc")
        Vcore.append(vnuc)
        Vecp.append(scf.hf.get_hcore(molk) - kin - vnuc)
    Vecp = np.array(Vecp)
    Vcore = np.array(Vcore)
    Zeff = mol.atom_charges()
    Rat = mol.atom_coords()
    elst = np.zeros((nf, nf))
    for a in range(nf):
        for b in range(a + 1, nf):
            enn = sum(Zeff[i] * Zeff[j] / np.linalg.norm(Rat[i] - Rat[j]) for i in frags[a].atoms for j in frags[b].atoms)
            elst[a, b] = elst[b, a] = (enn + np.einsum("ij,ji", Dk[a], Vcore[b]) + np.einsum("ij,ji", Dk[b], Vcore[a])
                                       + np.einsum("ij,ji", Dk[a], Jk[b]))
    E["frozen"] = E_frz_tot - e_frag
    E["electrostatic"] = float(np.triu(elst, 1).sum())
    E["exchange_repulsion"] = E["frozen"] - E["electrostatic"]
    lap("level_F", eng)
    log(f"level F: E_frz {E['frozen'] * KJ:10.3f}  E_elst {E['electrostatic'] * KJ:10.3f}  "
        f"E_xr {E['exchange_repulsion'] * KJ:10.3f} kJ/mol")

    if lv["vv10"] and eng.is_dft:
        nlc_frag = sum(nlc_energy(f.mol, cfg, f.D) for f in frags)
        E["vv10_frozen"] = nlc_energy(mol, cfg, D0) - nlc_frag
        log(f"         VV10 at the frozen density {E['vv10_frozen'] * KJ:8.3f} kJ/mol")
    # ---- Hessian at the frozen state ---------------------------------------------------------------------
    w0, v0 = np.linalg.eigh(C0.T @ S @ C0)
    C0_orth = C0 @ (v0 / np.sqrt(w0)) @ v0.T
    resp_jk = eng.resp_jk
    resp3 = eng.resp_full(C0_orth) if lv["kernel"] == "full" else resp_jk
    t0 = time.time()
    K, asym = sp.hessian(st0, resp3)
    log(f"g and K at the frozen state: {sp.n} rotations in {time.time() - t0:.1f} s; asymmetry {asym:.1e}; "
        f"K min eig {np.linalg.eigvalsh(K).min():.4f}")
    lap("g_and_K", eng)
    if eng.is_dft and lv["kernel"] == "full":
        Kjk, _ = sp.hessian(st0, resp_jk)
    else:
        Kjk = K

    if check:
        rng = np.random.default_rng(0)
        v = rng.standard_normal(sp.n) * 1e-3
        Ep, gp, _ = sp.energy_gradient(v)
        Em, gm, _ = sp.energy_gradient(-v)
        Kfd = K if (not eng.is_dft or lv["kernel"] == "full") else None
        log(f"check: dE/dtheta finite difference {(Ep - Em) / 2:.10f}  analytic {g @ v:.10f}")
        if Kfd is not None:
            log(f"check: K v finite difference vs analytic, max |diff| {np.abs((gp - gm) / 2 - Kfd @ v).max():.2e} "
                f"(|K v| {np.abs(Kfd @ v).max():.2e})")

    # ---- level 3 -----------------------------------------------------------------------------------------
    spaces = {"pol": rcls == 0, "pol+sr": rcls <= 1, "pol+fr": (rcls == 0) | (rcls == 2), "all": rcls >= 0}
    spaces = {k_: np.nonzero(v_)[0] for k_, v_ in spaces.items()}
    theta3, e3 = {}, {}
    for name, idx in spaces.items():
        x, e = solve_psd(K[np.ix_(idx, idx)], g[idx])
        th = np.zeros(sp.n)
        th[idx] = x
        theta3[name], e3[name] = th, e
    E["level3_pol"] = e3["pol"]
    E["level3_ct_short_range"] = e3["pol+sr"] - e3["pol"]
    E["level3_ct_frontier"] = e3["pol+fr"] - e3["pol"]
    E["level3_all"] = e3["all"]
    log(f"level 3: pol {e3['pol'] * KJ:9.3f}   +short-range CT {E['level3_ct_short_range'] * KJ:8.3f}   "
        f"+frontier CT {E['level3_ct_frontier'] * KJ:8.3f}   all {e3['all'] * KJ:9.3f} kJ/mol")
    e_at3 = {n_: sp.energy_gradient(theta3[n_])[0] - E_frz_tot for n_ in ("pol", "all")}
    E["level1_energy_at_level3_orbitals_pol"] = e_at3["pol"]
    E["level1_energy_at_level3_orbitals_all"] = e_at3["all"]

    lap("level_3_solve", eng)
    # ---- levels 1 and 2 ----------------------------------------------------------------------------------
    def minimize_in(idx, fun):
        Ksub = Kjk[np.ix_(idx, idx)]
        w, v = np.linalg.eigh(Ksub)
        if w.min() < 1e-4:
            log(f"    warning: preconditioner K has eigenvalue {w.min():.2e}; regularized")
        Lh = (v / np.sqrt(np.clip(np.abs(w), 1e-3, None))) @ v.T              # K^-1/2

        def f(y):
            th = np.zeros(sp.n)
            th[idx] = Lh @ y
            e, gr = fun(th)
            return e, Lh @ gr[idx]
        r = minimize(f, np.zeros(len(idx)), jac=True, method="L-BFGS-B",
                     options=dict(gtol=lv["gtol"], ftol=1e-15, maxiter=300, maxcor=30))
        th = np.zeros(sp.n)
        th[idx] = Lh @ r.x
        return th, float(r.fun), r.nit, float(np.abs(r.jac).max())

    def f1(th):
        e, gr, _ = sp.energy_gradient(th)
        return e - E_frz_tot, gr

    def f2(th):
        st = sp.state(th)
        dD = st["D"] - D0
        RdD = resp_jk(dD)[0]
        return float(np.einsum("ij,ji", dD, H0) + 0.5 * np.einsum("ij,ji", dD, RdD)), sp.gradient(st, H0 + RdD)

    theta1, theta2 = {}, {}
    if lv["level1"]:
        for name in ("pol", "all"):
            th, e, nit, gmax = minimize_in(spaces[name], f1)
            theta1[name] = th
            E[f"level1_{name}"] = e
            log(f"level 1 ({name}): {e * KJ:9.3f} kJ/mol   ({nit} iterations, |g| {gmax:.1e})")
        E["level1_ct"] = E["level1_all"] - E["level1_pol"]
    lap("level_1", eng)
    if lv["level2"] and (eng.is_dft or check):
        for name in ("pol", "all"):
            th, e, nit, gmax = minimize_in(spaces[name], f2)
            theta2[name] = th
            E[f"level2_{name}"] = e
            E[f"level1_energy_at_level2_orbitals_{name}"] = f1(th)[0]
            log(f"level 2 ({name}): {e * KJ:9.3f} kJ/mol   level-1 energy at these orbitals "
                f"{E[f'level1_energy_at_level2_orbitals_{name}'] * KJ:9.3f}")
    elif not eng.is_dft and lv["level1"]:
        for name in ("pol", "all"):
            E[f"level2_{name}"] = E[f"level1_{name}"]                          # identical with HF

    lap("level_2", eng)
    # ---- level 4 and the targets -------------------------------------------------------------------------
    nm_tot = sum(f.nmode for f in frags)
    Pm = np.zeros((sp.n, nm_tot))
    m_frag, m_label, moff = [], [], []
    off = 0
    val_cols = {f.index: np.nonzero((occ_frag == f.index) & occ_val)[0] for f in frags}
    t_cols = {f.index: np.nonzero(t_frag == f.index)[0] for f in frags}
    pol_of = {}
    for f in frags:
        idx = np.nonzero((rcls == 0) & (r_tf == f.index))[0]
        pol_of[f.index] = idx
        Pm[idx, off:off + f.nmode] = f.Bm
        moff.append(off)
        m_frag += [f.index] * f.nmode
        m_label += [(f.index,) + lab for lab in f.mode_labels]
        off += f.nmode
    m_frag = np.array(m_frag)
    # electrostatic part of the gradient: neighbours' potentials between response function and valence orbital
    Ves = Vcore + Jk
    g_es = np.zeros(sp.n)
    for f in frags:
        Vo = Ves.sum(0) - Ves[f.index]
        g_es[pol_of[f.index]] = 4.0 * (Tall[:, t_cols[f.index]].T @ Vo @ C0[:, val_cols[f.index]]).ravel()
    d_tot = Pm.T @ g
    d_es = Pm.T @ g_es
    d_x = d_tot - d_es
    K4 = Pm.T @ K @ Pm
    K_on = sla.block_diag(*[f.Pi_inv for f in frags])
    # Coulomb interaction of the mode densities
    rho = []
    for f in frags:
        Tf, Cf = Tall[:, t_cols[f.index]], C0[:, val_cols[f.index]]
        for m in range(f.nmode):
            A = Tf @ f.Bm[:, m].reshape(f.nt, f.nval) @ Cf.T
            rho.append(2.0 * (A + A.T))
    rho = np.array(rho)
    Jrho = eng.j(rho)
    T4 = np.einsum("aij,bji->ab", rho, Jrho)
    T4[m_frag[:, None] == m_frag[None, :]] = 0.0
    G4 = K4 - K_on - T4
    z4, e4 = solve_psd(K4, d_tot) if np.linalg.matrix_rank(K4) == nm_tot else (-pinv_sym(K4) @ d_tot, None)
    if e4 is None:
        e4 = 0.5 * float(d_tot @ z4)
    E["level4_pol"] = e4
    resid = g[ipol] + K[np.ix_(ipol, ipol)] @ (Pm[ipol] @ z4)
    E["level4_loss_from_residual"] = 0.5 * float(resid @ np.linalg.solve(K[np.ix_(ipol, ipol)], resid))
    # level 4 with the CT rotations kept
    ict = np.nonzero(rcls > 0)[0]
    if len(ict):
        Pc = np.zeros((sp.n, nm_tot + len(ict)))
        Pc[:, :nm_tot] = Pm
        Pc[ict, nm_tot + np.arange(len(ict))] = 1.0
        _, e4c = solve_psd(Pc.T @ K @ Pc + 1e-12 * np.eye(Pc.shape[1]), Pc.T @ g)
        E["level4_all"] = e4c
    log(f"level 4: pol {e4 * KJ:9.3f} kJ/mol with {nm_tot} modes; loss from the residual gradient "
        f"{E['level4_loss_from_residual'] * KJ:.3f}" + (f"; with CT rotations {E['level4_all'] * KJ:9.3f}" if len(ict) else ""))
    # classical reference for the dipole drive: electric field of the neighbours' frozen charge distributions
    # (nuclei and electrons) at the position of the atom; the difference to d_es is the penetration of the
    # neighbour into this site's own response density
    field_pt = np.zeros(nm_tot)
    for f in frags:
        Dn = Dk.sum(0) - Dk[f.index]
        for ia, atom in enumerate(f.atoms):
            rows = [i for i, lab in enumerate(m_label) if lab[0] == f.index and lab[1] == ia and lab[2] == "dipole"]
            if not rows:
                continue
            with mol.with_rinv_origin(Rat[atom]):
                ip = mol.intor("int1e_iprinv")
            fld = np.einsum("xij,ji->x", ip + ip.transpose(0, 2, 1), Dn)
            for fb in frags:
                if fb.index != f.index:
                    for j in fb.atoms:
                        dvec = Rat[atom] - Rat[j]
                        fld += Zeff[j] * dvec / np.linalg.norm(dvec) ** 3
            for i in rows:
                field_pt[i] = fld["xyz".index(m_label[i][3])]
    moments = {"level4": z4}
    for tag, thd in (("level3", theta3), ("level1", theta1), ("level2", theta2)):
        if "pol" in thd:
            moments[tag] = np.concatenate([f.G.T @ thd["pol"][pol_of[f.index]] for f in frags])

    lap("level_4_targets", eng)
    # ---- matrix elements in the site basis -----------------------------------------------------------------
    Phi = np.concatenate([C0, Tall], axis=1)
    site_frag = np.concatenate([occ_frag, t_frag])
    site_kind = np.array(["core" if not v_ else "valence" for v_ in occ_val] + list(t_kind))
    Vxk = -0.5 * Kxk
    Vxck = np.array([eng.xc_potential(d) for d in Dk])
    dDP = D0 - Dk.sum(0)
    Vpauli = resp_jk(dDP)[0]
    Vxc0 = eng.xc_potential(D0)
    V_rest = H0 - kin - Vcore.sum(0) - Vecp.sum(0) - Jk.sum(0) - Vxk.sum(0) - Vpauli - Vxc0

    def tosite(M):
        return Phi.T @ M @ Phi
    # separable exchange: <mu|Kx[D_b]|nu> ~ k_mu,b [K_bb]^-1 k_b,nu, for mu, nu on other sites
    sep = {}
    for f in frags:
        mine = np.nonzero(site_frag == f.index)[0]
        other = np.nonzero(site_frag != f.index)[0]
        Vs = tosite(Vxk[f.index])
        approx = Vs[np.ix_(other, mine)] @ pinv_sym(Vs[np.ix_(mine, mine)], 1e-10) @ Vs[np.ix_(mine, other)]
        err = approx - Vs[np.ix_(other, other)]
        sep[f.index] = (float(np.abs(err).max()), float(np.sqrt((err ** 2).mean())), float(np.abs(Vs[np.ix_(other, other)]).max()))
    log("separable exchange of fragment b on the other sites' functions: max |error| (Eh) "
        + ", ".join(f"b={k_}: {v_[0]:.4f} (largest element {v_[2]:.3f})" for k_, v_ in sep.items()))
    # semilocal potential: its change on a fragment's own functions when the neighbours are added. (The free
    # fragment's v_xc[n_k] on OTHER sites' functions is not a usable one-centre piece: for meta-GGAs it is
    # large wherever n_k is small, so only the own-site blocks are compared.)
    Vxc0_s = tosite(Vxc0)
    Vxc_on = np.zeros_like(Vxc0_s)
    for f in frags:
        mine = np.nonzero(site_frag == f.index)[0]
        Vxc_on[np.ix_(mine, mine)] = (Vxc0_s - tosite(Vxck[f.index]))[np.ix_(mine, mine)]
    log(f"non-additive part of H0 in the site basis (max elements, Eh): Pauli deformation "
        f"{np.abs(tosite(Vpauli)).max():.4f}; change of the own-site xc potential {np.abs(Vxc_on).max():.4f}; "
        f"unassigned {np.abs(V_rest).max():.1e}")

    lap("site_matrices", eng)
    # ---- zero-point dispersion -----------------------------------------------------------------------------
    disp = {}
    if lv["dispersion"]:
        offs = np.cumsum([0] + [f.K.shape[0] for f in frags])
        n3 = offs[-1]
        Kd = np.zeros((n3, n3))
        for f in frags:
            s_ = slice(offs[f.index], offs[f.index + 1])
            Kd[s_, s_] = f.K / 4
        for a in range(nf):
            for b in range(a + 1, nf):
                v = ao2mo.general(mol, (Tall[:, t_cols[a]], C0[:, val_cols[a]], Tall[:, t_cols[b]], C0[:, val_cols[b]]),
                                  compact=False)
                Kd[offs[a]:offs[a + 1], offs[b]:offs[b + 1]] = 4 * v
                Kd[offs[b]:offs[b + 1], offs[a]:offs[a + 1]] = 4 * v.T
        Mh = sla.block_diag(*[f.AmB_sqrt for f in frags])
        w2 = np.linalg.eigvalsh(Mh @ Kd @ Mh)
        zpe0 = sum(0.5 * np.sqrt(np.clip(f.w2, 0, None)).sum() for f in frags)
        disp["level3"] = 0.5 * np.sqrt(np.clip(w2, 0, None)).sum() - zpe0
        disp["level3_stable"] = bool(w2.min() > 0)
        Bz = sla.block_diag(*[f.Bz for f in frags])
        Mi = sla.block_diag(*[np.linalg.inv(f.AmB) for f in frags])
        Kb = sla.block_diag(*[f.K / 4 for f in frags])
        ks, ms, ks0 = Bz.T @ Kd @ Bz, Bz.T @ Mi @ Bz, Bz.T @ Kb @ Bz
        wm_, vm_ = np.linalg.eigh(ms)                       # drop modes without inertia (e.g. s -> d for a 1s shell)
        keep_ = wm_ > 1e-9 * wm_.max()
        Vk = vm_[:, keep_] / np.sqrt(wm_[keep_])
        wc = np.linalg.eigvalsh(Vk.T @ ks @ Vk)
        wu = np.linalg.eigvalsh(Vk.T @ ks0 @ Vk)
        disp["level4"] = 0.5 * (np.sqrt(np.clip(wc, 0, None)).sum() - np.sqrt(np.clip(wu, 0, None)).sum())
        disp["C6_sum_over_pairs"] = 0.0
        for a in range(nf):
            for b in range(a + 1, nf):
                om, aa = frags[a].alpha_iw
                x, wt = np.polynomial.legendre.leggauss(120)
                c6 = 3 / np.pi * np.sum(wt / (1 - x) ** 2 * aa * frags[b].alpha_iw[1])
                Rab = np.linalg.norm(Rat[frags[a].atoms].mean(0) - Rat[frags[b].atoms].mean(0))
                disp["C6_sum_over_pairs"] += -c6 / Rab ** 6
        E["dispersion_zpe_level3"] = disp["level3"]
        E["dispersion_zpe_level4"] = disp["level4"]
        E["dispersion_C6_only"] = disp["C6_sum_over_pairs"]
        log(f"zero-point dispersion: level 3 {disp['level3'] * KJ:8.3f}   modes {disp['level4'] * KJ:8.3f}   "
            f"-C6/R^6 {disp['C6_sum_over_pairs'] * KJ:8.3f} kJ/mol" + ("" if disp["level3_stable"] else "  (unstable)"))

    lap("dispersion", eng)
    # ---- level 0 -------------------------------------------------------------------------------------------
    if lv["level0"]:
        mf0 = make_mf(mol, cfg)
        mf0.kernel(dm0=D0)
        assert mf0.converged
        E["level0_interaction"] = float(mf0.e_tot) - e_frag
        if lv["vv10"] and eng.is_dft:
            E["vv10_level0"] = nlc_energy(mol, cfg, mf0.make_rdm1()) - nlc_frag
        if lv["counterpoise"]:
            ecp_ = 0.0
            for f in frags:
                mfk = make_mf(make_mol(atoms, set(f.atoms), f.charge, cfg), cfg)
                mfk.kernel()
                ecp_ += float(mfk.e_tot)
            E["level0_interaction_cp"] = float(mf0.e_tot) - ecp_
        log(f"level 0: interaction energy {E['level0_interaction'] * KJ:10.3f} kJ/mol"
            + (f"  (counterpoise {E['level0_interaction_cp'] * KJ:10.3f})" if lv["counterpoise"] else ""))

    lap("level_0", eng)
    # ---- ledger --------------------------------------------------------------------------------------------
    L = res["ledger"]
    if lv["level1"]:
        if lv["level0"]:
            ref0 = E.get("level0_interaction_cp", E["level0_interaction"])
            L["d01_site_space"] = ref0 - (E["frozen"] + E["level1_all"])
        if "level2_pol" in E:
            L["d12_semilocal_response_pol"] = E["level1_pol"] - E["level2_pol"]
            L["d23_second_order_pol"] = E["level2_pol"] - E["level3_pol"]
            L["d12_semilocal_response_all"] = E["level1_all"] - E["level2_all"]
            L["d23_second_order_all"] = E["level2_all"] - E["level3_all"]
        L["d13_bound_from_one_fock_build_pol"] = E["level1_energy_at_level3_orbitals_pol"] - E["level3_pol"]
    L["d34_modes_pol"] = E["level4_pol"] - E["level3_pol"]
    if lv["dispersion"]:
        L["dispersion_modes_over_level3"] = disp["level4"] / disp["level3"] if disp["level3"] else float("nan")
    for f in frags:
        L[f"fragment{f.index}_alpha_retained"] = float(np.trace(f.alpha) / np.trace(f.alpha_full))
    log("ledger (kJ/mol): " + "  ".join(f"{k_} {v_ * KJ:.3f}" for k_, v_ in L.items() if k_[:2] in ("d0", "d1", "d2", "d3")))
    log("        " + "  ".join(f"{k_} {v_:.3f}" for k_, v_ in L.items() if k_[:2] not in ("d0", "d1", "d2", "d3")))

    # ---- output --------------------------------------------------------------------------------------------
    prefix = cfg["output"]["prefix"]
    arr = dict(
        atom_numbers=mol.atom_charges(), atom_coords=Rat,
        rot_target=sp.tidx, rot_occ=sp.oidx, rot_class=rcls, rot_target_fragment=r_tf, rot_occ_fragment=r_of,
        g=g, g_es=g_es, mode_fragment=m_frag, mode_label=np.array(["/".join(map(str, l_)) for l_ in m_label]),
        mode_matrix=Pm, K_on=K_on, T=T4, G=G4, K4=K4, d_es=d_es, d_x=d_x, d_es_field_at_atom=field_pt,
        elst_pair=elst, site_fragment=site_frag, site_kind=site_kind,
    )
    for tag, v_ in moments.items():
        arr[f"moments_{tag}"] = v_
    for tag, thd in (("level1", theta1), ("level2", theta2), ("level3", theta3)):
        for name, th in thd.items():
            arr[f"theta_{tag}_{name.replace('+', '_')}"] = th
    if cfg["output"]["save_hessian"]:
        arr["K"] = K
    if cfg["output"]["save_site_matrices"]:
        arr.update(site_coeff=Phi, S_site=tosite(S), H0_site=tosite(H0), T_kin_site=tosite(kin),
                   V_es_site=np.array([tosite(Vcore[i] + Jk[i]) for i in range(nf)]),
                   V_ecp_site=np.array([tosite(Vecp[i]) for i in range(nf)]),
                   V_x_site=np.array([tosite(Vxk[i]) for i in range(nf)]),
                   V_xc_site=Vxc0_s, V_xc_free_site=np.array([tosite(Vxck[i]) for i in range(nf)]),
                   V_xc_onsite_change=Vxc_on, V_pauli_site=tosite(Vpauli))
    for f in frags:
        p = f"frag{f.index}_"
        arr.update({p + "atoms": np.array(f.atoms), p + "C_occ": f.C_occ, p + "targets": f.T,
                    p + "target_kind": np.array(f.tkind),
                    p + "target_label": np.array(["/".join(map(str, l_)) for l_ in f.tlabel]),
                    p + "raw_response": f.raw_response, p + "density": f.D, p + "K": f.K, p + "AmB": f.AmB,
                    p + "G": f.G, p + "Pi": f.Pi, p + "Bm": f.Bm, p + "alpha": f.alpha, p + "alpha_full": f.alpha_full,
                    p + "alpha_iw_grid": f.alpha_iw[0], p + "alpha_iw": f.alpha_iw[1], p + "mode_freq": f.mode_freq,
                    p + "mode_density": np.array([2 * (f.T @ f.Bm[:, m].reshape(f.nt, f.nval) @ f.C_val.T)
                                                  for m in range(f.nmode)])})
        if f.flow and "kappa" in f.flow:
            arr.update({p + "flow_bonds": np.array(f.flow["bonds"]), p + "flow_kappa": f.flow["kappa"],
                        p + "flow_Pi": f.flow["Pi_q"]})
    np.savez_compressed(prefix + ".npz", **arr)
    summary = dict(
        config=cfg, energies_hartree=E, energies_kjmol={k_: v_ * KJ for k_, v_ in E.items()},
        ledger={k_: (v_ * KJ if k_[:2] in ("d0", "d1", "d2", "d3") else v_) for k_, v_ in L.items()},
        fragments=[dict(index=f.index, atoms=f.atoms, charge=f.charge, energy=f.e_tot, ncore=f.ncore, nvalence=f.nval,
                        ntargets=f.nt, nmodes=f.nmode, alpha_iso=float(np.trace(f.alpha) / 3),
                        alpha_iso_full=float(np.trace(f.alpha_full) / 3), C6=float(f.C6),
                        mode_labels=["/".join(map(str, l_)) for l_ in f.mode_labels],
                        apb_check=f.apb_check) for f in frags],
        separable_exchange_error={str(k_): v_ for k_, v_ in sep.items()},
        fock_builds=eng.nbuild + sum(f.eng.nbuild for f in frags), seconds=time.time() - t_start,
        timing=timing, n_rotations={names[c]: int((rcls == c).sum()) for c in range(3)}, nao=int(mol.nao),
    )
    with open(prefix + ".json", "w") as fh:
        json.dump(summary, fh, indent=1, default=float)
    log(f"wrote {prefix}.npz and {prefix}.json   ({time.time() - t_start:.0f} s)")
    return res, arr, frags


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--set", action="append", default=[], metavar="section.key=value",
                    help="override a config value (TOML syntax for the value)")
    ap.add_argument("--check", action="store_true", help="finite-difference checks; level 2 also for HF")
    a = ap.parse_args()
    run(load_config(a.config, a.set), check=a.check)
