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

With VV10 on (the full functional) the partition above is that of the energy without VV10, at the same densities,
and the VV10 energy is reported beside it::

    frozen = frozen_novv10 + vv10,   vv10 = vv10_nadd + vv10_orth + vv10_grid
    vv10_nadd   E_nlc[D_sum] - sum_A E_nlc[D_A]       (the free densities: dispersion-like)
    vv10_orth   E_nlc[D_0] - E_nlc[D_sum]             (what the Pauli deformation changes)
    vv10_grid   sum_A (E_nlc[D_A] on the cluster's grid - on the fragment's own)

All energies are in kJ/mol. :func:`split` does one set of sites; :func:`frame_record` does a cluster and every pair of
it at the cluster's coordinates (the pair values are training targets of their own, and ``mb_<piece>`` = cluster - sum of
pairs is the strictly many-body part), and returns the level-4 drive of the cluster and of the pairs from the same Fock
builds in the format of ``scripts/hierarchy/cluster_targets.py --drive-only``. :func:`write_record` / :func:`read_record`
keep one ``<name>.json`` (scalars) and ``<name>.npz`` (drive targets) per frame.

One fragment per atom for now (the monomer files are those of atomic ions and noble gases).

Backend: the molecule comes from :func:`rsfff.qcgen.backend.make_mol` (def2 ECPs by basis name); the Fock builds, the
exchange and exchange-correlation pieces and the response go through :class:`rsfff.qcgen.hier_engine.Engine`, on the
CPU or the GPU as the method block's ``backend`` says (``"auto"``: the GPU when there is one). The ECP cross term uses
pyscf's ECP integrals on the host either way.

The level-4 targets: the drive ``d`` (and its VV10 part ``d_vv10``) always; with ``stiffness`` also the exact
stiffness ``K4 = Pm^T K Pm`` and its VV10 part, one response build per mode, for the cluster and every pair, in the
format of ``scripts/hierarchy/cluster_targets.py`` (K4, K_pairsum, K_mb, e4, ...).
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np
import scipy.linalg as sla

from . import hier_engine as he
from .backend import make_mol

KJ = 2625.499639
PIECES = ("frozen", "es", "ecp", "x", "orthjk", "jk2", "s_xc", "xc_nadd", "dvx", "xc2", "j2", "k2", "grid",
          "frozen_novv10", "vv10", "vv10_nadd", "vv10_orth", "vv10_grid")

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
                ncore=int(z["ncore"]), Pi_inv=z["Pi_inv"], labels=[str(l) for l in z["mode_label"]],
                E_nlc=float(z["energy_vv10"]) if "energy_vv10" in z.files else 0.0,
                Pi_inv_vv10=z["Pi_inv_vv10"] if "Pi_inv_vv10" in z.files else np.zeros_like(z["Pi_inv"]))


# ---------------------------------------------------------------------------
# one molecule: Fock builds and the pieces of the functional
# ---------------------------------------------------------------------------
def _engine(symbols, coords_ang, charge, method):
    m = he.method(method)
    mol = make_mol(symbols, coords_ang, charge=charge, basis=m["basis"], ecp="auto" if m.get("ecp") else None)
    mol.max_memory = m["max_memory"]
    return he.Engine(mol, m)


_MONO_XC: dict = {}


def _mono_exc(X, method):
    """Semilocal Exc of the free fragment on its own grid (what its stored energy contains)."""
    m = he.method(method)
    key = (X["sym"], m["xc"], m["basis"], tuple(m.get("xc_grid") or ()), m.get("grid_level", 4))
    if key not in _MONO_XC:
        eng = _engine([X["sym"]], [(0.0, 0.0, 0.0)], X["q"], m)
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


def _space(eng, sides, sl, C0):
    """The polarization rotations of the frozen state (valence -> own targets) and the mode matrix Pm (theta = Pm m)."""
    nao = eng.mol.nao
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
    mask = (t_frag[:, None] == occ_frag[None, :]) & occ_val[None, :]
    space = he.Space(eng, C0, np.concatenate(tar, axis=1), mask)
    rf = t_frag[space.tidx]
    off = np.concatenate([[0], np.cumsum([X["Bm"].shape[1] for X in sides])])
    Pm = np.zeros((space.n, off[-1]))
    for k, X in enumerate(sides):
        Pm[rf == k, off[k]:off[k + 1]] = X["Bm"]
    return space, Pm, off


def split(method, sides, coords_ang, with_drive=False, stiffness=False):
    """The pieces (kJ/mol) of one set of sites. With ``with_drive`` also the level-4 targets (atomic units): a dict with
    d, d_vv10, off, and with ``stiffness`` K4, K4_vv10 (symmetrized; one response build per mode)."""
    eng = _engine([X["sym"] for X in sides], coords_ang, sum(X["q"] for X in sides), method)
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
    # VV10: energies and potentials at the free, the summed and the frozen densities (zero when it is off)
    ens, vns = eng.vnlc(Dsum)
    en0, vn0 = eng.vnlc(D0)
    enA = [eng.vnlc(D)[0] for D in DA] if eng.do_nlc else [0.0] * len(sides)
    enA_own = sum(X.get("E_nlc", 0.0) for X in sides)
    # the partition of the energy without VV10, at the same densities
    Es_, E0_, Fs_ = Es - ens, E0 - en0, Fs - vns
    eA_ = sum(X["E"] for X in sides) - enA_own
    exc_s, v_s = eng.xc(Dsum)
    exc_0, _ = eng.xc(D0)
    xca = [eng.xc(D) for D in DA]
    KA = eng.kx(DA)
    x = -0.25 * (np.sum(Dsum * KA.sum(0)) - sum(np.sum(D * K) for D, K in zip(DA, KA)))
    xc_nadd = exc_s - sum(a[0] for a in xca)
    grid = sum(a[0] for a in xca) - sum(_mono_exc(X, method) for X in sides)
    ecp = _ecp_cross(mol, DA)
    second = E0_ - Es_ - np.sum(dD * Fs_)
    j2 = 0.5 * np.sum(dD * eng.j(dD))
    k2 = -0.25 * np.sum(dD * eng.kx(dD[None])[0])
    Mo = sinv - np.eye(len(sinv))
    dvx = 2.0 * np.sum(Mo * (C0.T @ np.concatenate([(v_s - a[1]) @ C for a, C in zip(xca, cols)], axis=1)))
    xc2 = second - j2 - k2
    vv10 = en0 - enA_own
    out = dict(frozen=E0 - sum(X["E"] for X in sides), frozen_novv10=E0_ - eA_,
               es=Es_ - eA_ - x - xc_nadd - grid - ecp, ecp=ecp, x=x, orthjk=np.sum(dD * Fs_) - dvx, jk2=j2 + k2,
               s_xc=xc_nadd + dvx + xc2, xc_nadd=xc_nadd, dvx=dvx, xc2=xc2, j2=j2, k2=k2, grid=grid,
               xc_tot=exc_0 - sum(a[0] for a in xca),
               vv10=vv10, vv10_nadd=ens - sum(enA), vv10_orth=en0 - ens, vv10_grid=sum(enA) - enA_own)
    out = {k: float(v) * KJ for k, v in out.items()}
    if not with_drive:
        return out
    space, Pm, off = _space(eng, sides, sl, C0)
    st = space.state()
    st["F"] = F0
    t = dict(off=off, d=Pm.T @ space.gradient(st, F0), d_vv10=Pm.T @ space.gradient(st, vn0))
    if stiffness == "solve":
        resp = eng.resp(space.orthonormal_occupied(st), "full", parts=True)
        Kon = sla.block_diag(*[X["Pi_inv"] for X in sides])
        Konv = sla.block_diag(*[X["Pi_inv_vv10"] for X in sides])

        def op(V):                                     # (K4 V, K4_vv10 V) for the columns of V, mode space
            Kf, Kn = space.hess_vec_parts(st, Pm @ V, resp, vn0)
            return Pm.T @ Kf, Pm.T @ Kn
        t.update(_solve_pcg(op, t["d"], t["d"] - t["d_vv10"], Kon, Kon - Konv))
    elif stiffness:
        resp = eng.resp(space.orthonormal_occupied(st), "full", parts=True)
        Kf, Kn = space.hess_vec_parts(st, Pm, resp, vn0)
        K4, K4n = Pm.T @ Kf, Pm.T @ Kn
        t.update(K4=0.5 * (K4 + K4.T), K4_vv10=0.5 * (K4n + K4n.T))
    return out, t


def _solve_pcg(op, d, d_nv, Kon, Kon_nv, rtol=1e-6, maxiter=300):
    """x = K4^-1 d and x_nv = (K4 - K4_vv10)^-1 d_nv by conjugate gradients, both at once (one pair of response builds
    per iteration: ``op`` gives (K4 V, K4_vv10 V)), preconditioned with the on-site blocks (K_on, its no-VV10 part).
    The cost of a frame's level-4 energy without its stiffness matrix: ~30-60 builds instead of one per mode.
    Non-positive curvature (p^T K p <= 0: the frozen state unstable along p) stops that solve and is reported."""
    keep = np.abs(np.diag(Kon)) > 1e-12                # the modes that exist (He: no quadrupole / octupole)
    idx = np.nonzero(keep)[0]
    n = len(d)
    Minv = [np.linalg.inv(K[np.ix_(idx, idx)]) for K in (Kon, Kon_nv)]
    b = [d[idx], d_nv[idx]]
    x = [np.zeros(len(idx)), np.zeros(len(idx))]
    r = [b[0].copy(), b[1].copy()]
    z = [Minv[k] @ r[k] for k in range(2)]
    p = [z[k].copy() for k in range(2)]
    rz = [r[k] @ z[k] for k in range(2)]
    nb = [np.linalg.norm(b[k]) or 1.0 for k in range(2)]
    live, iters, curv = [True, True], [0, 0], [None, None]
    for it in range(maxiter):
        act = [k for k in range(2) if live[k]]
        if not act:
            break
        V = np.zeros((n, len(act)))
        for j, k in enumerate(act):
            V[idx, j] = p[k]
        Kf, Kn = op(V)
        for j, k in enumerate(act):
            Ap = (Kf[:, j] if k == 0 else Kf[:, j] - Kn[:, j])[idx]
            pAp = p[k] @ Ap
            c = pAp / (p[k] @ p[k])
            curv[k] = c if curv[k] is None else min(curv[k], c)
            if pAp <= 0:
                live[k] = False
                continue
            a = rz[k] / pAp
            x[k] += a * p[k]
            r[k] -= a * Ap
            iters[k] = it + 1
            if np.linalg.norm(r[k]) < rtol * nb[k]:
                live[k] = False
                continue
            z[k] = Minv[k] @ r[k]
            rz_new = r[k] @ z[k]
            p[k] = z[k] + (rz_new / rz[k]) * p[k]
            rz[k] = rz_new
    X = [np.zeros(n), np.zeros(n)]
    for k in range(2):
        X[k][idx] = x[k]
    res = [float(np.linalg.norm(r[k]) / nb[k]) for k in range(2)]
    return dict(x=X[0], x_novv10=X[1], e4_solve=-0.5 * float(d @ X[0]) * KJ, e4_novv10_solve=-0.5 * float(d_nv @ X[1]) * KJ,
                cg_iters=iters, cg_residual=res, cg_min_curvature=[float(c) if c is not None else None for c in curv],
                k4_positive=bool(min(c for c in curv if c is not None) > 0))


def _min_eig(K):
    """The lowest eigenvalue of K scaled to unit diagonal (D^-1/2 K D^-1/2, symmetrized, on the modes that exist):
    1 for uncoupled modes, -> 0 as the frozen state goes unstable along some mode (a field strong enough to pull
    charge across, as next to a sheet of same-sign ions); e4 means nothing at or below 0."""
    keep = np.abs(np.diag(K)) > 1e-12
    Kk = 0.5 * (K + K.T)[np.ix_(keep, keep)]
    g = 1 / np.sqrt(np.abs(np.diag(Kk)))
    return float(np.linalg.eigvalsh(Kk * np.outer(g, g))[0])


def _solve_e(K, d):
    """Level-4 energy -1/2 d^T K^-1 d in kJ/mol, on the modes that exist (He has no quadrupole / octupole modes)."""
    keep = np.abs(np.diag(K)) > 1e-12
    return -0.5 * float(d[keep] @ np.linalg.solve(K[np.ix_(keep, keep)], d[keep])) * KJ


# ---------------------------------------------------------------------------
# one frame: the cluster and its pairs
# ---------------------------------------------------------------------------
def frame_record(species_dir, symbols, coords_ang, drive=True, pairs=True, set_name="m22i", method=None, species=None,
                 stiffness=False):
    """``(summary, arrays)`` of one frame.

    summary (JSON-able): symbols, coords, n, the cluster's pieces, ``mb_<piece>`` and ``pairs`` (a list of
    ``{i, j, <pieces>}``) when ``pairs``, the method, backend and wall time. arrays: with ``drive``, the fields of
    ``cluster_targets.py`` (symbols, coords, off, K_on, d, d_pair, d_pairsum, d_mb, frozen (Hartree), has_stiffness,
    labels) and their VV10 parts (``<field>_vv10``); with ``stiffness`` also K4, K_pairsum, K_mb, e4, e4_pairs,
    e4_pair_drive, e4_pair_stiffness and K4_vv10, K_on_vv10, K_pairsum_vv10, K_mb_vv10, e4_novv10; the summary then
    carries k4_min_eig (``_min_eig``), the check that e4 is defined. ``stiffness="solve"``: no stiffness matrix, e4 and
    e4_novv10 by conjugate gradients (``_solve_pcg``; arrays x = K4^-1 d, x_novv10), the summary cg_iters, cg_residual,
    cg_min_curvature and k4_positive; pairs then carry no stiffness.
    ``d_pair`` / ``d_mb`` / ``K_pairsum`` need ``pairs``.
    """
    import scipy.linalg as sla

    t0 = time.time()
    method = he.method(method or load_method(species_dir))
    solve = stiffness == "solve" and drive             # e4 by CG, no stiffness matrix (the large test frames)
    stiffness = bool(stiffness and drive) and not solve
    species = species if species is not None else {}
    for s in set(symbols):
        if s not in species:
            species[s] = load_species(species_dir, s, set_name)
    sides = [species[s] for s in symbols]
    coords = np.asarray(coords_ang, float).reshape(-1, 3)
    n = len(sides)
    c = split(method, sides, coords, with_drive=drive, stiffness="solve" if solve else stiffness)
    c, t = c if drive else (c, None)
    summary = dict(symbols=list(symbols), coords=coords.tolist(), n=n, **c)
    arrays = {}
    if drive:
        off = t["off"]
        N, nmax = int(off[-1]), int(np.diff(off).max())
        arrays = dict(symbols=np.array(symbols), coords=coords, off=off, K_on=sla.block_diag(*[X["Pi_inv"] for X in sides]),
                      K_on_vv10=sla.block_diag(*[X["Pi_inv_vv10"] for X in sides]), d=t["d"], d_vv10=t["d_vv10"],
                      frozen=c["frozen"] / KJ, frozen_novv10=c["frozen_novv10"] / KJ, has_stiffness=stiffness,
                      labels=np.array([l for X in sides for l in X["labels"]]))
        if stiffness:
            arrays.update(K4=t["K4"], K4_vv10=t["K4_vv10"])
        if solve:
            arrays.update(x=t["x"], x_novv10=t["x_novv10"], e4=t["e4_solve"], e4_novv10=t["e4_novv10_solve"])
        d_pair, d_pair_v = np.zeros((n, n, nmax)), np.zeros((n, n, nmax))
        d_sum, d_sum_v = np.zeros(N), np.zeros(N)
        K_sum, K_sum_v = np.zeros((N, N)), np.zeros((N, N))
    if pairs and n > 2:
        ps, plist = {k: 0.0 for k in c}, []
        for u, v in itertools.combinations(range(n), 2):
            p = split(method, [sides[u], sides[v]], coords[[u, v]], with_drive=drive, stiffness=stiffness)
            if drive:
                p, tp = p
                po = tp["off"]
                gl = [np.arange(off[u], off[u + 1]), np.arange(off[v], off[v + 1])]
                lo = [np.arange(po[0], po[1]), np.arange(po[1], po[2])]
                for w_, (a, b) in enumerate(((u, v), (v, u))):
                    d_pair[a, b, :len(lo[w_])] = tp["d"][lo[w_]]
                    d_pair_v[a, b, :len(lo[w_])] = tp["d_vv10"][lo[w_]]
                    d_sum[gl[w_]] += tp["d"][lo[w_]]
                    d_sum_v[gl[w_]] += tp["d_vv10"][lo[w_]]
                if stiffness:
                    Kon = sla.block_diag(sides[u]["Pi_inv"], sides[v]["Pi_inv"])
                    Konv = sla.block_diag(sides[u]["Pi_inv_vv10"], sides[v]["Pi_inv_vv10"])
                    Kp, Kpv = tp["K4"] - Kon, tp["K4_vv10"] - Konv
                    for w_ in range(2):
                        for x_ in range(2):
                            K_sum[np.ix_(gl[w_], gl[x_])] += Kp[np.ix_(lo[w_], lo[x_])]
                            K_sum_v[np.ix_(gl[w_], gl[x_])] += Kpv[np.ix_(lo[w_], lo[x_])]
            plist.append(dict(i=u, j=v, **p))
            for k in ps:
                ps[k] += p[k]
        summary.update({f"mb_{k}": c[k] - ps[k] for k in c}, pairs=plist)
    elif drive and n == 2:
        d_pair[0, 1, :off[1]], d_pair[1, 0, :off[2] - off[1]] = t["d"][:off[1]], t["d"][off[1]:]
        d_pair_v[0, 1, :off[1]], d_pair_v[1, 0, :off[2] - off[1]] = t["d_vv10"][:off[1]], t["d_vv10"][off[1]:]
        d_sum, d_sum_v = t["d"].copy(), t["d_vv10"].copy()
        if stiffness:
            K_sum, K_sum_v = t["K4"] - arrays["K_on"], t["K4_vv10"] - arrays["K_on_vv10"]
    if drive and (pairs or n == 2):
        arrays.update(d_pair=d_pair, d_pairsum=d_sum, d_mb=t["d"] - d_sum,
                      d_pair_vv10=d_pair_v, d_pairsum_vv10=d_sum_v, d_mb_vv10=t["d_vv10"] - d_sum_v)
        if stiffness:
            K4, Kon = t["K4"], arrays["K_on"]
            arrays.update(K_pairsum=K_sum, K_mb=K4 - Kon - K_sum, K_pairsum_vv10=K_sum_v,
                          K_mb_vv10=t["K4_vv10"] - arrays["K_on_vv10"] - K_sum_v,
                          e4=_solve_e(K4, t["d"]), e4_pairs=_solve_e(Kon + K_sum, d_sum),
                          e4_pair_drive=_solve_e(K4, d_sum), e4_pair_stiffness=_solve_e(Kon + K_sum, t["d"]))
    if solve:
        summary.update(e4=t["e4_solve"], e4_novv10=t["e4_novv10_solve"], cg_iters=t["cg_iters"],
                       cg_residual=t["cg_residual"], cg_min_curvature=t["cg_min_curvature"], k4_positive=t["k4_positive"])
    if stiffness:
        arrays.setdefault("e4", _solve_e(t["K4"], t["d"]))
        arrays["e4_novv10"] = _solve_e(t["K4"] - t["K4_vv10"], t["d"] - t["d_vv10"])
        summary.update(e4=arrays["e4"], e4_novv10=arrays["e4_novv10"], k4_min_eig=_min_eig(t["K4"]))
    summary.update(method={k: method[k] for k in ("xc", "basis", "grid_level", "nlc", "density_fit", "auxbasis", "xc_grid",
                                                   "nlc_grid") if k in method},
                   backend=he.resolve_backend(method["backend"]), set=set_name, stiffness="solve" if solve else stiffness,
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
