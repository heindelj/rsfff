"""rsfff.qcgen.hier_engine: the VV10 split, the response with VV10, density fitting, and GPU against CPU.

Small and fast: Li+ F- in def2-SVP with small grids. The GPU test runs only where gpu4pyscf and a device are present.
"""

import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")

from rsfff.qcgen import hier_engine as he
from rsfff.qcgen.backend import make_mol

M = dict(xc="wb97m-v", basis="def2-svp", ecp="", nlc=True, density_fit=True, auxbasis="autoaux", xc_grid=[99, 590],
         nlc_grid=[50, 194], backend="cpu", conv_tol=1e-11, max_memory=2000)
SYMS, X = ["Li", "F"], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.9]]
CHARGES = [1, -1]


def _fragments(m):
    out = []
    for s, q in zip(SYMS, CHARGES):
        eng = he.Engine(make_mol([s], [[0, 0, 0]], charge=q, basis=m["basis"], ecp=None), m)
        r = eng.scf()
        nocc = eng.mol.nelectron // 2
        out.append(dict(C=r["mo_coeff"][:, :nocc], V=r["mo_coeff"][:, nocc:nocc + 6]))
    return out


@pytest.fixture(scope="module")
def pair():
    """The frozen pair: engine, a rotation space (valence -> a few virtuals of the own fragment), its state."""
    frs = _fragments(M)
    eng = he.Engine(make_mol(SYMS, X, charge=0, basis=M["basis"], ecp=None), M)
    sl = eng.mol.aoslice_by_atom()[:, 2:]
    occ, tar, of, tf = [], [], [], []
    for k, fr in enumerate(frs):
        C, T = np.zeros((eng.mol.nao, fr["C"].shape[1])), np.zeros((eng.mol.nao, fr["V"].shape[1]))
        C[sl[k, 0]:sl[k, 1]], T[sl[k, 0]:sl[k, 1]] = fr["C"], fr["V"]
        occ.append(C), tar.append(T)
        of += [k] * C.shape[1]
        tf += [k] * T.shape[1]
    mask = np.array(tf)[:, None] == np.array(of)[None, :]
    sp = he.Space(eng, np.concatenate(occ, 1), np.concatenate(tar, 1), mask)
    st = sp.state()
    st["F"] = eng.fock(st["D"])[0]
    return eng, sp, st


def test_aux_is_per_element():
    a = he.aux_basis("autoaux", ["Li", "F"], "def2-svp")
    b = he.aux_basis("autoaux", ["F", "Na"], "def2-svp")
    assert a["F"] == b["F"]


def test_hessian_matches_finite_differences(pair):
    """K v (J - K/2 + f_xc + f_nlc at the frozen state) against central differences of the gradient. The meta-GGA
    kernel on a finite grid leaves a few 1e-6 of relative noise (also without VV10), hence the tolerance."""
    eng, sp, st = pair
    rng = np.random.default_rng(0)
    v = rng.standard_normal(sp.n)
    v /= np.linalg.norm(v)
    Kv = sp.hess_vec(st, v[:, None], eng.resp(sp.orthonormal_occupied(st), "full"))[:, 0]
    h = 1e-4
    fd = (sp.energy_gradient(h * v)[1] - sp.energy_gradient(-h * v)[1]) / (2 * h)
    assert np.abs(Kv - fd).max() < 2e-5 * np.abs(fd).max()


def test_vv10_kernel_matches_finite_differences(pair):
    """The VV10 part alone: K_nlc v against central differences of the gradient with F = v_nlc[D(theta)] (exact)."""
    eng, sp, st = pair
    rng = np.random.default_rng(1)
    v = rng.standard_normal(sp.n)
    v /= np.linalg.norm(v)
    _, vn = eng.vnlc(st["D"])
    _, Kn = sp.hess_vec_parts(st, v[:, None], eng.resp(sp.orthonormal_occupied(st), "full", parts=True), vn)

    def g(th):
        s = sp.state(th)
        return sp.gradient(s, eng.vnlc(s["D"])[1])
    h = 1e-4
    fd = (g(h * v) - g(-h * v)) / (2 * h)
    assert np.abs(Kn[:, 0] - fd).max() < 1e-5 * np.abs(fd).max()


def test_parts_sum_to_full(pair):
    eng, sp, st = pair
    V = np.eye(sp.n)[:, :5]
    C = sp.orthonormal_occupied(st)
    full = sp.hess_vec(st, V, eng.resp(C, "full"))
    _, vn = eng.vnlc(st["D"])
    both, nlc = sp.hess_vec_parts(st, V, eng.resp(C, "full", parts=True), vn)
    assert np.abs(both - full).max() < 1e-10
    assert np.abs(nlc).max() > 1e-8                       # the VV10 kernel is there


def test_vv10_part_is_full_minus_no_vv10(pair):
    """Fock matrix and Hessian columns without VV10 (an engine with nlc off) = full - VV10 part, same orbitals."""
    eng, sp, st = pair
    eng0 = he.Engine(eng.mol, dict(M, nlc=False))
    F, E = eng.fock(st["D"])
    F0, E0 = eng0.fock(st["D"])
    en, vn = eng.vnlc(st["D"])
    assert abs((E - en) - E0) < 1e-9
    assert np.abs((F - vn) - F0).max() < 1e-9
    V = np.eye(sp.n)[:, :4]
    C = sp.orthonormal_occupied(st)
    both, nlc = sp.hess_vec_parts(st, V, eng.resp(C, "full", parts=True), vn)
    st0 = dict(st, F=F0)
    sp0 = he.Space(eng0, sp.C0, sp.T, sp.mask)
    no = sp0.hess_vec(st0, V, eng0.resp(C, "full"))
    assert np.abs((both - nlc) - no).max() < 1e-8


GPU = pytest.mark.skipif(not he.have_gpu(), reason="needs gpu4pyscf and a CUDA device")


def _rel(a, b):
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))


@GPU
def test_gpu_matches_cpu(pair):
    """Same molecule, same method (and the same VV10 density cut, 1e-8): gpu4pyscf against pyscf."""
    eng, sp, st = pair
    g = he.Engine(eng.mol, dict(M, backend="gpu"))
    F, E = eng.fock(st["D"])
    Fg, Eg = g.fock(st["D"])
    assert abs(E - Eg) < 1e-8 and _rel(Fg, F) < 1e-8
    en, vn = eng.vnlc(st["D"])
    eg, vg = g.vnlc(st["D"])
    assert abs(en - eg) < 1e-10 and _rel(vg, vn) < 1e-8
    V = np.eye(sp.n)[:, :6]
    C = sp.orthonormal_occupied(st)
    Kc, Knc = sp.hess_vec_parts(st, V, eng.resp(C, "full", parts=True), vn)
    spg = he.Space(g, sp.C0, sp.T, sp.mask)
    Kg, Kng = spg.hess_vec_parts(dict(st, F=Fg), V, g.resp(C, "full", parts=True), vg)
    assert _rel(Kg, Kc) < 1e-8 and _rel(Kng, Knc) < 1e-8
    assert _rel(g.kx(st["D"]), eng.kx(st["D"])) < 1e-6
    assert _rel(g.xc(st["D"])[1], eng.xc(st["D"])[1]) < 1e-6


@GPU
def test_gpu_vv10_kernel_matches_finite_differences(pair):
    """gpu4pyscf's VV10 kernel against its own potential's finite differences, with the engine's density cut (1e-8, as
    pyscf; gpu4pyscf's default 1e-10 left 2.5 %)."""
    eng, *_ = pair
    g = he.Engine(eng.mol, dict(M, backend="gpu"))
    _, sp0, _ = pair
    sp = he.Space(g, sp0.C0, sp0.T, sp0.mask)
    st = sp.state()
    st["F"] = g.fock(st["D"])[0]
    rng = np.random.default_rng(1)
    v = rng.standard_normal(sp.n)
    v /= np.linalg.norm(v)
    _, vn = g.vnlc(st["D"])
    _, Kn = sp.hess_vec_parts(st, v[:, None], g.resp(sp.orthonormal_occupied(st), "full", parts=True), vn)

    def grad(th):
        s = sp.state(th)
        return sp.gradient(s, g.vnlc(s["D"])[1])
    h = 1e-4
    fd = (grad(h * v) - grad(-h * v)) / (2 * h)
    assert _rel(Kn[:, 0], fd) < 1e-5


def test_pcg_solve_matches_dense():
    """frozen_split._solve_pcg (e4 without the stiffness matrix) against a dense solve, with a missing mode."""
    from rsfff.qcgen import frozen_split as fs
    rng = np.random.default_rng(3)
    n, nb = 40, 8
    A = rng.standard_normal((n, n))
    K = A @ A.T / n + 2 * np.eye(n)
    Kn = 0.05 * (K + K.T) / 2                         # a small "VV10 part"
    for Km in (K, Kn):
        Km[5, :] = Km[:, 5] = 0.0                     # a mode that does not exist
    K[5, 5] = 0.0
    Kon = np.zeros_like(K)
    for i in range(0, n, nb):
        Kon[i:i + nb, i:i + nb] = K[i:i + nb, i:i + nb]
    d, dn = rng.standard_normal(n), rng.standard_normal(n)
    d[5] = dn[5] = 0.0
    r = fs._solve_pcg(lambda V: (K @ V, Kn @ V), d, dn, Kon, Kon - Kn * (Kon != 0), rtol=1e-12)
    assert abs(r["e4_solve"] - fs._solve_e(K, d)) < 1e-8 * abs(fs._solve_e(K, d))
    assert abs(r["e4_novv10_solve"] - fs._solve_e(K - Kn, dn)) < 1e-8 * abs(fs._solve_e(K - Kn, dn))
    assert r["k4_positive"] and r["x"][5] == 0.0
