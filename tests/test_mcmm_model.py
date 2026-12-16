"""The cluster model (rsfff.ff.mcmm.McmmModel): its construction-level guarantees, before any fit.

* a lone molecule: every intermolecular term and every environment latent is exactly zero, E = E_frag;
* forces are -dE/dR (central finite differences), with every head switched on;
* POL is the coupled solve's relaxation only: zero when the response is switched off.
"""
import json

import numpy as np
import pytest
import torch

from rsfff.ff.bonded import Molecule
from rsfff.ff.units import BOHR_ANG
from rsfff.ff.mcmm import Cluster, McmmConfig, McmmModel, SiteTable, collate_clusters

from test_mcmm_bridge import _electrical

torch.set_default_dtype(torch.float64)

WATER = np.array([[0.0, 0.0, 0.117], [-0.763, 0.0, -0.468], [0.763, 0.0, -0.468]])
H3O = np.array([[0.0, 0.0, 0.075], [0.941, 0.0, -0.201], [-0.470, 0.815, -0.201], [-0.470, -0.815, -0.201]])
OH = np.array([[0.0, 0.0, -0.107], [0.0, 0.0, 0.858]])


@pytest.fixture(scope="module")
def site_table(tmp_path_factory):
    def atoms(spec):
        return [{"element": el, "Z_number": zn, "q": q, "Z": zc, "shells": sh} for el, zn, q, zc, sh in spec]
    sp = {
        "h2o": atoms([("O", 8, -0.9, 5.2, [{"b": 2.36, "w": 1.0}]), ("H", 1, 0.45, 0.74, [{"b": 1.89, "w": 1.0}]),
                      ("H", 1, 0.45, 0.74, [{"b": 1.89, "w": 1.0}])]),
        "h3o+": atoms([("O", 8, -0.4, 7.5, [{"b": 2.84, "w": 1.0}])] + [("H", 1, 0.47, 0.87, [{"b": 2.3, "w": 1.0}])] * 3),
        "oh-": atoms([("O", 8, -1.4, 6.5, [{"b": 1.21, "w": 0.14}, {"b": 2.53, "w": 0.86}]),
                      ("H", 1, 0.43, 0.91, [{"b": 1.86, "w": 1.0}])]),
    }
    c6 = {"h2o|h2o": [[35.0, 2.6, 2.6], [2.6, 0.2, 0.2], [2.6, 0.2, 0.2]],
          "h3o+|h3o+": [[16.0] + [1.6] * 3] + [[1.6, 0.17, 0.17, 0.17]] * 3,
          "oh-|oh-": [[90.0, 17.0], [17.0, 3.3]]}
    p = tmp_path_factory.mktemp("sites") / "sites.json"
    p.write_text(json.dumps({"species": {k: {"atoms": v} for k, v in sp.items()}, "atom_C6": c6}))
    return SiteTable(p)


def _model(site_table, randomize=True, **over):
    frag, _ = _electrical(randomize=False)       # tables + random encoder; a physically sized response
    m = McmmModel(frag, site_table, McmmConfig(cg_rtol=1e-13, cg_atol=1e-15, cg_maxiter=500, **over))
    if randomize:
        g = torch.Generator().manual_seed(11)
        with torch.no_grad():
            for name, p in m.named_parameters():
                if not name.startswith("fragment.") or name.startswith(("fragment.dec.bond", "fragment.dec.angle")):
                    p.add_(0.2 * torch.randn(p.shape, generator=g))      # bonded readouts too: CT moves the energy
    return m


def _converged(out):
    n_iter, converged, pd_fail = out["solver"]
    assert bool(converged.all()) and not bool(pd_fail.any()), out["solver"]


def _mol(pos, q, shift=(0.0, 0.0, 0.0), seed=0):
    rng = np.random.default_rng(seed)
    n = len(pos)
    return Molecule(z=np.array([8] + [1] * (n - 1)), pos=pos + np.array(shift) + 0.05 * rng.normal(size=pos.shape),
                    bonds=np.array([[0, i] for i in range(1, n)]), charge=q)


def _clusters():
    return [
        Cluster([_mol(WATER, 0, seed=1), _mol(WATER, 0, (2.9, 0.1, 0.0), seed=2), _mol(WATER, 0, (0.3, 2.8, 0.4), seed=3)]),
        Cluster([_mol(OH, -1, seed=4), _mol(WATER, 0, (0.1, 0.2, 2.7), seed=5)]),
        Cluster([_mol(H3O, 1, seed=6), _mol(WATER, 0, (2.6, 0.0, -0.3), seed=7), _mol(WATER, 0, (-1.4, 2.3, -0.3), seed=8)]),
    ]


def test_lone_molecules_have_no_interaction(site_table):
    m = _model(site_table)
    cb = collate_clusters([Cluster([_mol(p, q, seed=k)]) for k, (p, q) in enumerate(((WATER, 0), (H3O, 1), (OH, -1)))])
    m.set_statistics(collate_clusters(_clusters()))
    e, f, out = m.energy_forces(cb)
    for name, v in out["terms"].items():
        assert v.abs().max() == 0, name
    assert out["env_latent"].abs().max() == 0
    torch.testing.assert_close(e, out["fragment_energy"], atol=0, rtol=0)
    pos = cb.positions.detach().requires_grad_(True)
    eb = m.fragment(cb.mol, pos, electrical=False)["energy"]
    (gb,) = torch.autograd.grad(eb.sum(), pos)
    torch.testing.assert_close(f, -gb * BOHR_ANG, atol=1e-12, rtol=0)


def test_terms_are_nonzero_in_clusters(site_table):
    m = _model(site_table)
    cb = collate_clusters(_clusters())
    m.set_statistics(cb)
    out = m(cb)
    _converged(out)
    for name, v in out["terms"].items():
        assert bool((v.abs() > 1e-6).all()), name
    assert bool((out["terms"]["pol"] < 0).all())
    assert out["env_latent"].abs().max() > 0


def test_forces_are_energy_derivatives(site_table):
    m = _model(site_table)
    cb = collate_clusters(_clusters())
    m.set_statistics(cb)
    e, f, out = m.energy_forces(cb)
    _converged(out)
    pos0 = cb.positions.detach().clone()
    h = 3e-5                                           # central-difference error ~ h^2: ~1e-8 here
    rng = np.random.default_rng(0)
    for a in rng.choice(pos0.shape[0], 6, replace=False):
        for k in range(3):
            d = torch.zeros_like(pos0)
            d[a, k] = h
            ep = m(cb, pos0 + d)["energy"].sum()
            em = m(cb, pos0 - d)["energy"].sum()
            fd = -(ep - em) / (2 * h) * BOHR_ANG       # Hartree / bohr
            assert abs(float(fd - f[a, k])) < 1e-7 * max(1.0, abs(float(fd))), (a, k, float(fd), float(f[a, k]))


def test_pol_vanishes_without_response(site_table):
    m = _model(site_table, randomize=False)
    cb = collate_clusters(_clusters())
    m.set_statistics(cb)
    out = m(cb)
    _converged(out)
    assert bool((out["terms"]["pol"] < 0).all())
    m.fragment.response_parameters = _rigid(m.fragment.response_parameters)
    out = m(cb)
    torch.testing.assert_close(out["terms"]["pol"], torch.zeros(cb.n_frames), atol=1e-14, rtol=0)


def _rigid(fn):
    """The bonded response with every channel closed: no flow, no atomic dipole or quadrupole response."""
    def wrapped(*a, **k):
        p = fn(*a, **k)
        p.compliance = torch.zeros_like(p.compliance)
        p.alpha = torch.zeros_like(p.alpha)
        p.c_quad = torch.zeros_like(p.c_quad)
        return p
    return wrapped
