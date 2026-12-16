"""The bridge from the bonded response sector to the coupled solve (rsfff.ff.mcmm.bridge).

An isolated molecule in a uniform field F and field gradient G, solved by the coupled solve with the bridged
parameters, must reproduce the bonded model's closed form ``dE = -h.M0 - 1/2 h.P.h`` exactly: charges, dipole,
quadrupole and every response block (flow, atomic alpha, quadrupole polarizability) in one comparison.
"""
import pytest
import torch

from rsfff.ff.external import ExternalSources, external_potential
from rsfff.ff.mcmm import coupled_inputs
from rsfff.ff.polarization import coupled_response

from test_bonded_model import build

torch.set_default_dtype(torch.float64)

FULL = dict(charges="sqe", dipoles=True, quadrupoles=True, polarizability="anisotropic", quadrupole_polarizability=True)


def _electrical(**over):
    m, b = build(**{**FULL, **over})
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        m.tables.atom.add_(0.3 * torch.randn(m.tables.atom.shape, generator=g))
        m.tables.link.add_(0.3 * torch.randn(m.tables.link.shape, generator=g))
    return m, b


def _solve(ci, b, F, G):
    """Coupled-solve energy of every molecule (each its own frame) in uniform F, G about the coordinate origin."""
    M = b.n_mol
    pos = b.positions
    ext = ExternalSources(field=F, field_gradient=G)
    rp = ci.params
    ext_m, ext_c = external_potential(ext, pos, b.mol_idx, M, rp.b, rp.z, 2)
    none = torch.zeros(2, 0, dtype=torch.long)
    lvl = coupled_response(rp, positions=pos, batch_idx=b.mol_idx, n_systems=M, bond_index=ci.bond_index,
                           bond_batch=ci.bond_batch, pair_index=none, gate=pos.new_zeros(0), max_rank=2,
                           ext_m=ext_m, rtol=1e-13, atol=1e-15, maxiter=500)
    assert bool(lvl.converged.all())
    return lvl.energy + ext_c, lvl


@pytest.mark.parametrize("over", [{}, dict(polarizability="isotropic"), dict(quadrupole_polarizability=False)])
def test_isolated_molecule_in_uniform_field_matches_bonded_closed_form(over):
    m, b = _electrical(**over)
    with torch.no_grad():
        sol = m.electrical(b)
        ef, z = m._encode(b, b.positions, False)
        p = m.response_parameters(b, ef, z)
    N, M = b.z.numel(), b.n_mol
    ci = coupled_inputs(p, sol, b.topo.bond_index, b.topo.bond_frag, torch.arange(M), torch.ones(N), torch.full((N,), 2.0))
    g = torch.Generator().manual_seed(3)
    F = 0.01 * torch.randn(M, 3, generator=g)
    G = 0.01 * torch.randn(M, 3, 3, generator=g)
    G = 0.5 * (G + G.transpose(1, 2))
    G = G - G.diagonal(dim1=1, dim2=2).sum(-1)[:, None, None] / 3 * torch.eye(3)
    e0, lvl0 = _solve(ci, b, torch.zeros(M, 3), torch.zeros(M, 3, 3))
    e1, _ = _solve(ci, b, F, G)
    torch.testing.assert_close(lvl0.charges, sol.charges, atol=1e-12, rtol=0)      # isolated: stays permanent
    torch.testing.assert_close(e1 - e0, sol.energy(F, G), atol=1e-12, rtol=1e-9)
    # each block on its own: a field only, a gradient only
    for f, gg in ((F, torch.zeros_like(G)), (torch.zeros_like(F), G)):
        torch.testing.assert_close(_solve(ci, b, f, gg)[0] - e0, sol.energy(f, gg), atol=1e-12, rtol=1e-9)
