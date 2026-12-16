r"""From the bonded model's response sector (:mod:`rsfff.ff.bonded.response`) to the coupled solve's parameters
(:class:`rsfff.ff.response.ResponseParameters`, solved by :func:`rsfff.ff.polarization.coupled_response`).

The two describe the same on-site functional in different conventions:

=======================  =====================================================  =========================================
quantity                 bonded (``ff.bonded.response``)                        coupled solve (``ff.coupled_solve``)
=======================  =====================================================  =========================================
positions                bohr, about the frame origin                           Angstrom
charge flow              ``q = q0 + B p``, +1 on ``bonds[:, 1]``                +1 on ``bond_index[0]``
electronegativity        per bond ``dchi`` (and/or per atom ``chi``)            per atom ``chi``
second moment            primitive Cartesian ``m2`` about the atom (with trace) Buckingham ``Theta``, spherical (5)
quadrupole response      ``-1/4 c G_T : G_T``, isotropic ``c``                  ``C`` on the spherical ``Theta``
=======================  =====================================================  =========================================

**Zero-response form** (film's construction): the coupled solve gets ``q0 = q_perm`` (the bonded zero-field charges)
and ``chi = -eta q_perm``, so the on-site charge drive ``chi + eta q0`` vanishes and an isolated molecule's charges
stay at ``q_perm``; the dipole and quadrupole sectors use the direct ``mu0`` / ``quad0`` form. The charge-flow
response around ``q_perm`` depends on ``eta`` and the compliances only, so it is the bonded one exactly, and no
``dchi`` is needed. The on-site energy of the permanent state, ``-1/2 sum eta q_perm^2``, is not a physical energy;
the cluster model subtracts the same functional at zero response, so it never reaches E.

**Quadrupoles.** ``Theta = 3/2 (m2 - tr(m2)/3 I)`` (Buckingham), which interacts with a field gradient as
``-1/3 Theta : G = -1/2 m2 : G`` for a traceless ``G``; the trace never interacts with a harmonic potential.
The coupled solve's quadrupole sector, minimized against ``g = dE/dTheta_s = -1/3 D^T vec(G)`` (``D`` the spherical
-> Cartesian map, ``D^T D = 3/2 I_5``), gives ``-1/2 g^T C g``; ``C = kappa I_5`` makes that ``-kappa |G_T|^2 / 12``,
so ``kappa = 3 c``.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ..bonded.response import ResponseParameters as BondedResponse, ResponseSolution
from ..multipole import cartesian_to_spherical_quadrupole
from ..response import ResponseParameters

__all__ = ["CoupledInputs", "buckingham_spherical", "coupled_inputs", "CQUAD_FROM_C"]

#: isotropic quadrupole polarizability: coupled-solve ``C = CQUAD_FROM_C * c_quad`` (module docstring)
CQUAD_FROM_C = 3.0


def buckingham_spherical(m2: torch.Tensor) -> torch.Tensor:
    """(N, 3, 3) primitive second moments -> (N, 5) spherical Buckingham quadrupoles."""
    m2 = 0.5 * (m2 + m2.transpose(-1, -2))
    eye = torch.eye(3, dtype=m2.dtype, device=m2.device)
    traceless = m2 - m2.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None] / 3.0 * eye
    return cartesian_to_spherical_quadrupole(1.5 * traceless)


@dataclass
class CoupledInputs:
    """Everything :func:`rsfff.ff.polarization.coupled_response` needs from the fragments."""

    params: ResponseParameters
    bond_index: torch.Tensor       # (2, Nb) flow channels, the coupled solve's orientation
    bond_batch: torch.Tensor       # (Nb,) frame of each channel
    q_perm: torch.Tensor           # (N,) the permanent (zero-field) charges


def coupled_inputs(p: BondedResponse, sol: ResponseSolution, bonds: torch.Tensor, bond_mol: torch.Tensor,
                   frame_of_mol: torch.Tensor, z: torch.Tensor, b: torch.Tensor) -> CoupledInputs:
    """The coupled solve's parameters for molecules whose bonded response is ``p`` (solved: ``sol``).

    ``bonds`` (2, Nb) is the bonded topology's ``bond_index`` (the rows given to :func:`bonded.response.response`
    transposed); ``bond_mol`` (Nb,) the molecule of each bond; ``frame_of_mol`` (M,) the cluster frame of each
    molecule; ``z`` / ``b`` (N,) the penetration core charges and Slater exponents.
    """
    q = sol.charges
    n = q.shape[0]
    if p.compliance is not None and p.eta is not None and bonds.shape[1]:
        eta, s = p.eta, p.compliance
        bond_index = bonds.flip(0)                           # +1 on the bonded model's second atom
    else:                                                    # no charge flow: a rigid charge on every atom
        eta = p.eta if p.eta is not None else torch.ones_like(q)
        s = q.new_zeros(0)
        bond_index = bonds.new_zeros(2, 0)
    mu0 = p.mu0 if p.mu0 is not None else (q.new_zeros(n, 3) if p.alpha is not None else None)
    quad0 = buckingham_spherical(p.m2) if p.m2 is not None else (q.new_zeros(n, 5) if p.c_quad is not None else None)
    cquad = None if p.c_quad is None else CQUAD_FROM_C * p.c_quad
    rp = ResponseParameters(
        chi=-eta * q, eta=eta, q0=q, compliance=s,
        chivec=None, alpha=p.alpha, chiquad=None, cquad=cquad,
        z=z, b=b, mu0=mu0, quad0=quad0,
    )
    bond_batch = frame_of_mol[bond_mol] if bond_index.shape[1] else bonds.new_zeros(0)
    return CoupledInputs(params=rp, bond_index=bond_index, bond_batch=bond_batch, q_perm=q)
