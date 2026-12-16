"""Per-site constants of the cluster model, one row per atom type (element, molecule charge): H2O, H3O+, OH-.

From the stage-0c site table (research/mcmm ``data/stage0/site_table/site_table_v2.json``): the penetration core
charge ``Z`` and the frozen valence shells (exponents and populations) of each site, its charge at the monomer
minimum, and the per-atom C6 (the molecular coefficient split by the fitted site polarizabilities). The Pauli
amplitudes and ranges and the dispersion damping start from the element priors of :mod:`rsfff.ff.pauli` and
:mod:`rsfff.ff.dispersion`; each of those carries a learnable log deviation per type, zero at start.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from ..dispersion import DEFAULT_C6_PRIOR
from ..pauli import DEFAULT_PAULI_DIPOLE_SCALE, DEFAULT_PAULI_PRIOR, DEFAULT_PAULI_QUAD_SCALE

__all__ = ["SPECIES_OF_CHARGE", "SiteTable"]

SPECIES_OF_CHARGE = {0: "h2o", 1: "h3o+", -1: "oh-"}
MAX_SHELLS = 2


class SiteTable(nn.Module):
    """``type_index(z, mol_charge)`` and the per-type tensors (atomic units)."""

    def __init__(self, path: str | Path):
        super().__init__()
        d = json.loads(Path(path).read_text())
        types, rows = [], []
        for charge, sp in SPECIES_OF_CHARGE.items():
            atoms = d["species"][sp]["atoms"]
            pair = d["atom_C6"][f"{sp}|{sp}"]
            seen = set()
            for k, a in enumerate(atoms):
                if a["Z_number"] in seen:
                    continue
                seen.add(a["Z_number"])
                types.append((int(a["Z_number"]), charge))
                rows.append((a, pair[k][k]))
        self.types = types
        T = len(types)
        f = lambda xs: torch.tensor(xs, dtype=torch.float64)
        sb, sw = torch.ones(T, MAX_SHELLS, dtype=torch.float64), torch.zeros(T, MAX_SHELLS, dtype=torch.float64)
        for t, (a, _) in enumerate(rows):
            for s, sh in enumerate(a["shells"][:MAX_SHELLS]):
                sb[t, s], sw[t, s] = sh["b"], sh["w"]
        self.register_buffer("z_core", f([a["Z"] for a, _ in rows]))
        self.register_buffer("q_site", f([a["q"] for a, _ in rows]))
        self.register_buffer("shell_b", sb)
        self.register_buffer("shell_w", sw)
        # one penetration exponent per site for the coupled solve: the population-weighted shell exponent
        self.register_buffer("b_pen", (sb * sw).sum(1) / sw.sum(1))
        self.register_buffer("c6", f([c6 for _, c6 in rows]))
        el = [z for z, _ in types]
        self.register_buffer("b_disp", f([DEFAULT_C6_PRIOR[z][1] for z in el]))
        self.register_buffer("pauli_q", f([DEFAULT_PAULI_PRIOR[z][0] for z in el]))
        self.register_buffer("pauli_b", f([DEFAULT_PAULI_PRIOR[z][1] for z in el]))
        self.register_buffer("pauli_dip_scale", f([DEFAULT_PAULI_DIPOLE_SCALE[z] for z in el]))
        self.register_buffer("pauli_quad_scale", f([DEFAULT_PAULI_QUAD_SCALE[z] for z in el]))
        self.d_ln = nn.ParameterDict({k: nn.Parameter(torch.zeros(T, dtype=torch.float64))
                                      for k in ("pauli_q", "pauli_b", "c6", "b_disp", "n_pen", "b_pen")})
        lut = torch.full((120, 3), -1, dtype=torch.long)
        for t, (z, q) in enumerate(types):
            lut[z, q + 1] = t
        self.register_buffer("lut", lut, persistent=False)

    def type_index(self, z: torch.Tensor, mol_charge: torch.Tensor) -> torch.Tensor:
        """(N,) the type of each atom from its element and its molecule's formal charge."""
        t = self.lut[z, mol_charge.round().long() + 1]
        if bool((t < 0).any()):
            raise ValueError(f"atom types {sorted(set(zip(z[t < 0].tolist(), mol_charge[t < 0].tolist())))} not in {self.types}")
        return t

    def value(self, name: str, t: torch.Tensor) -> torch.Tensor:
        """A per-type constant at atoms of types t, with its learned deviation where it has one."""
        v = getattr(self, name)[t]
        return v * torch.exp(self.d_ln[name][t]) if name in self.d_ln else v

    def penetration(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(Z, b)`` at atoms of types t: the electrostatic core charge and the Slater penetration exponent.

        Learned as log-factors on the shell's electron population n = Z - q and on b, so Z > q always. Neither
        changes a molecule's multipoles, only the short-range (overlap) part of the electrostatics and of the
        field that drives the coupled solve.
        """
        n = self.populations()[t] * torch.exp(self.d_ln["n_pen"][t])
        return self.q_site[t] + n, self.value("b_pen", t)

    def populations(self) -> torch.Tensor:
        """(T,) electrons in the frozen shells: Z_core - q at the monomer minimum."""
        return self.z_core - self.q_site
