"""Clusters of H2O, H3O+ and OH-: reading extxyz frames, molecules contiguous, and batching.

A cluster batch is one :class:`rsfff.ff.bonded.Batch` of all the molecules of all the frames (so the fragment model
runs on it unchanged) plus the frame of each molecule. Atoms are reordered at read time so that every molecule's
atoms are contiguous and the molecules of a frame follow each other; every per-atom label is permuted with them.

Molecules come from the frame's ``fragment_idx`` column. Frames from the ion EDA sets carry several fragmentations
(the excess proton or hole assigned to different oxygens); the model is non-reactive, so a frame is read in its
rank-0 fragmentation (``fragment_idx``), and every per-fragmentation label (``eda_*``) takes its first value.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from ..bonded.data import Batch, Molecule, Z_OF, collate

__all__ = ["EDA_TERMS", "Cluster", "ClusterBatch", "collate_clusters", "read_clusters"]

#: label key -> model term: the ALMO-EDA components the model's terms are compared with (Hartree)
EDA_TERMS = {"elst": "eda_cls_elec", "pauli": "eda_mod_pauli", "disp": "eda_disp", "pol": "eda_pol", "ct": "eda_ct"}


@dataclass
class Cluster:
    molecules: list                     # [Molecule]: positions (Angstrom), bonds, charge; no labels of their own
    energy: float | None = None         # Hartree
    forces: np.ndarray | None = None    # (N, 3) Hartree / bohr, molecule-contiguous order
    eda: dict = field(default_factory=dict)          # term -> Hartree (EDA_TERMS keys)
    fragment_energies: np.ndarray | None = None      # (M,) Hartree, isolated molecules at their cluster geometry
    dipole: np.ndarray | None = None                 # (3,) e bohr, coordinate origin
    second_moment: np.ndarray | None = None          # (3, 3) e bohr^2, primitive, coordinate origin
    name: str = ""
    config: str = ""

    @property
    def n_atoms(self) -> int:
        return sum(len(m.z) for m in self.molecules)


def _bonds_of(z: np.ndarray) -> np.ndarray:
    heavy = np.flatnonzero(z > 1)
    if len(heavy) != 1:
        raise ValueError(f"a molecule needs exactly one heavy atom, got Z = {z.tolist()}")
    return np.array([[0, i] for i in range(len(z)) if i != heavy[0]] if heavy[0] == 0 else
                    [[heavy[0], i] for i in range(len(z)) if i != heavy[0]]).reshape(-1, 2)


def read_clusters(path, name: str | None = None) -> list[Cluster]:
    """Every frame of an extxyz cluster file (``fragment_idx`` column required)."""
    path = Path(path)
    name = path.stem if name is None else name
    lines, out, i = path.read_text().splitlines(), [], 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        n, head = int(lines[i].split()[0]), lines[i + 1]
        val = lambda k: (lambda m: None if m is None else (m.group(1) if m.group(1) is not None else m.group(2)))(
            re.search(rf'(?<![A-Za-z_]){k}=(?:"([^"]*)"|(\S+))', head))
        nums = lambda k: None if val(k) is None else np.array(val(k).split(), dtype=float)
        cols = re.search(r"Properties=(\S+)", head).group(1).split(":")
        off, where = 0, {}
        for col, _, w in zip(cols[0::3], cols[1::3], cols[2::3]):
            where[col] = (off, int(w))
            off += int(w)
        rows = [ln.split() for ln in lines[i + 2:i + 2 + n]]
        take = lambda k: np.array([[float(x) for x in r[where[k][0]:where[k][0] + where[k][1]]] for r in rows])
        z = np.array([Z_OF[r[0]] for r in rows])
        pos = take("pos")
        frag = take("fragment_idx")[:, 0].astype(int)
        nfrag = int(frag.max()) + 1
        charges = nums("fragment_charges")
        charges = np.zeros(nfrag) if charges is None else charges[:nfrag]     # rank-0 fragmentation first
        mols, order = [], []
        for f in range(nfrag):
            idx = np.flatnonzero(frag == f)
            idx = idx[np.argsort(-z[idx], kind="stable")]                     # heavy atom first
            order.append(idx)
            mols.append(Molecule(z=z[idx], pos=pos[idx], bonds=_bonds_of(z[idx]), charge=int(round(charges[f]))))
        order = np.concatenate(order)
        eda = {}
        for term, key in EDA_TERMS.items():
            v = nums(key)
            if v is not None:
                eda[term] = float(v[0])
        fe = nums("fragment_energies")
        e = val("energy")
        quad = nums("quadrupole")
        out.append(Cluster(
            molecules=mols, energy=None if e is None else float(e),
            forces=take("forces")[order] if "forces" in where else None, eda=eda,
            fragment_energies=None if fe is None else fe[:nfrag], dipole=nums("dipole"),
            second_moment=None if quad is None else quad.reshape(3, 3), name=name, config=val("config_type") or ""))
        i += 2 + n
    return out


@dataclass
class ClusterBatch:
    mol: Batch                          # every molecule of every frame (positions: the batch's, Angstrom)
    frame_of_mol: torch.Tensor          # (M,) frame of each molecule
    n_frames: int
    energy: torch.Tensor | None = None             # (B,)
    forces: torch.Tensor | None = None             # (N, 3)
    eda: dict = field(default_factory=dict)        # term -> (B,), NaN where a frame has none
    fragment_energies: torch.Tensor | None = None  # (M,) NaN where missing
    dipole: torch.Tensor | None = None             # (B, 3) NaN rows where missing
    second_moment: torch.Tensor | None = None      # (B, 3, 3)
    names: tuple = ()

    @property
    def positions(self) -> torch.Tensor:
        return self.mol.positions

    @property
    def batch_idx(self) -> torch.Tensor:
        """(N,) frame of each atom."""
        return self.frame_of_mol[self.mol.mol_idx]

    def to(self, device) -> "ClusterBatch":
        mv = lambda v: v.to(device) if torch.is_tensor(v) else v
        return ClusterBatch(mol=self.mol.to(device), frame_of_mol=mv(self.frame_of_mol), n_frames=self.n_frames,
                            energy=mv(self.energy), forces=mv(self.forces), eda={k: mv(v) for k, v in self.eda.items()},
                            fragment_energies=mv(self.fragment_energies), dipole=mv(self.dipole),
                            second_moment=mv(self.second_moment), names=self.names)


def collate_clusters(clusters, dtype=torch.float64) -> ClusterBatch:
    mols = [m for c in clusters for m in c.molecules]
    frame = torch.cat([torch.full((len(c.molecules),), k, dtype=torch.long) for k, c in enumerate(clusters)])
    nan = lambda *s: np.full(s, np.nan)
    stack = lambda get, shape: (torch.tensor(np.stack([nan(*shape) if get(c) is None else np.asarray(get(c)) for c in clusters]),
                                             dtype=dtype) if any(get(c) is not None for c in clusters) else None)
    terms = sorted({t for c in clusters for t in c.eda})
    have_e = all(c.energy is not None for c in clusters)
    have_f = all(c.forces is not None for c in clusters)
    fe = (torch.tensor(np.concatenate([nan(len(c.molecules)) if c.fragment_energies is None else c.fragment_energies
                                       for c in clusters]), dtype=dtype)
          if any(c.fragment_energies is not None for c in clusters) else None)
    return ClusterBatch(
        mol=collate(mols, dtype), frame_of_mol=frame, n_frames=len(clusters),
        energy=torch.tensor([c.energy for c in clusters], dtype=dtype) if have_e else None,
        forces=torch.cat([torch.as_tensor(c.forces, dtype=dtype) for c in clusters]) if have_f else None,
        eda={t: torch.tensor([c.eda.get(t, np.nan) for c in clusters], dtype=dtype) for t in terms},
        fragment_energies=fe, dipole=stack(lambda c: c.dipole, (3,)), second_moment=stack(lambda c: c.second_moment, (3, 3)),
        names=tuple(c.name for c in clusters))
