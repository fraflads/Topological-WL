"""Molecular records with every explicit stereo cue removed: the constitutional graph, pi from
the coordinates and ``pi_mirror`` from the reflected coordinates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import (
    rdMolTransforms,  # noqa: F401  (imported for RDKit init order)
)

from twl.neural.data import TWLData
from twl.neural.rotation_system import (
    compute_eta,
    pi_from_coordinates,
)

#: Heavy atoms plus hydrogen; anything outside falls in the OTHER bucket.
ATOM_TYPES = (1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53)
DEGREES = (0, 1, 2, 3, 4, 5)
CHARGES = (-2, -1, 0, 1, 2)
NUM_HS = (0, 1, 2, 3, 4)
HYBRIDIZATIONS = (
    Chem.rdchem.HybridizationType.S,
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
)
BOND_TYPES = (
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
)

BOND_FEATURE_DIM = len(BOND_TYPES) + 1 + 2


def _one_hot(value, choices) -> list[float]:
    """One-hot with a trailing OTHER slot for unseen values."""
    v = [0.0] * (len(choices) + 1)
    try:
        v[choices.index(value)] = 1.0
    except ValueError:
        v[-1] = 1.0
    return v


def strip_stereochemistry(mol: Chem.Mol) -> Chem.Mol:
    """A copy with every explicit stereo descriptor cleared, including the cached
    CIP properties that ``RemoveStereochemistry`` leaves behind."""
    flat = Chem.Mol(mol)
    Chem.RemoveStereochemistry(flat)
    for atom in flat.GetAtoms():
        for prop in ("_CIPCode", "_ChiralityPossible", "_CIPRank"):
            if atom.HasProp(prop):
                atom.ClearProp(prop)
        atom.SetChiralTag(Chem.rdchem.ChiralType.CHI_UNSPECIFIED)
    for bond in flat.GetBonds():
        bond.SetStereo(Chem.rdchem.BondStereo.STEREONONE)
        bond.SetBondDir(Chem.rdchem.BondDir.NONE)
    return flat


def canonical_permutation(flat: Chem.Mol) -> list[int]:
    """Atom order canonical for the constitutional graph, so enantiomers share it.

    Returns ``perm`` with ``perm[new] = old``, ready for ``RenumberAtoms``.
    """
    ranks = list(Chem.CanonicalRankAtoms(flat, breakTies=True, includeChirality=False))
    perm = [0] * len(ranks)
    for old, rank in enumerate(ranks):
        perm[rank] = old
    return perm


def atom_features(flat: Chem.Mol) -> torch.Tensor:
    rows = []
    for atom in flat.GetAtoms():
        rows.append(
            _one_hot(atom.GetAtomicNum(), ATOM_TYPES)
            + _one_hot(atom.GetDegree(), DEGREES)
            + _one_hot(atom.GetFormalCharge(), CHARGES)
            + _one_hot(atom.GetTotalNumHs(), NUM_HS)
            + _one_hot(atom.GetHybridization(), HYBRIDIZATIONS)
            + [float(atom.GetIsAromatic()), float(atom.IsInRing())]
        )
    return torch.tensor(rows, dtype=torch.float)


def bond_graph(flat: Chem.Mol) -> tuple[torch.Tensor, torch.Tensor]:
    """Directed edge_index (both darts per bond) and achiral bond features."""
    src, dst, feats = [], [], []
    for bond in flat.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        f = _one_hot(bond.GetBondType(), BOND_TYPES) + [
            float(bond.GetIsConjugated()),
            float(bond.IsInRing()),
        ]
        src += [i, j]
        dst += [j, i]
        feats += [f, f]
    if not src:
        return (
            torch.zeros(2, 0, dtype=torch.long),
            torch.zeros(0, BOND_FEATURE_DIM, dtype=torch.float),
        )
    return (
        torch.tensor([src, dst], dtype=torch.long),
        torch.tensor(feats, dtype=torch.float),
    )


def shuffle_pi(edge_index: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """The matched control: each vertex's cyclic order redrawn, all else unchanged."""
    E = edge_index.shape[1]
    pi = torch.empty(E, dtype=torch.long)
    src = edge_index[0]
    for v in torch.unique(src).tolist():
        darts = (src == v).nonzero(as_tuple=True)[0]
        ring = darts[torch.as_tensor(rng.permutation(darts.numel()))]
        pi[ring] = torch.roll(ring, -1)
    return pi


def conjugate_shuffle(
    edge_index: torch.Tensor, pi: torch.Tensor, pi_mirror: torch.Tensor, rng: np.random.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """The matched control with the mirror relation kept: one random relabelling phi of each vertex's
    neighbours conjugates both orders, pi~ = phi pi phi^-1 and pi~_M = phi pi_M phi^-1."""
    src = edge_index[0]
    phi = torch.arange(edge_index.shape[1])  # phi on darts: (v, u) -> (v, phi_v(u))
    for v in torch.unique(src).tolist():
        darts = (src == v).nonzero(as_tuple=True)[0]
        phi[darts] = darts[torch.as_tensor(rng.permutation(darts.numel()))]
    out, out_m = torch.empty_like(pi), torch.empty_like(pi_mirror)
    out[phi] = phi[pi]
    out_m[phi] = phi[pi_mirror]
    return out, out_m


@dataclass(frozen=True)
class ConformerRecord:
    """One conformer with the corpus's keys: the parent graph (the split unit) and the stereoisomer."""

    data: TWLData
    graph_key: str  # constitutional graph: the split unit
    stereo_key: str  # isomeric SMILES: which stereoisomer


def conformer_data(
    mol: Chem.Mol,
    conf_id: int,
    y: float,
    *,
    shuffle_rotation: bool = False,
    rng: np.random.Generator | None = None,
) -> TWLData:
    """One model input from one conformer; the molecule is stripped of its stereochemistry
    before anything the model sees is computed."""
    flat = strip_stereochemistry(mol)
    perm = canonical_permutation(flat)
    flat = Chem.RenumberAtoms(flat, perm)
    pos_all = mol.GetConformer(conf_id).GetPositions()
    pos = torch.tensor(pos_all[perm], dtype=torch.float)

    x = atom_features(flat)
    edge_index, edge_attr = bond_graph(flat)
    eta = compute_eta(edge_index)

    # pi is computed on both coordinate sets, never inverted: a reflection leaves pi
    # unchanged at a planar degree-3 vertex.
    pos_mirror = pos * torch.tensor([-1.0, 1.0, 1.0])

    pi = pi_from_coordinates(pos, edge_index)
    pi_mirror = pi_from_coordinates(pos_mirror, edge_index)
    if shuffle_rotation:
        if rng is None:
            raise ValueError("shuffle_rotation needs an rng")
        pi, pi_mirror = conjugate_shuffle(edge_index, pi, pi_mirror, rng)

    return TWLData(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        pi=pi,
        pi_mirror=pi_mirror,
        eta=eta,
        y=torch.tensor([y], dtype=torch.float),
    )
