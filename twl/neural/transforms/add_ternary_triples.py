"""Precompute the sparse triples of the ternary rotation relation; indices are local to the
graph and ``tri_graph`` says which graph each triple belongs to."""

from __future__ import annotations

import torch
from torch_geometric.transforms import BaseTransform

from twl.neural.data import TWLData
from twl.neural.nn.ternary import shuffled_pi, ternary_triples
from twl.neural.rotation_system import invert_pi


class AddTernaryTriples(BaseTransform):
    """Attach ``tri_index`` (3, S), ``tri_bits`` (S, 6) and ``tri_graph`` (S,).

    Args:
        shuffle: replace each vertex's cyclic order with an independent random one
            first (the control variant); still a valid rotation system, applied once
            at preprocessing.
        seed: makes ``shuffle`` reproducible.
        mirror: also attach the triples of the mirror rotation system.
    """

    def __init__(self, shuffle: bool = False, seed: int = 0, mirror: bool = False):
        self.shuffle = shuffle
        self.seed = seed
        self.mirror = mirror
        self._n = 0

    def forward(self, data) -> TWLData:
        pi = data.pi
        if self.shuffle:
            gen = torch.Generator().manual_seed(self.seed + self._n)
            self._n += 1
            pi = shuffled_pi(data.edge_index, pi, gen)
            data.pi = pi
        idx, bits = ternary_triples(data.edge_index, pi)
        data.tri_index = idx
        data.tri_bits = bits
        data.tri_graph = torch.zeros(idx.size(1), dtype=torch.long)
        if self.mirror:
            pi_m = invert_pi(pi) if self.shuffle else getattr(data, "pi_mirror", None)
            if pi_m is None:
                pi_m = invert_pi(pi)
            data.pi_mirror = pi_m
            idx_m, bits_m = ternary_triples(data.edge_index, pi_m)
            data.tri_index_mirror = idx_m
            data.tri_bits_mirror = bits_m
            data.tri_graph_mirror = torch.zeros(idx_m.size(1), dtype=torch.long)
        return data
