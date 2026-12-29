"""CGN, the cyclic graph network: GIN whose aggregation reads the rotation system through
k-windows; ``k=1`` is the order-blind ablation."""

from __future__ import annotations

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.nn import global_add_pool, global_mean_pool

from twl.neural.nn.layers import CyclicGIN
from twl.neural.nn.windows import build_windows
from twl.neural.rotation_system import invert_pi


class CGN(nn.Module):
    """GIN with cyclic aggregation over a k-window of the rotation system.

    Args:
        k: window length; 1 is the order-blind ablation.
        equivariant_head: the two-halves head y = g(h_sym) + <w, h_anti>, with
            h_sym, h_anti = (h +/- h_M) / 2 and h_M the pooled embedding under
            the mirror rotation system; <w, .> has no bias, so it is odd under
            reflection and vanishes on an achiral molecule.
        pair_head: one MLP g on the concatenated pooled embeddings, y = g([h; h_M]),
            with no split into a shared and a chiral part (readout ablation).
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 5,
        k: int = 3,
        dropout: float = 0.0,
        readout: str = "sum",
        continuous_input: bool = False,
        continuous_edges: bool = False,
        edge_in_channels: int = 0,
        equivariant_head: bool = False,
        pair_head: bool = False,
    ):
        super().__init__()
        if readout not in ("sum", "mean"):
            raise ValueError(f"readout must be 'sum' or 'mean', got {readout!r}")
        if equivariant_head and k < 2:
            # At k=1 the windows along pi and pi_M coincide, so h_anti is zero.
            raise ValueError("equivariant_head needs k >= 2; at k=1 h_anti == 0.")
        if equivariant_head and pair_head:
            raise ValueError("equivariant_head and pair_head are exclusive.")
        if pair_head and k < 2:
            raise ValueError("pair_head needs k >= 2; at k=1 h_M == h.")
        self.k = k
        self.continuous_input = continuous_input
        self.continuous_edges = continuous_edges
        self.equivariant_head = equivariant_head
        self.pair_head = pair_head
        self.dropout = dropout

        self.node_encoder = (
            nn.Linear(in_channels, hidden_channels)
            if continuous_input
            else nn.Embedding(in_channels, hidden_channels)
        )
        if continuous_edges:
            edge_dim = hidden_channels
            self.edge_encoder = nn.Linear(edge_in_channels, hidden_channels)
        else:
            edge_dim = 0
            self.edge_encoder = None
        self.layers = nn.ModuleList(
            [
                CyclicGIN(hidden_channels, hidden_channels, k, edge_dim=edge_dim)
                for _ in range(num_layers)
            ]
        )
        self.pool = global_add_pool if readout == "sum" else global_mean_pool
        self.head = nn.Sequential(
            nn.Linear(hidden_channels * (2 if pair_head else 1), hidden_channels // 2),
            nn.ReLU(),
            nn.Linear(hidden_channels // 2, out_channels),
        )
        # No bias: <w, .> has to be odd under reflection.
        self.chiral_head = (
            nn.Linear(hidden_channels, out_channels, bias=False)
            if equivariant_head
            else None
        )

    def encode(self, data: Data):
        x = (
            self.node_encoder(data.x)
            if self.continuous_input
            else self.node_encoder(data.x.flatten())
        )
        edge_attr = None if self.edge_encoder is None else self.edge_encoder(data.edge_attr)
        return x, edge_attr

    def _windows(self, data: Data, mirror: bool = False):
        """Windows along pi, or along the mirror rotation system."""
        cache_key = f"_cyclic_windows_k{self.k}" + ("_mir" if mirror else "")
        w = getattr(data, cache_key, None)
        if w is not None:
            return w
        if mirror:
            pi = getattr(data, "pi_mirror", None)
            if pi is None:
                warnings.warn(
                    "no pi_mirror on this record; the mirror-image pass is "
                    "falling back to pi^-1, which is the mirror only for a "
                    "combinatorial rotation system.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                pi = invert_pi(data.pi)
        else:
            pi = data.pi
        return build_windows(data.edge_index, pi, data.eta, self.k)

    def node_embeddings(self, data: Data, along_reverse: bool = False) -> Tensor:
        """Per-node hidden states; ``along_reverse`` runs the stack on pi_M."""
        x, edge_attr = self.encode(data)
        windows = self._windows(data, mirror=along_reverse)
        for layer in self.layers:
            x = layer(x, windows, edge_attr=edge_attr)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x

    def forward(self, data: Data) -> Tensor:
        if self.equivariant_head:
            h = self.pool(self.node_embeddings(data), data.batch)
            h_bar = self.pool(self.node_embeddings(data, along_reverse=True), data.batch)
            return self.head(0.5 * (h + h_bar)) + self.chiral_head(0.5 * (h - h_bar))

        if self.pair_head:
            h = self.pool(self.node_embeddings(data), data.batch)
            h_bar = self.pool(self.node_embeddings(data, along_reverse=True), data.batch)
            return self.head(torch.cat([h, h_bar], dim=-1))

        return self.head(self.pool(self.node_embeddings(data), data.batch))
