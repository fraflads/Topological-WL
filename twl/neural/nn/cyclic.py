"""Cyclic aggregation: psi^k over each dart's window (``CyclicMessage``), summed into the
destination vertex (``CyclicAggregation``)."""

from __future__ import annotations

import torch.nn as nn
from torch import Tensor
from torch_geometric.utils import scatter

from twl.neural.nn.windows import CyclicWindows, gather


class CyclicMessage(nn.Module):
    """psi^k over one window: ``W_1 ELU(W_2 (x_0 | ... | x_{k-1}))`` (ChiENN's Eq. 3),
    with the dart's bond features appended when ``edge_dim > 0``."""

    def __init__(self, in_channels: int, out_channels: int, k: int, edge_dim: int = 0):
        super().__init__()
        self.k = k
        self.edge_dim = edge_dim
        self.psi = nn.Sequential(
            nn.Linear(k * in_channels + edge_dim, out_channels),
            nn.ELU(),
            nn.Linear(out_channels, out_channels),
        )

    def forward(
        self, x: Tensor, windows: CyclicWindows, edge_attr: Tensor | None = None
    ) -> Tensor:
        if (edge_attr is not None) != bool(self.edge_dim):
            raise ValueError(
                f"edge_dim={self.edge_dim} but edge_attr="
                f"{'given' if edge_attr is not None else 'None'}"
            )
        return self.psi(gather(x, windows, edge_attr))


class CyclicAggregation(nn.Module):
    """Messages per dart, summed into the destination node."""

    def __init__(self, in_channels: int, out_channels: int, k: int, edge_dim: int = 0):
        super().__init__()
        self.message = CyclicMessage(in_channels, out_channels, k, edge_dim)
        self.k = k

    def forward(
        self, x: Tensor, windows: CyclicWindows, edge_attr: Tensor | None = None
    ) -> Tensor:
        msg = self.message(x, windows, edge_attr)
        return scatter(msg, windows.dst, dim=0, dim_size=int(x.size(0)), reduce="sum")
