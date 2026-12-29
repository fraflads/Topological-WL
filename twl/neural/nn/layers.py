"""The GIN layer with its neighbour sum replaced by the cyclic aggregation."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from twl.neural.nn.cyclic import CyclicAggregation
from twl.neural.nn.windows import CyclicWindows


class CyclicGIN(nn.Module):
    """GIN update with cyclic aggregation: MLP((1 + eps) x + sum_darts psi^k(window)); at ``k=1``
    the rotation system plays no part."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        k: int,
        edge_dim: int = 0,
    ):
        super().__init__()
        self.aggr = CyclicAggregation(in_channels, out_channels, k, edge_dim=edge_dim)
        self.in_channels, self.out_channels, self.k = in_channels, out_channels, k
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(
            nn.Linear(self.out_channels, self.out_channels),
            nn.BatchNorm1d(self.out_channels),
            nn.ReLU(),
            nn.Linear(self.out_channels, self.out_channels),
            nn.BatchNorm1d(self.out_channels),
            nn.ReLU(),
        )
        if self.in_channels != self.out_channels:
            self.lift = nn.Linear(self.in_channels, self.out_channels)

    def forward(
        self, x: Tensor, windows: CyclicWindows, edge_attr: Tensor | None = None
    ) -> Tensor:
        aggr = self.aggr(x, windows, edge_attr=edge_attr)
        h = x if self.in_channels == self.out_channels else self.lift(x)
        return self.mlp((1 + self.eps) * h + aggr)
