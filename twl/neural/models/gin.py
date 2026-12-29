"""GIN, the graph-only baseline with CGN's skeleton: h'_v = MLP((1 + eps) h_v + sum_u h_u), with
ReLU(h_u + e_uv) in place of h_u when there are edge features (GINE)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.nn import global_add_pool, global_mean_pool
from torch_geometric.utils import scatter


class GINLayer(nn.Module):
    """Standard GIN/GINE layer: parameter-free message, sum, then an MLP."""

    def __init__(self, channels: int, edge_dim: int = 0):
        super().__init__()
        self.edge_dim = edge_dim
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.Linear(channels, channels),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
        )

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor | None = None) -> Tensor:
        src, dst = edge_index[0], edge_index[1]
        msg = x[src]
        if edge_attr is not None:
            msg = F.relu(msg + edge_attr)  # GINE
        aggr = scatter(msg, dst, dim=0, dim_size=x.size(0), reduce="sum")
        return self.mlp((1 + self.eps) * x + aggr)


class GIN(nn.Module):
    """GIN with CGN's skeleton, for a controlled comparison."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 5,
        dropout: float = 0.0,
        readout: str = "sum",
        continuous_input: bool = False,
        continuous_edges: bool = False,
        edge_in_channels: int = 0,
    ):
        super().__init__()
        if readout not in ("sum", "mean"):
            raise ValueError(f"readout must be 'sum' or 'mean', got {readout!r}")
        self.continuous_input = continuous_input
        self.continuous_edges = continuous_edges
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
            [GINLayer(hidden_channels, edge_dim=edge_dim) for _ in range(num_layers)]
        )
        self.pool = global_add_pool if readout == "sum" else global_mean_pool
        self.head = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Linear(hidden_channels // 2, out_channels),
        )

    def node_embeddings(self, data: Data) -> Tensor:
        """Per-node hidden states, before the graph readout."""
        x = (
            self.node_encoder(data.x)
            if self.continuous_input
            else self.node_encoder(data.x.flatten())
        )
        edge_attr = None if self.edge_encoder is None else self.edge_encoder(data.edge_attr)
        for layer in self.layers:
            x = layer(x, data.edge_index, edge_attr)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x

    def forward(self, data: Data) -> Tensor:
        return self.head(self.pool(self.node_embeddings(data), data.batch))
