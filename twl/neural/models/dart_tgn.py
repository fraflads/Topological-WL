"""TGN-D: PPGN on the dart structure, with pair states over the darts started from their atomic types."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from twl.neural.models.dense_batch import PAIR_BITS, dart_atoms, dart_features
from twl.neural.nn.tgn import TGNLayer


class TGND(nn.Module):
    """PPGN on the darts: H^0 = MLP_0 of the atomic type of each pair of darts, then PPGN layers with nu
    (``TGNLayer(normalize=True)``); the readout takes the diagonal and off-diagonal means, over |D| and |D|^2.

    Args:
        continuous_input: also encode each dart's tail-vertex features (``in_channels`` wide).
        continuous_edges: also encode each dart's edge features (``edge_in_channels`` wide).
        equivariant_head: the two-halves head of ``PPGN``, with ``pi_mirror`` in the second pass.
    """

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int, num_layers: int = 4,
                 readout: str = "mean", continuous_input: bool = False, continuous_edges: bool = False,
                 edge_in_channels: int = 0, equivariant_head: bool = False):
        super().__init__()
        if readout != "mean":
            raise ValueError(f"TGN-D pools by the mean; got readout {readout!r}")
        if continuous_edges and not edge_in_channels:
            raise ValueError("continuous_edges needs edge_in_channels")
        self.continuous_input, self.continuous_edges = continuous_input, continuous_edges
        feats = (in_channels if continuous_input else 0) + (edge_in_channels if continuous_edges else 0)
        self.encoder = nn.Linear(feats, hidden_channels) if feats else None
        self.embed = nn.Sequential(
            nn.Linear((2 * hidden_channels if feats else 0) + len(PAIR_BITS), hidden_channels), nn.ReLU(),
            nn.Linear(hidden_channels, hidden_channels)
        )
        self.layers = nn.ModuleList(
            TGNLayer(hidden_channels, use_topology=False, normalize=True) for _ in range(num_layers)
        )
        self.readout = nn.Sequential(
            nn.Linear(2 * hidden_channels, hidden_channels), nn.ReLU(), nn.Linear(hidden_channels, out_channels)
        )
        # No bias: <w, h_anti> has to be odd under reflection.
        self.chiral_head = nn.Linear(2 * hidden_channels, out_channels, bias=False) if equivariant_head else None

    def forward(self, data) -> Tensor:
        atoms, mask = dart_atoms(data)  # (B, N, N, 6), (B, N)
        f = dart_features(data, self.continuous_input, self.continuous_edges) if self.encoder is not None else None
        h = self._pool(atoms, mask, f)
        if self.chiral_head is None:
            return self.readout(h)
        h_bar = self._pool(dart_atoms(data, data.pi_mirror)[0], mask, f)
        return self.readout(0.5 * (h + h_bar)) + self.chiral_head(0.5 * (h - h_bar))

    def _pool(self, atoms: Tensor, mask: Tensor, f: Tensor | None) -> Tensor:
        """Run the stack on one rotation and pool to a graph vector."""
        pair_mask = (mask[:, :, None] & mask[:, None, :]).unsqueeze(-1).to(atoms.dtype)
        if f is not None:
            h = self.encoder(f)  # (B, N, C)
            B, N, C = h.shape
            atoms = torch.cat([h[:, :, None].expand(B, N, N, C), h[:, None].expand(B, N, N, C), atoms], dim=-1)
        H = self.embed(atoms) * pair_mask
        for layer in self.layers:
            H = layer(H, pair_mask)
        n = mask.sum(1, keepdim=True).to(H.dtype)  # |D|
        diag = (torch.diagonal(H, dim1=1, dim2=2).transpose(1, 2) * mask.unsqueeze(-1)).sum(1)
        off = (H * pair_mask).sum((1, 2)) - diag
        return torch.cat([diag / n, off / (n * n)], dim=-1)
