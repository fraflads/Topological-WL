"""PPGN and TGN-R: vertex 2-WL over dense pair states, without and with the ternary relation T."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from twl.neural.nn.tgn import TGNLayer


class PPGN(nn.Module):
    """Vertex 2-WL over dense pair states.

    Args:
        use_topology: attach the ternary correction (TGN-R) or not (PPGN).
        readout: 'sum' or 'mean' pooling of the diagonal and off-diagonal
            pair states; 'mean' divides by n and n^2.
        equivariant_head: the two-halves head, as in ``CGN``; it needs the
            triples of the mirror rotation system on the batch.
        pair_head: one MLP on the concatenated pooled embeddings [h; h_M], as in
            ``CGN`` (readout ablation); it needs the mirror triples too.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 4,
        use_topology: bool = False,
        dropout: float = 0.0,
        continuous_input: bool = False,
        readout: str = "sum",
        continuous_edges: bool = False,
        edge_in_channels: int = 0,
        equivariant_head: bool = False,
        pair_head: bool = False,
        **unknown,
    ):
        super().__init__()
        if readout not in ("sum", "mean"):
            raise ValueError(f"readout must be 'sum' or 'mean', got {readout!r}")
        if continuous_edges and not edge_in_channels:
            raise ValueError("continuous_edges needs edge_in_channels")
        if unknown:
            raise TypeError(
                f"{type(self).__name__} received options it does not implement: "
                f"{', '.join(sorted(unknown))}"
            )
        if equivariant_head and pair_head:
            raise ValueError("equivariant_head and pair_head are exclusive.")
        if (equivariant_head or pair_head) and not use_topology:
            raise ValueError("equivariant_head and pair_head need use_topology: without the rotation system the mirror pass "
                             "is the same pass.")
        self.use_topology = use_topology
        self.continuous_edges = continuous_edges
        self.equivariant_head = equivariant_head
        self.pair_head = pair_head
        self.node_encoder = (
            nn.Linear(in_channels, hidden_channels)
            if continuous_input
            else nn.Embedding(in_channels, hidden_channels)
        )
        # H^0_uv = embed([h_u, h_v, 1[u=v], A_uv, e_uv])
        self.embed = nn.Sequential(
            nn.Linear(
                2 * hidden_channels + 2 + (edge_in_channels if continuous_edges else 0),
                hidden_channels,
            ),
            nn.ReLU(),
            nn.Linear(hidden_channels, hidden_channels),
        )
        self.readout_kind = readout
        self.layers = nn.ModuleList(
            TGNLayer(hidden_channels, use_topology=use_topology) for _ in range(num_layers)
        )
        self.dropout = nn.Dropout(dropout)
        self.readout = nn.Sequential(
            nn.Linear(2 * hidden_channels * (2 if pair_head else 1), hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, out_channels),
        )
        # No bias: <w, h_anti> has to be odd under reflection.
        self.chiral_head = (
            nn.Linear(2 * hidden_channels, out_channels, bias=False) if equivariant_head else None
        )

    def forward(self, batch) -> Tensor:
        if not isinstance(batch, dict):
            from twl.neural.models.dense_batch import densify

            batch = densify(batch, self.continuous_edges)
        x, adj, mask = batch["x"], batch["adj"], batch["mask"]  # (B, N, F), (B, N, N), (B, N)
        h = (
            self.node_encoder(x.squeeze(-1).long())
            if isinstance(self.node_encoder, nn.Embedding)
            else self.node_encoder(x.float())
        )
        B, N, C = h.shape
        pair_mask = (mask[:, :, None] & mask[:, None, :]).unsqueeze(-1).to(h.dtype)
        eye = torch.eye(N, device=h.device).expand(B, N, N).unsqueeze(-1)
        feats = [
            h[:, :, None, :].expand(B, N, N, C),
            h[:, None, :, :].expand(B, N, N, C),
            eye,
            adj.unsqueeze(-1).to(h.dtype),
        ]
        if batch.get("edge_attr") is not None:
            feats.append(batch["edge_attr"])
        H = self.embed(torch.cat(feats, dim=-1)) * pair_mask

        tri = batch.get("tri") if self.use_topology else None
        bits = batch.get("bits") if self.use_topology else None
        if self.use_topology and tri is None:
            raise RuntimeError(
                "use_topology=True but the batch carries no ternary triples. "
                "Add AddTernaryTriples to the dataset's pre_transform "
                "(data.ternary_triples: true in the config)."
            )
        if self.use_topology and (self.equivariant_head or self.pair_head):
            tri_m, bits_m = batch.get("tri_mirror"), batch.get("bits_mirror")
            if tri_m is None:
                raise RuntimeError(
                    "equivariant_head and pair_head need the triples of the mirror rotation: the "
                    "loader must attach tri_index_mirror (AddTernaryTriples(mirror=True))."
                )
            h = self._pool(H, pair_mask, mask, tri, bits)
            h_bar = self._pool(H, pair_mask, mask, tri_m, bits_m)
            if self.pair_head:
                return self.readout(torch.cat([h, h_bar], dim=-1))
            return self.readout(0.5 * (h + h_bar)) + self.chiral_head(0.5 * (h - h_bar))
        return self.readout(self._pool(H, pair_mask, mask, tri, bits))

    def _pool(self, H: Tensor, pair_mask: Tensor, mask: Tensor, tri, bits) -> Tensor:
        """Run the pair-state stack on one rotation and pool to a graph vector."""
        for layer in self.layers:
            H = self.dropout(layer(H, pair_mask, tri, bits))
        n = mask.sum(1, keepdim=True).to(H.dtype)  # (B, 1)
        diag_t = torch.diagonal(H, dim1=1, dim2=2).transpose(1, 2)  # (B, N, C)
        diag = (diag_t * mask.unsqueeze(-1)).sum(1)
        off = (H * pair_mask).sum((1, 2)) - diag
        if self.readout_kind == "mean":
            diag, off = diag / n, off / (n * n)
        return torch.cat([diag, off], dim=-1)


class TGNR(PPGN):
    """TGN-R: PPGN with the ternary relation attached in
    every layer (``use_topology=True``)."""

    def __init__(self, *args, use_topology: bool = True, **kwargs):
        if not use_topology:
            raise ValueError("TGN-R is PPGN with use_topology=True; name the model PPGN for the plain variant")
        super().__init__(*args, use_topology=True, **kwargs)
