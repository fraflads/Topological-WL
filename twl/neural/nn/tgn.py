"""The layer of TGN-R and TGN-D: a PPGN layer plus a sparse correction driven by T (TGN-R only),
M_uv = sum_w phi_L(H_uw) phi_R(H_wv) + sum_{t_uvw != 0} (g([P_uvw, t_uvw]) - g([P_uvw, 0])),
H'_uv = H_uv + U([H_uv, M_uv])."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from twl.neural.nn.ternary import BIT_ORDER

N_BITS = len(BIT_ORDER)


def center_scale(T: Tensor, pair_mask: Tensor, n2: Tensor) -> Tensor:
    """nu: centre each channel over the pairs of a graph, then divide by one RMS per graph."""
    mu = (T * pair_mask).sum((1, 2), keepdim=True) / n2
    T = (T - mu) * pair_mask
    rms = ((T * T).sum((1, 2, 3), keepdim=True) / (n2 * T.size(-1))).sqrt()
    return T / (rms + 1e-6)


class TGNLayer(nn.Module):
    """One PPGN layer, optionally conditioned on the ternary rotation relation.

    Args:
        use_topology:  False gives ordinary PPGN, the same backbone without g.
        normalize:     apply nu to phi_L(H), phi_R(H) and M, as TGN-D does.
    """

    def __init__(self, channels: int, use_topology: bool = True, normalize: bool = False):
        super().__init__()
        self.channels = channels
        self.use_topology = use_topology
        self.normalize = normalize
        self.phi_L = nn.Sequential(
            nn.Linear(channels, channels), nn.ReLU(), nn.Linear(channels, channels)
        )
        self.phi_R = nn.Sequential(
            nn.Linear(channels, channels), nn.ReLU(), nn.Linear(channels, channels)
        )
        self.U = nn.Sequential(
            nn.Linear(2 * channels, channels), nn.ReLU(), nn.Linear(channels, channels)
        )
        if use_topology:
            self.g = nn.Sequential(
                nn.Linear(channels + N_BITS, channels),
                nn.GELU(),
                nn.Linear(channels, channels),
            )
            # The correction starts at zero; the bias of this layer cancels in the difference.
            nn.init.zeros_(self.g[-1].weight)
        else:
            self.g = None

    def delta(self, P: Tensor, bits: Tensor) -> Tensor:
        """g([P, t]) - g([P, 0]); zero wherever t is zero, by construction."""
        zeros = torch.zeros_like(bits)
        return self.g(torch.cat([P, bits], dim=-1)) - self.g(torch.cat([P, zeros], dim=-1))

    def forward(
        self,
        H: Tensor,
        pair_mask: Tensor,
        tri: tuple[Tensor, Tensor, Tensor, Tensor] | None = None,
        bits: Tensor | None = None,
    ) -> Tensor:
        """
        Args:
            H:         (B, N, N, C) pair states, padded.
            pair_mask: (B, N, N, 1), 1 where both endpoints are real vertices.
            tri:       (b, u, v, w) index tensors of the triples with t != 0.
            bits:      (S, 6) the joint types of those triples.
        """
        L = self.phi_L(H) * pair_mask  # padded w are zero
        R = self.phi_R(H) * pair_mask
        if self.normalize:
            n2 = pair_mask.sum((1, 2, 3), keepdim=True)
            L, R = center_scale(L, pair_mask, n2), center_scale(R, pair_mask, n2)
        M = torch.einsum("buwc,bwvc->buvc", L, R)

        if self.use_topology and tri is not None and tri[0].numel():
            b, u, v, w = tri
            P = L[b, u, w] * R[b, w, v]  # (S, C)
            M = M.index_put((b, u, v), self.delta(P, bits), accumulate=True)

        if self.normalize:
            M = center_scale(M, pair_mask, n2)
        out = self.U(torch.cat([H, M], dim=-1))
        return (out + H) * pair_mask
