"""Cyclic windows: for a dart i = (u -> v) the window of length k is w_0 = u,
w_p = dst[pi^p[eta[i]]] for p = 1..k-1; slots past deg(v) are masked."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class CyclicWindows:
    """Per-dart windows over the rotation system.

    ``index[i, p]``  node id of the p-th entry of dart i's window
    ``valid[i, p]``  False where the slot is padding
    ``dst[i]``       the node dart i aggregates into
    ``k``            window length
    """

    index: Tensor  # (E, k) long
    valid: Tensor  # (E, k) bool
    dst: Tensor  # (E,) long
    k: int

    def to(self, device) -> "CyclicWindows":
        return CyclicWindows(
            self.index.to(device), self.valid.to(device), self.dst.to(device), self.k
        )


def build_windows(edge_index: Tensor, pi: Tensor, eta: Tensor, k: int) -> CyclicWindows:
    """One cyclic window per dart."""
    if k < 1:
        raise ValueError("k must be at least 1")
    src, dst = edge_index[0], edge_index[1]
    E = src.numel()
    idx = [src]
    ok = [torch.ones(E, dtype=torch.bool, device=src.device)]
    cur = eta
    wrapped = torch.zeros(E, dtype=torch.bool, device=src.device)
    for _ in range(1, k):
        cur = pi[cur]
        idx.append(dst[cur])
        wrapped = wrapped | (cur == eta)
        ok.append(~wrapped)
    return CyclicWindows(torch.stack(idx, dim=1), torch.stack(ok, dim=1), dst, k)


def gather(x: Tensor, windows: CyclicWindows, edge_attr: Tensor | None = None) -> Tensor:
    """Flatten each window into one feature row, (E, k*F [+ edge_dim]); padded slots are zero."""
    feats = x[windows.index]  # (E, k, F)
    if not bool(windows.valid.all()):
        feats = feats * windows.valid.unsqueeze(-1).to(feats.dtype)
    flat = feats.reshape(feats.size(0), -1)
    if edge_attr is not None:
        flat = torch.cat([flat, edge_attr], dim=-1)
    return flat
