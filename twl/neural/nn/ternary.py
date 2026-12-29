"""The ternary rotation relation T(x, y, z) <=> pi_x(y) = z, and the sparse triples (u, v, w)
with their six instance bits t(u, v, w)."""

from __future__ import annotations

import torch
from torch import Tensor

#: Bit order of t, as (x, y, z) index triples into (u, v, w) = (0, 1, 2).
BIT_ORDER: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2),  # T(u, v, w)
    (0, 2, 1),  # T(u, w, v)
    (1, 0, 2),  # T(v, u, w)
    (1, 2, 0),  # T(v, w, u)
    (2, 0, 1),  # T(w, u, v)
    (2, 1, 0),  # T(w, v, u)
)


def rotation_map(edge_index: Tensor, pi: Tensor) -> dict[tuple[int, int], int]:
    """{(x, y): z} for every dart (x -> y), where pi_x(y) = z."""
    src, dst = edge_index[0].tolist(), edge_index[1].tolist()
    nxt = edge_index[1][pi].tolist()
    return {(src[i], dst[i]): nxt[i] for i in range(len(src))}


def ternary_triples(edge_index: Tensor, pi: Tensor) -> tuple[Tensor, Tensor]:
    """Triples (u, v, w) with t != 0, and their six bits.

    Returns:
        index: (3, S) long -- rows u, v, w
        bits:  (S, 6) float -- t in BIT_ORDER
    """
    rot = rotation_map(edge_index, pi)

    cand: set[tuple[int, int, int]] = set()
    for (x, y), z in rot.items():
        if x == y or x == z or y == z:
            continue  # y == z is the deg(x) == 1 case
        cand.add((x, y, z))
        cand.add((x, z, y))
        cand.add((y, x, z))
        cand.add((y, z, x))
        cand.add((z, x, y))
        cand.add((z, y, x))

    if not cand:
        return (torch.zeros(3, 0, dtype=torch.long), torch.zeros(0, len(BIT_ORDER)))

    triples = sorted(cand)
    bits = torch.zeros(len(triples), len(BIT_ORDER))
    for r, tri in enumerate(triples):
        for b, (i, j, k) in enumerate(BIT_ORDER):
            if rot.get((tri[i], tri[j])) == tri[k]:
                bits[r, b] = 1.0
    return torch.tensor(triples, dtype=torch.long).t().contiguous(), bits


def shuffled_pi(edge_index: Tensor, pi: Tensor, generator: torch.Generator) -> Tensor:
    """A rotation system with each vertex's cyclic order independently shuffled."""
    src = edge_index[0]
    out = pi.clone()
    for x in torch.unique(src).tolist():
        darts = (src == x).nonzero(as_tuple=True)[0]
        if darts.numel() < 3:
            continue  # degree <= 2: only one cyclic order
        perm = darts[torch.randperm(darts.numel(), generator=generator)]
        out[perm] = torch.roll(perm, -1)
    return out
