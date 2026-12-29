"""Rotation systems on darts, the rows of edge_index: ``eta[i]`` is the reverse of dart i (tau),
``pi[i]`` the next dart out of its source in cyclic order (sigma); and ``pi_from_coordinates``."""

import math

import torch
from torch import Tensor

#: Shorter projections count as along the axis.
LOCAL_SUM_TOL = 0.1

#: Azimuths closer than this count as equal.
ANGLE_TIE_TOL = 1e-4

#: Below this |det| a degree-3 centre counts as planar.
TAU_TOL = 0.1

#: Whether a reflection acts on pi as pi -> pi^-1.
REFLECTION_INVERTS_PI = {
    "faces": True,
    "coordinates": False,
}


def reflection_inverts_pi(rule: str) -> bool:
    """Is pi^-1 the mirror rotation system under this rule?"""
    if rule not in REFLECTION_INVERTS_PI:
        raise ValueError(f"unknown rotation rule {rule!r}")
    return REFLECTION_INVERTS_PI[rule]


def mirror_is_sound(rule: str, has_pi_mirror: bool) -> bool:
    """Whether a correct mirror is available: the record carries ``pi_mirror``, or pi^-1 is the
    mirror under this rule."""
    return bool(has_pi_mirror) or reflection_inverts_pi(rule)


def invert_pi(pi: Tensor) -> Tensor:
    """The reversed rotation system: every cyclic order walked backwards; the mirror only under
    the faces rule."""
    inv = torch.empty_like(pi)
    inv[pi] = torch.arange(pi.numel(), device=pi.device, dtype=pi.dtype)
    return inv


def group_by_src(src: Tensor) -> tuple[Tensor, list[int]]:
    """Darts grouped by source: the order, and where each vertex's block starts."""
    order = torch.argsort(src, stable=True)
    grouped = src[order]
    boundaries = (
        torch.nonzero(
            torch.cat(
                [torch.tensor([True], device=src.device), grouped[1:] != grouped[:-1]]
            )
        )
        .flatten()
        .tolist()
    )
    boundaries.append(int(src.numel()))
    return order, boundaries


def assert_one_cycle_per_vertex(
    pi: Tensor,
    src: Tensor,
    order: Tensor | None,
    boundaries: list[int] | None,
    where: str,
) -> None:
    """Raise unless pi is exactly one cycle per vertex over that vertex's darts."""
    if pi.numel() == 0:
        return
    if order is None or boundaries is None:
        order, boundaries = group_by_src(src)
    if not torch.equal(src[pi], src):
        raise ValueError(f"{where}: pi moves a dart to another vertex")

    device = pi.device
    starts = torch.tensor(boundaries[:-1], device=device)
    deg = torch.tensor(
        [boundaries[i + 1] - boundaries[i] for i in range(len(boundaries) - 1)],
        device=device,
    )
    first = order[starts]
    cur = pi[first]
    steps = torch.ones_like(deg)
    home = cur == first
    for _ in range(int(deg.max()) - 1):
        if bool(home.all()):
            break
        moving = ~home
        cur = torch.where(moving, pi[cur], cur)
        steps = steps + moving.long()
        home = home | (cur == first)
    if not torch.equal(steps, deg):
        bad = int((steps != deg).nonzero()[0])
        raise ValueError(
            f"{where}: vertex {int(src[first[bad]])} has degree {int(deg[bad])} "
            f"but its darts form a cycle of length {int(steps[bad])}; a "
            "rotation system must be exactly one cycle per vertex"
        )


def pi_from_coordinates(pos: Tensor, edge_index: Tensor) -> Tensor:
    """A cyclic order at every atom from its bond directions.

    Neighbours are taken in canonical (RDKit) index order with unit bond
    directions e_v.  Degree <= 2 has one cyclic order.  At degree 3 the sign of
    t = det(e_a, e_b, e_c) picks (a, b, c) for t < -TAU_TOL and (a, c, b) for
    t > TAU_TOL; otherwise the centre is planar and keeps (a, b, c).  At degree
    >= 4 the least-indexed neighbour r is the axis and the others follow by
    azimuth about it, ties within ANGLE_TIE_TOL and bonds along the axis in
    canonical order.

    Args:
        pos:        (N, 3) positions
        edge_index: (2, E) directed edges; each undirected edge appears twice

    Returns:
        pi: (E,) long tensor, a permutation of {0, ..., E-1}
    """
    src, dst = edge_index[0], edge_index[1]
    E = edge_index.shape[1]
    device = pos.device

    pi = torch.arange(E, dtype=torch.long, device=device)
    offsets = pos[dst] - pos[src]  # (E, 3)

    order = torch.argsort(src, stable=True)
    src_sorted = src[order]
    boundaries = (
        torch.nonzero(
            torch.cat(
                [torch.tensor([True], device=device), src_sorted[1:] != src_sorted[:-1]]
            )
        )
        .flatten()
        .tolist()
    )
    boundaries.append(E)

    for bi in range(len(boundaries) - 1):
        lo, hi = boundaries[bi], boundaries[bi + 1]
        out = order[lo:hi]
        d = out.numel()
        if d == 0:
            continue
        if d == 1:
            pi[out[0]] = out[0]
            continue
        if d == 2:
            pi[out[0]] = out[1]
            pi[out[1]] = out[0]
            continue

        D = offsets[out]  # (d, 3)

        units = D / D.norm(dim=1, keepdim=True).clamp(min=1e-12)
        if d >= 4:
            nb_order = torch.argsort(dst[out])
            ref = int(nb_order[0])
            axis = units[ref]
            b1, seed = None, None
            for cand in nb_order[1:].tolist():
                trial = units[cand] - axis * torch.dot(units[cand], axis)
                if float(torch.linalg.norm(trial)) > LOCAL_SUM_TOL:
                    b1, seed = trial, cand
                    break
            if b1 is None:
                by_index = torch.argsort(dst[out])
                ring = out[by_index]
                pi[ring] = torch.roll(ring, -1)
                continue
            b1 = b1 / torch.linalg.norm(b1)
            b2 = torch.linalg.cross(axis, b1)
            rest = torch.tensor([i for i in range(d) if i != ref], device=device)
            u_rest = units[rest]
            x, y = u_rest @ b1, u_rest @ b2
            radial = torch.sqrt(x * x + y * y)
            placed = radial > LOCAL_SUM_TOL
            ang = torch.atan2(y, x)
            seed_pos = int((rest == seed).nonzero()[0])
            rel = (
                torch.remainder(ang - ang[seed_pos] + math.pi, 2 * math.pi)
                - math.pi
            )
            rel = torch.where(
                rel <= -math.pi + ANGLE_TIE_TOL, torch.full_like(rel, math.pi), rel
            )
            sel, rel_sel = rest[placed], rel[placed]
            canonical = torch.argsort(dst[out][sel])
            sel, rel_sel = sel[canonical], rel_sel[canonical]
            by_angle = torch.argsort(rel_sel, stable=True)
            sel, rel_sel = sel[by_angle], rel_sel[by_angle]
            nb_of = dst[out][sel].tolist()
            rels = rel_sel.tolist()
            grouped: list[int] = []
            start = 0
            for i in range(1, len(rels) + 1):
                if i < len(rels) and rels[i] - rels[i - 1] <= ANGLE_TIE_TOL:
                    continue
                block = sorted(range(start, i), key=lambda j: nb_of[j])
                grouped.extend(block)
                start = i
            ordered = sel[torch.tensor(grouped, device=device, dtype=torch.long)]
            leftover = rest[~placed]
            if leftover.numel():
                leftover = leftover[torch.argsort(dst[out][leftover])]
            cyc = torch.cat([torch.tensor([ref], device=device), ordered, leftover])
            ring = out[cyc]
            pi[ring] = torch.roll(ring, -1)
            continue
        else:
            nb = torch.argsort(dst[out])
            tau = float(torch.det(units[nb]))
            if abs(tau) > TAU_TOL:
                ring = out[nb if tau < 0 else nb[[0, 2, 1]]]
            else:
                ring = out[nb]
            pi[ring] = torch.roll(ring, -1)
            continue

    if E and not torch.equal(pi.sort().values, torch.arange(E, device=device)):
        raise ValueError(
            "pi_from_coordinates produced a pi that is not a "
            "permutation; some vertex's darts were left unassigned"
        )
    assert_one_cycle_per_vertex(pi, src, order, boundaries, "pi_from_coordinates")
    return pi


def compute_eta(edge_index: Tensor) -> Tensor:
    """The involution eta: eta[i] is the index of the reverse dart of dart i."""
    src, dst = edge_index[0], edge_index[1]
    E = edge_index.shape[1]

    edge_to_idx = {(src[i].item(), dst[i].item()): i for i in range(E)}
    eta = torch.full((E,), -1, dtype=torch.long)
    for i in range(E):
        j = edge_to_idx.get((dst[i].item(), src[i].item()))
        if j is not None:
            eta[i] = j

    return eta
