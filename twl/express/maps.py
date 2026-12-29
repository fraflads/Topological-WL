"""Rotation systems as combinatorial maps: darts, sigma, tau, faces, genus, and the equivalence
test that serves as ground truth."""

from __future__ import annotations

from collections import deque

from twl.express.graph import EmbeddedGraph

# --- basic graph predicates -------------------------------------------------


def is_connected(adj: tuple[tuple[int, ...], ...]) -> bool:
    n = len(adj)
    if n == 0:
        return True
    seen = {0}
    queue = deque([0])
    while queue:
        v = queue.popleft()
        for u in adj[v]:
            if u not in seen:
                seen.add(u)
                queue.append(u)
    return len(seen) == n


def min_degree(graph: EmbeddedGraph) -> int:
    return min((len(a) for a in graph.adj), default=0)


# --- darts, sigma, tau ------------------------------------------------------


def darts(graph: EmbeddedGraph) -> tuple[tuple[int, int], ...]:
    """The dart set, listed vertex by vertex in rotation order."""
    out: list[tuple[int, int]] = []
    for u in range(graph.n):
        cycle = graph.rotation[u] if graph.has_rotation else graph.adj[u]
        out.extend((u, v) for v in cycle)
    return tuple(out)


def sigma_tau(
    graph: EmbeddedGraph,
) -> tuple[
    tuple[tuple[int, int], ...],
    dict[tuple[int, int], int],
    tuple[int, ...],
    tuple[int, ...],
]:
    """Return ``(darts, index, sigma, tau)`` as permutations of dart indices."""
    if not graph.has_rotation:
        raise ValueError("sigma requires a rotation system.")
    ds = darts(graph)
    index = {d: i for i, d in enumerate(ds)}
    sigma = [0] * len(ds)
    tau = [0] * len(ds)
    for i, (u, v) in enumerate(ds):
        cycle = graph.rotation[u]
        nxt = cycle[(cycle.index(v) + 1) % len(cycle)]
        sigma[i] = index[(u, nxt)]
        tau[i] = index[(v, u)]
    return ds, index, tuple(sigma), tuple(tau)


def face_permutation(sigma: tuple[int, ...], tau: tuple[int, ...]) -> tuple[int, ...]:
    """phi = sigma . tau  (apply tau first): the next dart along a face."""
    return tuple(sigma[tau[d]] for d in range(len(sigma)))


def faces(graph: EmbeddedGraph) -> list[list[tuple[int, int]]]:
    """Facial walks, as cycles of darts."""
    ds, _, sigma, tau = sigma_tau(graph)
    phi = face_permutation(sigma, tau)
    seen = [False] * len(ds)
    out: list[list[tuple[int, int]]] = []
    for start in range(len(ds)):
        if seen[start]:
            continue
        cycle: list[tuple[int, int]] = []
        d = start
        while not seen[d]:
            seen[d] = True
            cycle.append(ds[d])
            d = phi[d]
        out.append(cycle)
    return out


def genus(graph: EmbeddedGraph) -> int:
    """Genus of the surface carrying the cellular embedding (Euler's formula)."""
    f = len(faces(graph))
    return (2 - (graph.n - graph.m + f)) // 2


def face_sizes(graph: EmbeddedGraph) -> tuple[int, ...]:
    return tuple(sorted(len(f) for f in faces(graph)))


# --- isomorphism (ground truth) ---------------------------------------------


def graph_isomorphisms(
    adj1: tuple[tuple[int, ...], ...], adj2: tuple[tuple[int, ...], ...]
):
    """Yield every adjacency-preserving bijection ``phi`` from graph1 to graph2."""
    n = len(adj1)
    if n != len(adj2):
        return
    sets1 = [set(a) for a in adj1]
    sets2 = [set(a) for a in adj2]
    deg1 = [len(a) for a in adj1]
    deg2 = [len(a) for a in adj2]
    if sorted(deg1) != sorted(deg2):
        return

    perm = [-1] * n
    used = [False] * n

    def rec(v: int):
        if v == n:
            yield tuple(perm)
            return
        for img in range(n):
            if used[img] or deg2[img] != deg1[v]:
                continue
            if any((u in sets1[v]) != (perm[u] in sets2[img]) for u in range(v)):
                continue
            perm[v] = img
            used[img] = True
            yield from rec(v + 1)
            used[img] = False
            perm[v] = -1

    yield from rec(0)


def same_cyclic(a: tuple[int, ...], b: tuple[int, ...]) -> bool:
    if len(a) != len(b):
        return False
    if not a:
        return True
    return any(b[i:] + b[:i] == a for i in range(len(b)))


def rotation_isomorphic(g1: EmbeddedGraph, g2: EmbeddedGraph) -> bool:
    """Ground truth for ``(G,pi) ~_r (G',pi')``: some graph isomorphism carries every cyclic order."""
    if not (g1.has_rotation and g2.has_rotation):
        raise ValueError("Both graphs need rotation systems.")
    if g1.n != g2.n or g1.m != g2.m:
        return False
    rot1, rot2 = g1.rotation, g2.rotation
    assert rot1 is not None and rot2 is not None
    for phi in graph_isomorphisms(g1.adj, g2.adj):
        if all(
            same_cyclic(tuple(phi[w] for w in rot1[v]), rot2[phi[v]])
            for v in range(g1.n)
        ):
            return True
    return False

