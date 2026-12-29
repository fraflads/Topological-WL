"""The refinement engines ``wl_colors`` (WL), ``cwl_colors`` (CWL) and ``kwl_colors`` (k-WL on a
relational structure); each returns the colour history, ``history[t]`` after t rounds."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from itertools import product
from typing import Hashable, Sequence

from twl.express.graph import EmbeddedGraph
from twl.express.structures import RelStructure

#: Largest aggregate k-WL will build, n**(k+1) entries.
MAX_AGGREGATE = 8_000_000


def _intern(keys: Sequence[Hashable]) -> list[int]:
    """Dense colour ids, assigned in order of first appearance (deterministic)."""
    table: dict[Hashable, int] = {}
    out = [0] * len(keys)
    for i, key in enumerate(keys):
        got = table.get(key)
        if got is None:
            got = len(table)
            table[key] = got
        out[i] = got
    return out


def _classes(colors: Sequence[int]) -> int:
    return len(set(colors))


# --- atomic types -----------------------------------------------------------


@lru_cache(maxsize=None)
def _index_maps(length: int, arity: int) -> tuple[tuple[int, ...], ...]:
    return tuple(product(range(length), repeat=arity))


@lru_cache(maxsize=None)
def _extension_maps(length: int, arity: int) -> tuple[tuple[int, ...], ...]:
    """Index maps over [length+1]^arity that mention the last position."""
    return tuple(m for m in _index_maps(length + 1, arity) if length in m)


def atomic_type(struct: RelStructure, vs: tuple[int, ...]) -> tuple[bool, ...]:
    """atp_A(vs): equality bits for i<j, then membership over all index maps."""
    length = len(vs)
    bits = [vs[i] == vs[j] for i in range(length) for j in range(i + 1, length)]
    for rel in struct.relations:
        tuples = rel.tuples
        bits.extend(
            tuple(vs[i] for i in m) in tuples for m in _index_maps(length, rel.arity)
        )
    return tuple(bits)


def _extension_bits(
    struct: RelStructure, vs: tuple[int, ...], w: int
) -> tuple[bool, ...]:
    """The part of atp(vs, w) not carried by atp(vs); the pair recovers atp(vs, w)."""
    length = len(vs)
    ext = vs + (w,)
    bits = [vs[i] == w for i in range(length)]
    for rel in struct.relations:
        tuples = rel.tuples
        bits.extend(
            tuple(ext[i] for i in m) in tuples
            for m in _extension_maps(length, rel.arity)
        )
    return tuple(bits)


# --- k-WL -------------------------------------------------------------------


def _kwl1_sparse(
    struct: RelStructure,
    *,
    count_free: bool,
    max_iterations: int | None,
    parts: Sequence[int] | None = None,
) -> list[list[int]]:
    """k=1 aggregation over related elements only, equal to the dense path; ``parts`` as in
    :func:`kwl_colors`."""
    n = struct.n
    binary = [r for r in struct.relations if r.arity == 2]
    part_of = list(parts) if parts is not None else [0] * n

    pattern: list[dict[int, int]] = [dict() for _ in range(n)]
    for i, rel in enumerate(binary):
        for a, b in rel.tuples:
            pattern[a][b] = pattern[a].get(b, 0) | (1 << (2 * i))
            pattern[b][a] = pattern[b].get(a, 0) | (1 << (2 * i + 1))

    colors = _intern([atomic_type(struct, (v,)) for v in range(n)])
    history = [list(colors)]
    rounds = 0
    while max_iterations is None or rounds < max_iterations:
        totals: dict[int, Counter[int]] = {}
        for u in range(n):
            totals.setdefault(part_of[u], Counter())[colors[u]] += 1
        sigs: list[Hashable] = []
        for v in range(n):
            total = totals[part_of[v]]
            related: Counter[int] = Counter()
            entries: list[tuple[int, int, int]] = []
            for w, pat in pattern[v].items():
                if w == v or part_of[w] != part_of[v]:
                    continue
                entries.append((0, pat, colors[w]))
                related[colors[w]] += 1
            entries.append((1, pattern[v].get(v, 0), colors[v]))
            rest = []
            for colour, count in total.items():
                left = count - related[colour] - (1 if colors[v] == colour else 0)
                if left > 0:
                    rest.append(colour if count_free else (colour, left))
            if count_free:
                key = (tuple(sorted(set(entries))), tuple(sorted(rest)))
            else:
                key = (tuple(sorted(entries)), tuple(sorted(rest)))
            sigs.append((colors[v], key))
        new_colors = _intern(sigs)
        rounds += 1
        if _classes(new_colors) == _classes(colors):
            break
        colors = new_colors
        history.append(colors)
    return history


def kwl_colors(
    struct: RelStructure,
    k: int,
    *,
    count_free: bool = False,
    atp_in_aggregate: bool = True,
    max_iterations: int | None = None,
    sparse: bool = True,
    parts: Sequence[int] | None = None,
) -> list[list[int]]:
    """k-dimensional WL (folklore) on a relational structure.

    ``atp_in_aggregate=False`` drops the atp(v,w) term, redundant when every
    relation has arity <= k.  With ``parts`` (which side of a disjoint union each
    element is from) a tuple inside one part aggregates over that part only.
    """
    if k < 1:
        raise ValueError("k must be at least 1.")
    if k == 1 and sparse and atp_in_aggregate and struct.max_arity <= 2:
        return _kwl1_sparse(
            struct,
            count_free=count_free,
            max_iterations=max_iterations,
            parts=parts,
        )
    n = struct.n
    size = n**k
    if size * n > MAX_AGGREGATE:
        raise ValueError(
            f"k={k} on {n} elements needs {size * n} aggregate entries "
            f"(limit {MAX_AGGREGATE})."
        )

    tuples = list(product(range(n), repeat=k))
    powers = [n ** (k - 1 - i) for i in range(k)]

    atp_ids = _intern([atomic_type(struct, vs) for vs in tuples])

    ext_ids: list[int] | None = None
    if atp_in_aggregate:
        ext_table: dict[Hashable, int] = {}
        ext_ids = [0] * (size * n)
        for t, vs in enumerate(tuples):
            base = t * n
            head = atp_ids[t]
            for w in range(n):
                key = (head, _extension_bits(struct, vs, w))
                got = ext_table.get(key)
                if got is None:
                    got = len(ext_table)
                    ext_table[key] = got
                ext_ids[base + w] = got

    tuple_ws: list[Sequence[int]] | None = None
    if parts is not None:
        members: dict[int, list[int]] = {}
        for i, p in enumerate(parts):
            members.setdefault(p, []).append(i)
        whole = range(n)
        tuple_ws = [
            members[parts[vs[0]]] if len({parts[v] for v in vs}) == 1 else whole
            for vs in tuples
        ]

    colors = list(atp_ids)
    history = [list(colors)]
    rounds = 0
    while max_iterations is None or rounds < max_iterations:
        sigs: list[Hashable] = []
        for t, vs in enumerate(tuples):
            base = t * n
            agg = []
            for w in range(n) if tuple_ws is None else tuple_ws[t]:
                subs = tuple(colors[t + (w - vs[i]) * powers[i]] for i in range(k))
                agg.append((ext_ids[base + w], subs) if ext_ids is not None else subs)
            key = tuple(sorted(set(agg))) if count_free else tuple(sorted(agg))
            sigs.append((colors[t], key))
        new_colors = _intern(sigs)
        rounds += 1
        # new_colors refines colors, so equal class counts mean the partition is stable.
        if _classes(new_colors) == _classes(colors):
            break
        colors = new_colors
        history.append(colors)
    return history


# --- WL and CWL -----------------------------------------------------------


def wl_colors(
    adj: tuple[tuple[int, ...], ...],
    *,
    max_iterations: int | None = None,
    initial: Sequence[Hashable] | None = None,
) -> list[list[int]]:
    """Classical colour refinement; ``initial`` seeds it (see `cwl_colors`)."""
    n = len(adj)
    colors = [0] * n if initial is None else _intern(list(initial))
    history = [list(colors)]
    rounds = 0
    while max_iterations is None or rounds < max_iterations:
        sigs = [(colors[v], tuple(sorted(colors[u] for u in adj[v]))) for v in range(n)]
        new_colors = _intern(sigs)
        rounds += 1
        if _classes(new_colors) == _classes(colors):
            break
        colors = new_colors
        history.append(colors)
    return history


def canonical_cyclic(seq: Sequence[int]) -> tuple[int, ...]:
    """Least representative of the cyclic class ``(a_1,...,a_d)_~``."""
    base = tuple(seq)
    if len(base) <= 1:
        return base
    return min(base[i:] + base[:i] for i in range(len(base)))


def cwl_colors(
    graph: EmbeddedGraph,
    *,
    max_iterations: int | None = None,
    initial: Sequence[Hashable] | None = None,
) -> list[list[int]]:
    """Cyclic Weisfeiler--Leman; ``initial`` seeds the colouring for inputs
    whose vertices are not interchangeable (the kWL path reads unary relations)."""
    if not graph.has_rotation:
        raise ValueError("CWL requires a rotation system.")
    rot = graph.rotation
    assert rot is not None
    n = graph.n
    colors = [0] * n if initial is None else _intern(list(initial))
    history = [list(colors)]
    rounds = 0
    while max_iterations is None or rounds < max_iterations:
        sigs = [
            (colors[v], canonical_cyclic([colors[u] for u in rot[v]])) for v in range(n)
        ]
        new_colors = _intern(sigs)
        rounds += 1
        if _classes(new_colors) == _classes(colors):
            break
        colors = new_colors
        history.append(colors)
    return history
