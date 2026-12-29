"""An embedded graph as a finite relational structure: ``graph_structure`` <V; E> (kWL),
``rotation_structure`` <V; E, T> with T(x, y, z) <=> pi_x(y) = z (kWL-R) and ``dart_structure``
<D; R_sigma, R_tau> (kWL-D)."""

from __future__ import annotations

from dataclasses import dataclass

from twl.express.graph import EmbeddedGraph
from twl.express.maps import sigma_tau


@dataclass(frozen=True)
class Relation:
    name: str
    arity: int
    tuples: frozenset[tuple[int, ...]]


@dataclass(frozen=True)
class RelStructure:
    n: int
    relations: tuple[Relation, ...]
    labels: tuple[str, ...] | None = None

    @property
    def vocabulary(self) -> tuple[tuple[str, int], ...]:
        return tuple((r.name, r.arity) for r in self.relations)

    @property
    def max_arity(self) -> int:
        return max((r.arity for r in self.relations), default=0)


def graph_structure(graph: EmbeddedGraph) -> RelStructure:
    """<V; E>, with E symmetric."""
    edges = frozenset((u, v) for u in range(graph.n) for v in graph.adj[u])
    return RelStructure(
        n=graph.n,
        relations=(Relation("E", 2, edges),),
        labels=graph.labels,
    )


def rotation_structure(graph: EmbeddedGraph) -> RelStructure:
    """<V; E, T> with T(x,y,z) <=> pi_x(y) = z."""
    if not graph.has_rotation:
        raise ValueError("rotation_structure requires a rotation system.")
    rot = graph.rotation
    assert rot is not None
    edges = frozenset((u, v) for u in range(graph.n) for v in graph.adj[u])
    triples = frozenset(
        (x, cycle[i], cycle[(i + 1) % len(cycle)])
        for x, cycle in enumerate(rot)
        for i in range(len(cycle))
    )
    return RelStructure(
        n=graph.n,
        relations=(Relation("E", 2, edges), Relation("T", 3, triples)),
        labels=graph.labels,
    )


def dart_structure(graph: EmbeddedGraph) -> RelStructure:
    """<D; R_sigma, R_tau> with R_s(d,e) <=> e = sigma(d), R_t(d,e) <=> e = tau(d)."""
    ds, _, sigma, tau = sigma_tau(graph)
    r_sigma = frozenset((d, sigma[d]) for d in range(len(ds)))
    r_tau = frozenset((d, tau[d]) for d in range(len(ds)))
    labels = tuple(f"{graph.labels[u]}->{graph.labels[v]}" for u, v in ds)
    return RelStructure(
        n=len(ds),
        relations=(Relation("Rs", 2, r_sigma), Relation("Rt", 2, r_tau)),
        labels=labels,
    )


def disjoint_union(
    a: RelStructure, b: RelStructure
) -> tuple[RelStructure, tuple[int, ...]]:
    """Union of two structures over one vocabulary, plus ``owner``: 0 for elements
    of ``a``, 1 for elements of ``b``."""
    if a.vocabulary != b.vocabulary:
        raise ValueError(f"Vocabulary mismatch: {a.vocabulary} vs {b.vocabulary}")
    off = a.n
    relations = tuple(
        Relation(
            ra.name,
            ra.arity,
            ra.tuples | frozenset(tuple(x + off for x in t) for t in rb.tuples),
        )
        for ra, rb in zip(a.relations, b.relations)
    )
    labels = None
    if a.labels is not None and b.labels is not None:
        labels = tuple(f"A:{x}" for x in a.labels) + tuple(f"B:{x}" for x in b.labels)
    owner = (0,) * a.n + (1,) * b.n
    return RelStructure(n=a.n + b.n, relations=relations, labels=labels), owner
