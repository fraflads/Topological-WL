"""Run the refinements on a pair of embedded graphs and report which separate them: the two
inputs are refined as one disjoint union and compared on the tuples inside one side."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import product

from twl.express.graph import EmbeddedGraph
from twl.express.structures import (
    dart_structure,
    disjoint_union,
    graph_structure,
    rotation_structure,
)
from twl.express.wl import cwl_colors, kwl_colors, wl_colors

_ENCODERS = {
    "graph": graph_structure,
    "R": rotation_structure,
    "D": dart_structure,
}

#: Universe each encoder builds: vertices or darts.
_UNIVERSE = {"graph": "V", "R": "V", "D": "D"}


@dataclass(frozen=True)
class Method:
    name: str
    kind: str  # "wl" | "cwl" | "kwl"
    k: int | None = None
    encoder: str | None = None
    count_free: bool = False

    @property
    def needs_rotation(self) -> bool:
        return self.kind == "cwl" or self.encoder in ("R", "D")

    @property
    def universe(self) -> str:
        return _UNIVERSE.get(self.encoder or "graph", "V")


def _registry() -> dict[str, Method]:
    out: dict[str, Method] = {
        "WL": Method("WL", "wl"),
        "CWL": Method("CWL", "cwl"),
    }
    # At a completeness threshold counting and count-free agree, so only cf is kept.
    both = ("counting", "cf")
    kwl_specs = [
        ("WL", "graph", {2: both, 3: both}),  # baselines, never complete
        ("TWL-R", "R", {2: both, 3: ("cf",)}),  # complete at k=3
        ("TWL-D", "D", {1: both, 2: ("cf",)}),  # complete at k=2
    ]
    for suffix, encoder, dims in kwl_specs:
        for k, variants in dims.items():
            for variant in variants:
                count_free = variant == "cf"
                name = f"{k}{suffix}" + ("-cf" if count_free else "")
                out[name] = Method(
                    name, "kwl", k=k, encoder=encoder, count_free=count_free
                )
    return out


METHODS: dict[str, Method] = _registry()

#: Display order for the CLI table.
METHOD_ORDER: tuple[str, ...] = (
    "WL",
    "2WL-cf",
    "2WL",
    "3WL-cf",
    "3WL",
    "CWL",
    "2TWL-R-cf",
    "2TWL-R",
    "3TWL-R-cf",
    "1TWL-D-cf",
    "1TWL-D",
    "2TWL-D-cf",
)


@dataclass(frozen=True)
class Result:
    name: str
    distinguished: bool
    first_iteration: int | None
    iterations: int
    colors_a: int
    colors_b: int
    universe: str
    tuples: int


def union_graph(
    g1: EmbeddedGraph, g2: EmbeddedGraph
) -> tuple[EmbeddedGraph, tuple[int, ...]]:
    """Disjoint union of two graphs, with a per-vertex owner array."""
    off = g1.n
    labels = tuple(f"A:{x}" for x in g1.labels) + tuple(f"B:{x}" for x in g2.labels)
    adj = g1.adj + tuple(tuple(v + off for v in nb) for nb in g2.adj)
    rotation = None
    if g1.has_rotation and g2.has_rotation:
        assert g1.rotation is not None and g2.rotation is not None
        rotation = g1.rotation + tuple(
            tuple(v + off for v in cyc) for cyc in g2.rotation
        )
    owner = (0,) * g1.n + (1,) * g2.n
    return EmbeddedGraph(labels=labels, adj=adj, rotation=rotation), owner


def _tuple_owners(owner: tuple[int, ...], k: int) -> list[int]:
    """Owner of each flat k-tuple index, or -1 when the tuple straddles sides."""
    n = len(owner)
    out = [-1] * (n**k)
    for t, vs in enumerate(product(range(n), repeat=k)):
        sides = {owner[v] for v in vs}
        out[t] = sides.pop() if len(sides) == 1 else -1
    return out


def _sides(colors: list[int], towner: list[int]) -> tuple[Counter, Counter]:
    left: Counter = Counter()
    right: Counter = Counter()
    for t, c in enumerate(colors):
        side = towner[t]
        if side == 0:
            left[c] += 1
        elif side == 1:
            right[c] += 1
    return left, right


def _separated(left, right, count_free: bool) -> bool:
    """Count-free methods compare the colour sets, counting methods the multisets."""
    if count_free:
        return set(left) != set(right)
    return left != right


def _first_separating(history: list[list[int]], towner: list[int], count_free: bool) -> int | None:
    for t, colors in enumerate(history):
        left, right = _sides(colors, towner)
        if _separated(left, right, count_free):
            return t
    return None


def _result_from_history(
    method: Method, history: list[list[int]], towner: list[int]
) -> Result:
    first = _first_separating(history, towner, method.count_free)
    left, right = _sides(history[-1], towner)
    return Result(
        name=method.name,
        distinguished=first is not None,
        first_iteration=first,
        iterations=len(history) - 1,
        colors_a=len(left),
        colors_b=len(right),
        universe=method.universe,
        tuples=len(history[-1]),
    )


def compare(g1: EmbeddedGraph, g2: EmbeddedGraph, name: str) -> Result:
    """Run one method on the pair."""
    method = METHODS[name]
    if method.needs_rotation and not (g1.has_rotation and g2.has_rotation):
        raise ValueError(f"{name} requires rotation systems on both inputs.")

    if method.kind == "wl":
        union, owner = union_graph(g1, g2)
        history = wl_colors(union.adj)
        return _result_from_history(method, history, _tuple_owners(owner, 1))

    if method.kind == "cwl":
        union, owner = union_graph(g1, g2)
        history = cwl_colors(union)
        return _result_from_history(method, history, _tuple_owners(owner, 1))

    assert method.k is not None and method.encoder is not None
    encode = _ENCODERS[method.encoder]
    struct, owner = disjoint_union(encode(g1), encode(g2))
    history = kwl_colors(struct, method.k, count_free=method.count_free, parts=owner)
    return _result_from_history(method, history, _tuple_owners(owner, method.k))


def applicable(g1: EmbeddedGraph, g2: EmbeddedGraph) -> tuple[str, ...]:
    have_rotation = g1.has_rotation and g2.has_rotation
    return tuple(
        name for name in METHOD_ORDER if have_rotation or not METHODS[name].needs_rotation
    )


def compare_all(
    g1: EmbeddedGraph, g2: EmbeddedGraph, names: tuple[str, ...] | None = None
) -> list[Result]:
    return [compare(g1, g2, name) for name in (names or applicable(g1, g2))]


def format_results(results: list[Result]) -> str:
    header = f"{'method':<12} {'sep?':<5} {'first':<6} {'rounds':<7} {'colours A/B':<13} {'tuples':<8}"
    lines = [header, "-" * len(header)]
    for r in results:
        first = "-" if r.first_iteration is None else str(r.first_iteration)
        lines.append(
            f"{r.name:<12} {('yes' if r.distinguished else 'no'):<5} "
            f"{first:<6} {r.iterations:<7} "
            f"{f'{r.colors_a}/{r.colors_b}':<13} {r.tuples:<8}"
        )
    return "\n".join(lines)
