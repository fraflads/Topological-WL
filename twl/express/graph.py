"""``EmbeddedGraph`` and the parser for ``.rotsys`` files.

A file holds blocks separated by blank lines; ``#`` starts a comment.  A block
has one line ``u: v w x`` per vertex (pi_u, counterclockwise).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EmbeddedGraph:
    """A graph, optionally with a rotation system: ``adj[v]`` sorted neighbours,
    ``rotation[v]`` the cyclic tuple pi_v (``None`` for an abstract graph)."""

    labels: tuple[str, ...]
    adj: tuple[tuple[int, ...], ...]
    rotation: tuple[tuple[int, ...], ...] | None

    @property
    def n(self) -> int:
        return len(self.labels)

    @property
    def m(self) -> int:
        return sum(len(a) for a in self.adj) // 2

    @property
    def has_rotation(self) -> bool:
        return self.rotation is not None
def strip_comments(text: str) -> list[str]:
    return [line.split("#", 1)[0].rstrip() for line in text.splitlines()]


def split_blocks(text: str) -> list[str]:
    """Split into blocks on blank lines, dropping comments."""
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in strip_comments(text):
        if line.strip():
            current.append(line.strip())
        elif current:
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)
    return ["\n".join(block) for block in blocks]


def parse_block(block: str) -> EmbeddedGraph:
    return parse_rotation_block(block)


def parse_blocks(text: str) -> list[EmbeddedGraph]:
    return [parse_block(block) for block in split_blocks(text)]


def read_blocks(path: str | Path) -> list[EmbeddedGraph]:
    return parse_blocks(Path(path).read_text())


def parse_rotation_block(block: str) -> EmbeddedGraph:
    raw: dict[str, list[str]] = {}
    vertices: set[str] = set()

    for raw_line in block.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if ":" not in line:
            raise ValueError(f"Invalid rotation-system line: {raw_line!r}")
        left, right = line.split(":", 1)
        vertex = left.strip()
        if not vertex:
            raise ValueError(f"Missing vertex name in line: {raw_line!r}")
        if vertex in raw:
            raise ValueError(f"Duplicate rotation entry for vertex {vertex!r}.")
        neighbors = right.split()
        if len(neighbors) != len(set(neighbors)):
            raise ValueError(f"Duplicate neighbour in rotation entry for {vertex!r}.")
        raw[vertex] = neighbors
        vertices.add(vertex)
        vertices.update(neighbors)

    labels = tuple(sorted(vertices))
    index = {label: i for i, label in enumerate(labels)}

    rotation: list[tuple[int, ...]] = []
    adj_sets: list[set[int]] = [set() for _ in labels]
    for label in labels:
        mapped = tuple(index[nbr] for nbr in raw.get(label, []))
        if index[label] in mapped:
            raise ValueError(f"Self-loops are not supported: {label!r} lists itself.")
        rotation.append(mapped)
        adj_sets[index[label]].update(mapped)

    for label in labels:
        u = index[label]
        for v in adj_sets[u]:
            if u not in adj_sets[v]:
                raise ValueError(
                    f"Rotation system is not symmetric: {label!r} lists "
                    f"{labels[v]!r}, but not conversely."
                )

    return EmbeddedGraph(
        labels=labels,
        adj=tuple(tuple(sorted(s)) for s in adj_sets),
        rotation=tuple(rotation),
    )
