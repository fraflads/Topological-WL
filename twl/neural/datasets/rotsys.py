"""Labelled ``.rotsys`` files as datasets: one block per embedded graph with a ``label:`` line, an
optional ``split: train|val|test`` line and one ``v: n1 n2 ...`` line per vertex (neighbours
counter-clockwise); ``#`` starts a comment; vertex features are the degrees."""

from __future__ import annotations

from pathlib import Path

from twl.express.graph import parse_block, split_blocks
from twl.neural.data import TWLData
from twl.neural.datasets.synthetic_maps import _to_data

SPLITS = ("train", "val", "test")


def read_rotsys(path: str | Path) -> tuple[list[TWLData], list[str | None]]:
    """Every block of ``path`` as a ``TWLData`` with ``y`` its label, and the
    block's ``split:`` value (``None`` when absent)."""
    items: list[TWLData] = []
    splits: list[str | None] = []
    for k, block in enumerate(split_blocks(Path(path).read_text())):
        label, split, rest = None, None, []
        for line in block.splitlines():
            key, sep, value = line.partition(":")
            if sep and key.strip().lower() == "label":
                label = value.strip()
            elif sep and key.strip().lower() == "split":
                split = value.strip().lower()
            else:
                rest.append(line)
        if label is None:
            raise ValueError(f"{path}: block {k + 1} has no 'label:' line")
        if split is not None and split not in SPLITS:
            raise ValueError(f"{path}: block {k + 1}: split must be one of {SPLITS}")
        graph = parse_block("\n".join(rest))
        if graph.m == 0:
            raise ValueError(f"{path}: block {k + 1} has no edges")
        items.append(_to_data([list(c) for c in graph.rotation], int(label)))
        splits.append(split)
    return items, splits


def load_rotsys(path: str | Path) -> list[TWLData]:
    """The embedded graphs of a labelled ``.rotsys`` file, ``y`` = the label."""
    return read_rotsys(path)[0]
