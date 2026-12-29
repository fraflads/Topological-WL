"""The synthetic maps (``data/synthetic_maps/synthetic_maps.json``): embedding identification
and genus prediction."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import torch

from twl.neural.data import TWLData
from twl.neural.nn.ternary import shuffled_pi
from twl.neural.rotation_system import compute_eta, invert_pi

GROUPS = ("CWL", "1TWL-D", "2TWL-R", "complete", "complete_ext")
#: The extended complete group's file, next to ``synthetic_maps.json``.
EXTENDED_COMPLETE = "complete_group.json"


@dataclass
class MapSample:
    data: TWLData
    graph: str
    label: int


def _relabelled(rotation: list[list[int]], perm: list[int]) -> list[list[int]]:
    out: list[list[int]] = [[] for _ in rotation]
    for v, cycle in enumerate(rotation):
        out[perm[v]] = [perm[u] for u in cycle]
    return out


def _to_data(rotation: list[list[int]], y: int) -> TWLData:
    darts = [(v, u) for v, cycle in enumerate(rotation) for u in cycle]
    index = {d: i for i, d in enumerate(darts)}
    pi = torch.empty(len(darts), dtype=torch.long)
    for v, cycle in enumerate(rotation):
        k = len(cycle)
        for j, u in enumerate(cycle):
            pi[index[(v, u)]] = index[(v, cycle[(j + 1) % k])]
    edge_index = torch.tensor(darts, dtype=torch.long).t().contiguous()
    n = len(rotation)
    x = torch.tensor([len(c) for c in rotation], dtype=torch.long)
    return TWLData(
        x=x,
        edge_index=edge_index,
        pi=pi,
        pi_mirror=invert_pi(pi),
        eta=compute_eta(edge_index),
        y=torch.tensor([y], dtype=torch.long),
        num_nodes=n,
    )


def load_synthetic_maps(
    path: str | Path = "data/synthetic_maps/synthetic_maps.json",
    *,
    groups: tuple[str, ...] = ("CWL",),
    pairs_per_graph: int = 2,
    instances_per_embedding: int = 10,
    seed: int = 0,
    shuffle_rotation: bool = False,
    shuffle_seed: int = 0,
) -> list[MapSample]:
    """Instances of every embedding in a pair of the chosen groups; an embedding in
    several pairs is one class, and labels are dense in order of appearance.

    ``complete_ext`` reads ``complete_group.json`` next to ``path``; it contains ``complete``, so the two
    are exclusive."""
    for b in groups:
        if b not in GROUPS:
            raise ValueError(f"unknown group {b!r}; choose from {GROUPS}")
    if "complete" in groups and "complete_ext" in groups:
        raise ValueError("complete_ext contains the complete group; choose one of the two")
    records: list[tuple[dict, tuple[str, ...]]] = []
    benchmark_groups = tuple(b for b in groups if b != "complete_ext")
    if benchmark_groups:
        records += [(g, benchmark_groups) for g in json.loads(Path(path).read_text())["graphs"]]
    if "complete_ext" in groups:
        extended = json.loads(Path(path).with_name(EXTENDED_COMPLETE).read_text())
        records += [(g, ("complete",)) for g in extended["graphs"]]
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(shuffle_seed)
    samples: list[MapSample] = []
    label = 0
    for g, hardness in records:
        chosen = [p for p in g["pairs"] if p["hardness"] in hardness][:pairs_per_graph]
        embeddings = sorted({i for p in chosen for i in (p["a"], p["b"])})
        for e in embeddings:
            rotation = g["embeddings"][e]["rotation"]
            for _ in range(instances_per_embedding):
                perm = list(range(len(rotation)))
                rng.shuffle(perm)
                data = _to_data(_relabelled(rotation, perm), label)
                if shuffle_rotation:
                    data.pi = shuffled_pi(data.edge_index, data.pi, gen)
                    data.pi_mirror = invert_pi(data.pi)
                samples.append(MapSample(data, g["name"], label))
            label += 1
    return samples


def num_classes(samples: list[MapSample]) -> int:
    return 1 + max(s.label for s in samples) if samples else 0


def load_synthetic_genus(
    path: str | Path = "data/synthetic_maps/synthetic_maps.json",
    *,
    instances_per_embedding: int = 3,
    seed: int = 0,
    shuffle_rotation: bool = False,
    shuffle_seed: int = 0,
) -> list[MapSample]:
    """Every sampled embedding of every graph, labelled by its genus; one graph
    appears at several genera, so the graph alone gives only a per-graph prior."""
    raw = json.loads(Path(path).read_text())
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(shuffle_seed)
    samples: list[MapSample] = []
    for g in raw["graphs"]:
        for e, emb in enumerate(g["embeddings"]):
            rotation = emb["rotation"]
            for _ in range(instances_per_embedding):
                perm = list(range(len(rotation)))
                rng.shuffle(perm)
                data = _to_data(_relabelled(rotation, perm), int(emb["genus"]))
                if shuffle_rotation:
                    data.pi = shuffled_pi(data.edge_index, data.pi, gen)
                    data.pi_mirror = invert_pi(data.pi)
                samples.append(MapSample(data, g["name"], int(emb["genus"])))
    return samples
