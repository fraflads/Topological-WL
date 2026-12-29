"""MANTRA (Ballester et al., ICLR 2025), every closed-surface triangulation up to 10 vertices, as
embedded graphs: pi is read off the vertex links; the data file is fetched on first use."""

from __future__ import annotations

import collections
import gzip
import hashlib
import itertools
import json
import random
import urllib.request
from pathlib import Path

import torch

from twl.neural.data import TWLData
from twl.neural.rotation_system import compute_eta, invert_pi

#: Pinned: the release is not frozen, and v0.0.19 labels every surface.
TAG = "v0.0.19"
URL = f"https://github.com/aidos-lab/mantra/releases/download/{TAG}/2_manifolds.json.gz"

#: The paper's bound on the number of vertices.
PAPER_VMAX = 10

#: Width of the degree embedding table.
MAX_DEGREE = 15

#: Homeomorphism types at |V| <= 10, in a fixed order shared by every checkpoint.
TYPE_CLASSES: tuple[str, ...] = (
    "#^2 T^2", "#^3 RP^2", "#^3 T^2", "#^4 RP^2", "#^5 RP^2", "#^6 RP^2",
    "#^7 RP^2", "Klein bottle", "RP^2", "S^2", "T^2",
)

#: Vertex features: the degree as an embedding index, the raw degree (the benchmark's own degree
#: transform), or none (one embedding index for every vertex).
FEATURES = ("degree_index", "degree_scalar", "constant")

#: Targets: orientability (binary), the homeomorphism type (an index into TYPE_CLASSES) or the
#: three Betti numbers.
TARGETS = ("orientable", "name", "betti")


def _download(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / "2_manifolds.json.gz"
    if not path.exists():
        urllib.request.urlretrieve(URL, path)
    return path


def vertex_links(facets) -> dict[int, list[int]]:
    """The cyclic order of each vertex's neighbours, read off the triangulation.

    Each cycle's direction is a convention (start at the smallest neighbour,
    step to the smaller of its two link-neighbours), not a property of the map.
    """
    link_edges: dict[int, list[tuple[int, int]]] = collections.defaultdict(list)
    for t in facets:
        for v in t:
            a, b = (x for x in t if x != v)
            link_edges[v].append((a, b))
    out = {}
    for v, edges in link_edges.items():
        nbr: dict[int, list[int]] = collections.defaultdict(list)
        for a, b in edges:
            nbr[a].append(b)
            nbr[b].append(a)
        if any(len(ns) != 2 for ns in nbr.values()):
            raise ValueError(
                f"link of vertex {v} is not a cycle -- not a closed "
                f"surface, or the facet list is malformed"
            )
        start = min(nbr)
        second = min(nbr[start])
        cycle = [start, second]
        while len(cycle) < len(nbr):
            prev, cur = cycle[-2], cycle[-1]
            cycle.append(nbr[cur][0] if nbr[cur][0] != prev else nbr[cur][1])
        if len(set(cycle)) != len(nbr):
            raise ValueError(f"link of vertex {v} is disconnected")
        out[v] = cycle
    return out


def _to_data(
    facets,
    orientable: bool,
    rng: random.Random | None,
    coinflip_rng: random.Random | None = None,
    hard: bool = False,
    *,
    features: str = "degree_index",
    type_index: int | None = None,
    betti: list[int] | None = None,
) -> TWLData:
    verts = sorted({v for t in facets for v in t})
    ix = {v: i for i, v in enumerate(verts)}
    links = vertex_links(facets)

    order = {}
    for v in verts:
        cycle = [ix[w] for w in links[v]]
        if rng is not None:
            rng.shuffle(cycle)
        elif coinflip_rng is not None and coinflip_rng.random() < 0.5:
            cycle = list(reversed(cycle))
        order[ix[v]] = cycle

    darts = sorted((u, w) for u, cycle in order.items() for w in cycle)
    dart_id = {d: i for i, d in enumerate(darts)}
    edge_index = torch.tensor(darts, dtype=torch.long).t().contiguous()

    pi = torch.empty(len(darts), dtype=torch.long)
    for u, cycle in order.items():
        for i, w in enumerate(cycle):
            pi[dart_id[(u, w)]] = dart_id[(u, cycle[(i + 1) % len(cycle)])]

    deg = torch.zeros(len(verts), dtype=torch.long)
    for u, _ in darts:
        deg[u] += 1
    if features == "degree_index":
        x = deg.clamp(max=MAX_DEGREE - 1).view(-1, 1)
    elif features == "degree_scalar":
        x = deg.float().view(-1, 1)
    elif features == "constant":
        x = torch.zeros(len(verts), 1, dtype=torch.long)
    else:
        raise ValueError(f"features must be one of {FEATURES}, got {features!r}")
    if betti is not None:
        y = torch.tensor([betti], dtype=torch.float)  # (1, 3): b0, b1, b2
    elif type_index is not None:
        y = torch.tensor([type_index], dtype=torch.long)
    else:
        y = torch.tensor([float(orientable)], dtype=torch.float)

    # Reversing every cyclic order is the mirror embedding, so pi_mirror = pi^{-1}.
    return TWLData(
        x=x,
        edge_index=edge_index,
        pi=pi,
        pi_mirror=invert_pi(pi),
        eta=compute_eta(edge_index),
        y=y,
        # Kept whatever the target, so every MANTRA run shares one stratified split.
        orientable=torch.tensor([float(orientable)], dtype=torch.float),
        hard=torch.tensor([float(hard)], dtype=torch.float),
        num_nodes=len(verts),
    )


def load_mantra(
    root: str | Path = "data/mantra",
    *,
    vmax: int = PAPER_VMAX,
    shuffle_rotation: bool = False,
    seed: int = 0,
    coinflip_rotation: bool = False,
    relabel_vertices: bool = False,
    features: str = "degree_index",
    target: str = "orientable",
) -> list[TWLData]:
    """Every surface triangulation with at most ``vmax`` vertices, as maps.

    Args:
        shuffle_rotation: the matched control; each vertex's cyclic order is redrawn.
        coinflip_rotation: orient each vertex's link at random, either direction with probability
            one half (one fixed draw).
        relabel_vertices: relabel every triangulation by a random permutation of its vertices
            (one fixed draw) before the links are read, so the canonical directions come from a
            numbering unrelated to the census.
        features: one of ``FEATURES``.
        target: one of ``TARGETS``; the records keep their orientability for the split.
    """
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}, got {target!r}")
    if shuffle_rotation and coinflip_rotation:
        raise ValueError(
            "shuffle_rotation destroys the links; coinflip_rotation preserves "
            "them and changes only their direction. Pick one."
        )
    with gzip.open(_download(Path(root)), "rt") as fh:
        recs = json.load(fh)
    rng = random.Random(seed) if shuffle_rotation else None
    coinflip = random.Random(seed + 9973) if coinflip_rotation else None
    perm = random.Random(seed + 4409) if relabel_vertices else None
    recs = [r for r in recs if r["n_vertices"] <= vmax]
    if target == "name":
        unknown = {r["name"] for r in recs} - set(TYPE_CLASSES)
        if unknown:
            raise ValueError(f"types not in TYPE_CLASSES: {sorted(unknown)}")
    digest = hashlib.sha256(_download(Path(root)).read_bytes()).hexdigest()[:12]
    hard = hard_subset(recs, Path(root) / f"hard_subset_vmax{vmax}_{digest}.json")
    return [
        _to_data(
            _facets(r["triangulation"], perm), r["orientable"], rng, coinflip, h,
            features=features,
            type_index=TYPE_CLASSES.index(r["name"]) if target == "name" else None,
            betti=[int(b) for b in r["betti_numbers"]] if target == "betti" else None,
        )
        for r, h in zip(recs, hard)
    ]


def _facets(triangulation, perm: random.Random | None) -> list[tuple[int, ...]]:
    """The triangles as tuples; with ``perm``, the vertices relabelled by a random permutation."""
    facets = [tuple(t) for t in triangulation]
    if perm is None:
        return facets
    verts = sorted({v for t in facets for v in t})
    new = verts[:]
    perm.shuffle(new)
    relabel = dict(zip(verts, new))
    return [tuple(relabel[v] for v in t) for t in facets]


def hard_subset(recs: list[dict], cache: Path) -> list[bool]:
    """True where the 1-skeleton's isomorphism class contains both orientabilities
    (computed once with networkx and cached next to the data file)."""
    if cache.exists():
        hard = json.loads(cache.read_text())
        if len(hard) == len(recs):
            return hard
    import networkx as nx

    graphs = []
    for r in recs:
        g = nx.Graph()
        for t in r["triangulation"]:
            g.add_edges_from(itertools.combinations(t, 2))
        graphs.append(g)
    buckets: dict[tuple, list[int]] = collections.defaultdict(list)
    for i, g in enumerate(graphs):
        buckets[(recs[i]["n_vertices"], g.number_of_edges(), nx.weisfeiler_lehman_graph_hash(g, iterations=10))].append(i)
    hard = [False] * len(recs)
    for idx in buckets.values():
        if len({recs[i]["orientable"] for i in idx}) < 2:
            continue
        classes: list[list[int]] = []
        for i in idx:
            for members in classes:
                if nx.is_isomorphic(graphs[i], graphs[members[0]]):
                    members.append(i)
                    break
            else:
                classes.append([i])
        for members in classes:
            if len({recs[i]["orientable"] for i in members}) > 1:
                for i in members:
                    hard[i] = True
    cache.write_text(json.dumps(hard))
    return hard


def stratified_split(items: list[TWLData], seed: int = 0):
    """The benchmark's split: 60/20/20, stratified on orientability."""
    by_label: dict[int, list[int]] = collections.defaultdict(list)
    for i, d in enumerate(items):
        by_label[int(d.orientable if "orientable" in d else d.y)].append(i)
    rng = random.Random(seed)
    train, val, test = [], [], []
    for idxs in by_label.values():
        idxs = list(idxs)
        rng.shuffle(idxs)
        a = int(0.6 * len(idxs))
        b = int(0.8 * len(idxs))
        train += idxs[:a]
        val += idxs[a:b]
        test += idxs[b:]
    return train, val, test


def count_baseline(items: list[TWLData], split) -> float:
    """AUROC of ``chi = V - E/3`` alone, fit on train and scored on test."""
    train, _, test = split
    table: dict[int, list[int]] = collections.defaultdict(lambda: [0, 0])
    for i in train:
        d = items[i]
        chi = d.num_nodes - (d.edge_index.shape[1] // 2) // 3
        table[chi][int(d.y)] += 1
    prior = sum(int(items[i].y) for i in train) / len(train)
    scores, labels = [], []
    for i in test:
        d = items[i]
        chi = d.num_nodes - (d.edge_index.shape[1] // 2) // 3
        cnt = table.get(chi)
        scores.append(prior if cnt is None else cnt[1] / (cnt[0] + cnt[1]))
        labels.append(int(d.y))
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(labels, scores))
