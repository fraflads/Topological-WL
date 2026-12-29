"""Data loaders, one builder per dataset a config can name; ``build_loaders(cfg)`` returns
``(train, val, test, task)``."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from twl.neural.datasets.pairs import drop_incomplete_parents
from twl.neural.transforms.add_ternary_triples import AddTernaryTriples

#: ``(train_loader, val_loader, test_loader, task)``.
Loaders = tuple


class LoaderSpec(NamedTuple):
    """What every builder gets besides the config."""

    name: str
    ternary: bool
    shuffle: bool
    extra: list


def _build_synthetic_maps(cfg: dict, spec: LoaderSpec) -> Loaders:
    """Embedding identification, one group at a time; ``out_channels`` is set from the data."""
    from twl.neural.datasets.synthetic_maps import load_synthetic_maps, num_classes

    dcfg = cfg["data"]
    samples = load_synthetic_maps(
        dcfg.get("path", "data/synthetic_maps/synthetic_maps.json"),
        groups=tuple(dcfg.get("groups", ["CWL"])),
        pairs_per_graph=dcfg.get("pairs_per_graph", 2),
        instances_per_embedding=dcfg.get("instances_per_embedding", 10),
        seed=dcfg.get("seed", 0),
        shuffle_rotation=spec.shuffle,
        shuffle_seed=cfg["train"].get("split_seed", 0),
    )
    if not samples:
        raise ValueError(f"no pairs in groups {dcfg.get('groups')} at {dcfg.get('path')}")
    k = num_classes(samples)
    declared = cfg["model"].get("out_channels")
    if declared != k:
        print(
            f"[synthetic_maps] out_channels {declared} -> {k} (one class per embedding)"
        )
        cfg["model"]["out_channels"] = k
    items = [s.data for s in samples]
    for t in spec.extra:
        items = [t(d) for d in items]
    rng = np.random.default_rng(cfg["train"].get("split_seed", 0))
    by_class: dict[int, list[int]] = {}
    for idx, d in enumerate(items):
        by_class.setdefault(int(d.y), []).append(idx)
    train_idx, val_idx, test_idx = [], [], []
    for idxs in by_class.values():
        idxs = list(idxs)
        rng.shuffle(idxs)
        n_train = max(1, int(0.6 * len(idxs)))
        n_val = max(1, int(0.2 * len(idxs)))
        train_idx += idxs[:n_train]
        val_idx += idxs[n_train : n_train + n_val]
        test_idx += idxs[n_train + n_val :]
    print(
        f"[synthetic_maps] groups {list(dcfg.get('groups', ['CWL']))}: {len(samples)} instances, "
        f"{k} classes over {len({s.graph for s in samples})} graphs, "
        f"{len(samples) / k:.0f} instances per class"
    )
    bs = cfg["train"]["batch_size"]
    return (
        DataLoader([items[i] for i in train_idx], batch_size=bs, shuffle=True),
        DataLoader([items[i] for i in val_idx], batch_size=bs),
        DataLoader([items[i] for i in test_idx], batch_size=bs),
        "classification",
    )


def _build_synthetic_genus(cfg: dict, spec: LoaderSpec) -> Loaders:
    """Genus prediction, split by graph; ``out_channels`` is the number of genera."""
    from twl.neural.datasets.synthetic_maps import load_synthetic_genus

    dcfg = cfg["data"]
    samples = load_synthetic_genus(
        dcfg.get("path", "data/synthetic_maps/synthetic_maps.json"),
        instances_per_embedding=dcfg.get("instances_per_embedding", 3),
        seed=dcfg.get("seed", 0),
        shuffle_rotation=spec.shuffle,
        shuffle_seed=cfg["train"].get("split_seed", 0),
    )
    if not samples:
        raise ValueError(f"no embeddings at {dcfg.get('path')}")
    k = 1 + max(s.label for s in samples)
    declared = cfg["model"].get("out_channels")
    if declared != k:
        print(f"[synthetic_genus] out_channels {declared} -> {k} (one class per genus)")
        cfg["model"]["out_channels"] = k
    items = [s.data for s in samples]
    for t in spec.extra:
        items = [t(d) for d in items]
    graphs = sorted({s.graph for s in samples})
    rng = np.random.default_rng(cfg["train"].get("split_seed", 0))
    rng.shuffle(graphs)
    n_train = max(1, int(0.6 * len(graphs)))
    n_val = max(1, int(0.2 * len(graphs)))
    part = {g: ("train" if i < n_train else "val" if i < n_train + n_val else "test") for i, g in enumerate(graphs)}
    split = {"train": [], "val": [], "test": []}
    for idx, s in enumerate(samples):
        split[part[s.graph]].append(idx)
    import collections

    hist = collections.Counter(s.label for s in samples)
    print(
        f"[synthetic_genus] {len(samples)} instances over {len(graphs)} graphs, genus histogram "
        f"{dict(sorted(hist.items()))}; split by graph {len(split['train'])}/{len(split['val'])}/{len(split['test'])}"
    )
    bs = cfg["train"]["batch_size"]
    return (
        DataLoader([items[i] for i in split["train"]], batch_size=bs, shuffle=True),
        DataLoader([items[i] for i in split["val"]], batch_size=bs),
        DataLoader([items[i] for i in split["test"]], batch_size=bs),
        "classification",
    )


def _build_mantra(cfg: dict, spec: LoaderSpec) -> Loaders:
    shuffle, extra = spec.shuffle, spec.extra
    from twl.neural.datasets.mantra import count_baseline, load_mantra, stratified_split

    mcfg = cfg.get("model", {})
    if mcfg.get("equivariant_head") or mcfg.get("pair_head"):
        # MANTRA uses the single-pass readout only; its probe sets carry no mirror inputs.
        raise ValueError("MANTRA supports only the single-pass readout: drop equivariant_head and pair_head.")

    dcfg = cfg["data"]
    target = dcfg.get("target", "orientable")
    # orientable: BCE; name: the homeomorphism type, 11 classes; betti: b0, b1, b2, squared error
    task = {"name": "classification", "betti": "betti"}.get(target, "binary_classification")
    items = load_mantra(
        root=dcfg.get("root", "data/mantra"),
        vmax=dcfg.get("vmax", 10),
        shuffle_rotation=shuffle,
        seed=cfg["train"].get("split_seed", 0),
        coinflip_rotation=bool(dcfg.get("coinflip_rotation", False)),
        relabel_vertices=bool(dcfg.get("relabel_vertices", False)),
        features=dcfg.get("features", "degree_index"),
        target=target,
    )
    if extra:
        items = [t(d) for t in extra for d in items]
    split = stratified_split(items, seed=cfg["train"].get("split_seed", 0))
    if target == "orientable":
        print(f"[mantra] {len(items)} maps, chi-only test AUROC {count_baseline(items, split):.4f}")
    else:
        print(f"[mantra] {len(items)} maps, target {target}")
    bs = cfg["train"]["batch_size"]
    return (
        DataLoader([items[i] for i in split[0]], batch_size=bs, shuffle=True),
        DataLoader([items[i] for i in split[1]], batch_size=bs),
        DataLoader([items[i] for i in split[2]], batch_size=bs),
        task,
    )


def _build_chiro(cfg: dict, spec: LoaderSpec) -> Loaders:
    name, shuffle, extra = spec.name, spec.shuffle, spec.extra
    from twl.neural.datasets.chiro import (
        SingleConformerSampler,
        conformer_groups,
        load_chiro,
    )

    dcfg = cfg["data"]
    key = "rs" if name == "chiro_rs" else "rank"
    sampling = dcfg.get("conformer_sampling", False)
    common = dict(
        root=dcfg.get("root", "data"),
        single_conformer=not sampling,
        max_conformers=dcfg.get("max_conformers"),
        seed=cfg["train"].get("split_seed", 0),
    )
    recs = {
        s: load_chiro(key, s, shuffle_rotation=shuffle, **common)
        for s in ("train", "val", "test")
    }

    for split, rs in recs.items():
        kept, rep = drop_incomplete_parents(
            rs, lambda r: r.graph_key, lambda r: r.stereo_key
        )
        recs[split] = kept
        print(rep.line(name, split, unit="conformers"))

    for split, rs in recs.items():
        labels: dict[str, set] = {}
        for r in rs:
            labels.setdefault(r.graph_key, set()).add(float(r.data.y.item()))
        paired = sum(1 for v in labels.values() if len(v) > 1)
        print(
            f"[{name}] {split}: {len(rs)} conformers, {len(labels)} graphs, "
            f"{paired / max(len(labels), 1):.1%} carry both labels"
        )

    iso_ids: dict[str, int] = {}
    pair_ids: dict[str, int] = {}
    for rs in recs.values():
        for r in rs:
            r.data.iso_id = torch.tensor(
                [iso_ids.setdefault(r.stereo_key, len(iso_ids))]
            )
            r.data.pair_id = torch.tensor(
                [pair_ids.setdefault(r.graph_key, len(pair_ids))]
            )

    items = {s: [r.data for r in rs] for s, rs in recs.items()}
    for t in extra:
        items = {s: [t(d) for d in v] for s, v in items.items()}
    bs = cfg["train"]["batch_size"]
    print(
        f"[{name}] single_conformer={common['single_conformer']} "
        f"sampling={sampling} shuffled={bool(shuffle)}"
    )

    if sampling:
        groups = conformer_groups(recs["train"])
        print(
            f"[{name}] sampling 1 of {len(recs['train']) / max(len(groups), 1):.1f} "
            f"conformers per stereoisomer per epoch, "
            f"{len(groups)} stereoisomers"
        )
        train_loader = DataLoader(
            items["train"],
            batch_sampler=SingleConformerSampler(
                groups, bs, seed=cfg["train"].get("seed", 0)
            ),
        )
    else:
        train_loader = DataLoader(items["train"], batch_size=bs, shuffle=True)
    return (
        train_loader,
        DataLoader(items["val"], batch_size=bs),
        DataLoader(items["test"], batch_size=bs),
        "binary_classification" if key == "rs" else "regression_rank",
    )


def _build_rotsys(cfg: dict, spec: LoaderSpec) -> Loaders:
    """A labelled ``.rotsys`` file (``data.path``): classification of its blocks.

    Labels are mapped to ``0..C-1`` in sorted order.  ``model.in_channels`` and
    ``model.out_channels`` default to the largest degree plus one and to ``C``.
    Blocks with ``split:`` lines fix the split; otherwise it is 60/20/20 per class.
    """
    from twl.neural.datasets.rotsys import read_rotsys

    mcfg = cfg.get("model", {})
    if mcfg.get("equivariant_head") or mcfg.get("pair_head"):
        # The shuffled control below replaces pi but not pi_mirror, so a mirror pass would see the original embedding.
        raise ValueError(".rotsys data supports only the single-pass readout: drop equivariant_head and pair_head.")

    items, splits = read_rotsys(cfg["data"]["path"])
    classes = sorted({int(d.y) for d in items})
    for d in items:
        d.y = torch.tensor([classes.index(int(d.y))], dtype=torch.long)
    if spec.shuffle and not spec.ternary:
        from twl.neural.datasets.chirality import shuffle_pi

        shuf_rng = np.random.default_rng(cfg["train"].get("split_seed", 0))
        for d in items:
            d.pi = shuffle_pi(d.edge_index, shuf_rng)
    for t in spec.extra:
        items = [t(d) for d in items]
    mcfg = cfg.setdefault("model", {})
    mcfg.setdefault("in_channels", max(int(d.x.max()) for d in items) + 1)
    mcfg.setdefault("out_channels", len(classes))
    if all(s is not None for s in splits):
        parts = {k: [i for i, s in enumerate(splits) if s == k] for k in ("train", "val", "test")}
        train_idx, val_idx, test_idx = parts["train"], parts["val"], parts["test"]
    else:
        rng = np.random.default_rng(cfg["train"].get("split_seed", 0))
        by_class: dict[int, list[int]] = {}
        for idx, d in enumerate(items):
            by_class.setdefault(int(d.y), []).append(idx)
        train_idx, val_idx, test_idx = [], [], []
        for idxs in by_class.values():
            idxs = list(idxs)
            rng.shuffle(idxs)
            n_train = max(1, int(0.6 * len(idxs)))
            n_val = max(1, int(0.2 * len(idxs)))
            train_idx += idxs[:n_train]
            val_idx += idxs[n_train : n_train + n_val]
            test_idx += idxs[n_train + n_val :]
    if not (train_idx and val_idx and test_idx):
        raise ValueError(
            f"{cfg['data']['path']}: {len(items)} graphs in {len(classes)} classes leave a split empty "
            f"({len(train_idx)}/{len(val_idx)}/{len(test_idx)}); give at least three graphs per class, "
            "or fix every block's split with a 'split: train|val|test' line"
        )
    print(f"[rotsys] {len(items)} graphs, {len(classes)} classes, split {len(train_idx)}/{len(val_idx)}/{len(test_idx)}")
    bs = cfg["train"]["batch_size"]
    return (
        DataLoader([items[i] for i in train_idx], batch_size=bs, shuffle=True),
        DataLoader([items[i] for i in val_idx], batch_size=bs),
        DataLoader([items[i] for i in test_idx], batch_size=bs),
        "classification",
    )


def mantra_probe_sets(cfg: dict) -> dict:
    """The MANTRA test split by label: canonical, relabelled (two draws), coin-flipped (two draws)
    and shuffled link directions, and the training draws of the relabelled and coin-flipped arms."""
    from twl.neural.datasets.mantra import load_mantra, stratified_split

    dcfg = cfg["data"]
    root, vmax = dcfg.get("root", "data/mantra"), dcfg.get("vmax", 10)
    split_seed = cfg["train"].get("split_seed", 0)
    common = dict(root=root, vmax=vmax, features=dcfg.get("features", "degree_index"))
    variants = {"canonical": load_mantra(**common)}
    for g in (1, 2):
        variants[f"coinflip_{g}"] = load_mantra(**common, coinflip_rotation=True, seed=g)
    for g in (1, 2):
        variants[f"relabelled_{g}"] = load_mantra(**common, relabel_vertices=True, seed=g)
    variants["relabelled_training"] = load_mantra(**common, relabel_vertices=True, seed=split_seed)
    variants["coinflip_training"] = load_mantra(**common, coinflip_rotation=True, seed=split_seed)
    variants["shuffled"] = load_mantra(**common, shuffle_rotation=True, seed=split_seed)
    _, _, test = stratified_split(variants["canonical"], seed=split_seed)
    transform = AddTernaryTriples() if dcfg.get("ternary_triples") else None
    out = {}
    for label, items in variants.items():
        sel = [items[i] for i in test]
        if transform is not None:
            sel = [transform(d) for d in sel]
        out[label] = DataLoader(sel, batch_size=cfg["train"]["batch_size"])
    return out


#: Dataset name -> builder.
DATASET_BUILDERS = {
    "synthetic_maps": _build_synthetic_maps,
    "synthetic_genus": _build_synthetic_genus,
    "mantra": _build_mantra,
    "chiro_rs": _build_chiro,
    "chiro_rank": _build_chiro,
    "rotsys": _build_rotsys,
}


def build_loaders(cfg: dict) -> Loaders:
    """``(train, val, test, task)`` for the dataset ``cfg['data']['dataset']`` names."""
    name = cfg["data"].get("dataset") or cfg["data"].get("name")
    ternary = cfg["data"].get("ternary_triples", False)
    shuffle = cfg["data"].get("shuffle_rotation", False)
    mcfg = cfg.get("model", {})
    mirror = bool(mcfg.get("equivariant_head") or mcfg.get("pair_head"))
    # ChIRo records come shuffled, mirror kept (conjugate_shuffle); shuffling here would make the mirror pi's inverse.
    molecular = name in ("chiro_rs", "chiro_rank")
    extra = (
        [AddTernaryTriples(shuffle=shuffle and not molecular, seed=cfg["train"].get("split_seed", 0), mirror=mirror)]
        if ternary
        else []
    )
    builder = DATASET_BUILDERS.get(name)
    if builder is None:
        raise ValueError(f"unknown dataset: {name}")
    return builder(cfg, LoaderSpec(name, ternary, shuffle, extra))
