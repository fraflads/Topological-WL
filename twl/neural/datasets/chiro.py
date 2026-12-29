"""ChIRo's chirality corpora (Adams, Pattanaik and Coley, ICLR 2022) as graph + pi: ``rs`` labels
one tetrahedral centre R or S, ``rank`` orders two enantiomers by docking score; each split is a
pandas pickle with one row per conformer."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch

from twl.neural.datasets.chirality import ConformerRecord, conformer_data

#: The authors' figshare ids and filenames.
TASKS = {
    "rs": {
        "label": "RS_label_binary",
        "files": {"train": "30975694", "val": "30975703", "test": "30975679"},
        "names": {
            "train": "train_RS_classification_enantiomers_MOL_326865_55084_27542.pkl",
            "val": "validation_RS_classification_enantiomers_MOL_70099_11748_5874.pkl",
            "test": "test_RS_classification_enantiomers_MOL_69719_11680_5840.pkl",
        },
    },
    "rank": {
        "label": "top_score",
        "files": {"train": "30975697", "val": "30975706", "test": "30975682"},
        "names": {
            "train": (
                "train_small_enantiomers_stable_full_screen_docking_MOL"
                "_margin3_234622_48384_24192.pkl"
            ),
            "val": (
                "validation_small_enantiomers_stable_full_screen_docking_MOL"
                "_margin3_49878_10368_5184.pkl"
            ),
            "test": (
                "test_small_enantiomers_stable_full_screen_docking_MOL"
                "_margin3_50571_10368_5184.pkl"
            ),
        },
    },
}
FIGSHARE = (
    "https://figshare.com/ndownloader/files/{fid}?private_link=e23be65a884ce7fc8543"
)


def raw_dir(root: str | Path, task: str) -> Path:
    return Path(root) / f"chiro_{task}" / "raw"


def raw_path(root: str | Path, task: str, split: str) -> Path:
    """Path of one split: the authors' filename if present, else {split}.pickle."""
    here = raw_dir(root, task)
    original = here / TASKS[task]["names"][split]
    return original if original.exists() else here / f"{split}.pickle"


def download_command(task: str, split: str) -> str:
    """The exact curl line for one split, for when the fetch has to be manual."""
    return (
        f'curl -L -o {split}.pickle "'
        + FIGSHARE.format(fid=TASKS[task]["files"][split])
        + '"'
    )


def load_chiro(
    task: str = "rs",
    split: str = "train",
    *,
    root: str | Path = "data",
    single_conformer: bool = False,
    max_conformers: int | None = None,
    shuffle_rotation: bool = False,
    seed: int = 0,
) -> list[ConformerRecord]:
    """Records for one split.

    Args:
        single_conformer: keep one conformer per stereoisomer.
        max_conformers: cap on conformers per stereoisomer.
        shuffle_rotation: the matched control; at each vertex one random relabelling of the
            neighbours is applied to pi and to its mirror, so the mirror relation is kept.
    """
    if task not in TASKS:
        raise ValueError(f"task must be one of {sorted(TASKS)}, got {task!r}")
    raw = raw_path(root, task, split)
    if not raw.exists():
        raise FileNotFoundError(
            f"{raw} not found. Fetch it with:\n  {download_command(task, split)}"
        )

    root = Path(root)
    tag = split
    if single_conformer:
        tag += "_single"
    if max_conformers:
        tag += f"_mc{max_conformers}"
    if shuffle_rotation:
        tag += f"_shuffled_conjugate_seed{seed}"
    cached = root / f"chiro_{task}" / "processed" / f"{tag}.pt"
    if cached.exists():
        return torch.load(cached, weights_only=False)

    with open(raw, "rb") as fh:
        frame = pickle.load(fh)
    if single_conformer:
        frame = frame.drop_duplicates(subset="ID")
    elif max_conformers is not None:
        frame = frame.groupby("ID", sort=False).head(max_conformers)

    label_col = TASKS[task]["label"]
    rng = np.random.default_rng(seed)

    records: list[ConformerRecord] = []
    for _, row in frame.iterrows():
        mol = row["rdkit_mol_cistrans_stereo"]
        if mol is None or mol.GetNumConformers() == 0:
            continue
        records.append(
            ConformerRecord(
                data=conformer_data(mol, 0, float(row[label_col]), shuffle_rotation=shuffle_rotation, rng=rng),
                graph_key=str(row["SMILES_nostereo"]),
                stereo_key=str(row["ID"]),
            )
        )

    cached.parent.mkdir(parents=True, exist_ok=True)
    torch.save(records, cached)
    return records


def conformer_groups(records: list[ConformerRecord]) -> list[list[int]]:
    """Record indices grouped by stereoisomer."""
    groups: dict[str, list[int]] = {}
    for i, r in enumerate(records):
        groups.setdefault(r.stereo_key, []).append(i)
    return list(groups.values())


class SingleConformerSampler(torch.utils.data.Sampler):
    """One conformer per stereoisomer per epoch, redrawn every epoch."""

    def __init__(self, groups: list[list[int]], batch_size: int, seed: int = 0):
        self.groups = [list(g) for g in groups]
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        picked = [g[int(rng.integers(len(g)))] for g in self.groups]
        rng.shuffle(picked)
        for i in range(0, len(picked), self.batch_size):
            yield picked[i : i + self.batch_size]

    def __len__(self) -> int:
        return (len(self.groups) + self.batch_size - 1) // self.batch_size
