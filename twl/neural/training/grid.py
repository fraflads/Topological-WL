"""Grid files: ``base`` plus named ``cells`` that deep-merge over it, and ``seeds``; a run is
``<group>_<cell>_s<seed>``."""

from __future__ import annotations

import copy
from pathlib import Path

import yaml


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_grid(path: str | Path) -> list[tuple[str, dict, list[int]]]:
    """``[(cell, config, seeds), ...]`` in file order."""
    path = Path(path)
    doc = yaml.safe_load(path.read_text())
    base, cells = doc.get("base") or {}, doc.get("cells") or {}
    default_seeds = list(doc.get("seeds") or [0])
    out = []
    for name, spec in cells.items():
        spec = dict(spec)
        seeds = list(spec.pop("seeds", None) or default_seeds)
        out.append((name, deep_merge(base, spec), seeds))
    return out


def run_name(path: str | Path, cell: str, seed: int) -> str:
    return f"{Path(path).resolve().parent.name}_{cell}_s{seed}"
