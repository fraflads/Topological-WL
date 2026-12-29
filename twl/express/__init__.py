"""Weisfeiler--Leman refinements for embedded graphs: WL and kWL on <V, E>, CWL, kWL-R on
<V, E, T> with T(x, y, z) <=> pi_x(y) = z, and kWL-D on the dart structure <D, R_sigma, R_tau>."""

from __future__ import annotations

from pathlib import Path

from twl import REPO_ROOT
from twl.express.comparison import compare, compare_all
from twl.express.graph import EmbeddedGraph, read_blocks

#: The shipped data in the checkout: the hand-built instance pairs and the synthetic training sets.
DATA_DIR = REPO_ROOT / "data" / "synthetic_maps"
#: The three pairs of the paper's Figure 2.
PAPER_EXAMPLES_DIR = Path(__file__).resolve().parent / "paper_examples"

__all__ = [
    "DATA_DIR",
    "PAPER_EXAMPLES_DIR",
    "EmbeddedGraph",
    "compare",
    "compare_all",
    "read_blocks",
]
