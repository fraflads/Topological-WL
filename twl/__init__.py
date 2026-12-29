"""Topological Weisfeiler--Leman: ``twl.express``, the WL tests on embedded graphs (standard
library only), and ``twl.neural``, the models and the training harness (torch and PyG)."""

from __future__ import annotations

from pathlib import Path

__version__ = "0.2.0"

#: The checkout's root; the package is installed in place (pip install -e .).
REPO_ROOT = Path(__file__).resolve().parents[1]

__all__ = ["REPO_ROOT", "__version__"]
