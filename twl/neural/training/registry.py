"""The models a config can name."""

from __future__ import annotations

from twl.neural.models import CGN, GIN, PPGN, TGND, TGNR

MODEL_REGISTRY = {
    "GIN": GIN,  # parameter-free message, the literature baseline
    "CGN": CGN,  # cyclic aggregation over a k-window, GIN host
    "PPGN": PPGN,  # vertex 2-WL over pair states, without the rotation system
    "TGN-R": TGNR,  # PPGN with the ternary relation <V;E,T> of the rotation system
    "TGN-D": TGND,  # PPGN on the darts, from the atomic types of pairs of darts
}

