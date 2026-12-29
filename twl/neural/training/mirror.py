"""The mirror-soundness check for the equivariant head."""

from __future__ import annotations

import warnings

from twl.neural.rotation_system import mirror_is_sound

#: Variants that consume f(MX): they re-run the stack on the mirror rotation system.
MIRROR_VARIANTS = ("equivariant_head", "pair_head")


def mirror_rule_from_cfg(cfg: dict) -> str:
    """Which REFLECTION_INVERTS_PI entry applies: coordinates for the chirality corpora, faces
    (pi^-1 is the mirror) for everything else."""
    name = cfg.get("data", {}).get("dataset")
    return "coordinates" if name in ("chiro_rank", "chiro_rs") else "faces"


def require_sound_mirror(cfg: dict, sample) -> None:
    """Refuse the equivariant head when the records carry no ``pi_mirror`` and pi^-1 is not the mirror."""
    variants = [a for a in MIRROR_VARIANTS if cfg.get("model", {}).get(a)]
    if not variants:
        return
    if sample is None:
        warnings.warn(
            "could not read a record from the loader; mirror soundness left unchecked",
            RuntimeWarning,
        )
        return
    rule = mirror_rule_from_cfg(cfg)
    has_mirror = getattr(sample, "pi_mirror", None) is not None
    if mirror_is_sound(rule, has_mirror):
        return
    raise SystemExit(
        f"{'/'.join(variants)} needs the mirror rotation system, but these records "
        f"carry no pi_mirror and rule '{rule}' does not invert pi under a "
        f"reflection (see REFLECTION_INVERTS_PI). Delete this dataset's "
        f"processed cache and rebuild it: the records now carry pi_mirror."
    )


def first_record(loader):
    """One record from a loader, or None if it cannot be had cheaply."""
    try:
        ds = loader.dataset
        return ds[0] if len(ds) else None
    except Exception:
        return None
