"""The config-driven training harness behind ``twl-train``: seeding, the model registry,
the mirror check, one loader builder per dataset, the training step and metrics, the runner."""

from twl.neural.training.config import set_seed
from twl.neural.training.loaders import build_loaders
from twl.neural.training.loop import evaluate, train_epoch
from twl.neural.training.mirror import first_record, require_sound_mirror
from twl.neural.training.registry import MODEL_REGISTRY

__all__ = [
    "MODEL_REGISTRY",
    "build_loaders",
    "evaluate",
    "first_record",
    "require_sound_mirror",
    "set_seed",
    "train_epoch",
]
