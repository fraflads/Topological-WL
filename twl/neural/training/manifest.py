"""The manifest a run writes next to its metrics.csv (format, completion, config and its hash,
environment, parameter count, timing, test metrics) and how ``twl-train`` and ``tables.py`` read
it back."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

MANIFEST_FORMAT = 2


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]


def environment() -> dict[str, Any]:
    info: dict[str, Any] = {"python": platform.python_version()}
    try:
        import torch

        info["torch"] = torch.__version__
    except ImportError:
        pass
    try:
        import torch_geometric

        info["torch_geometric"] = torch_geometric.__version__
    except ImportError:
        pass
    try:
        import rdkit

        info["rdkit"] = rdkit.__version__
    except ImportError:
        pass
    try:
        from twl import REPO_ROOT

        out = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        info["commit"] = out.stdout.strip() if out.returncode == 0 else None
    except Exception:  # noqa: BLE001 - no git, no checkout: not an error
        info["commit"] = None
    return info


def load_manifest(path: str | Path) -> tuple[dict | None, str | None]:
    """``(manifest, problem)``: the problem names why the run must not count."""
    try:
        m = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None, "unreadable"
    if not isinstance(m, dict):
        return None, "not a manifest object"
    if m.get("format") != MANIFEST_FORMAT:
        return m, f"format {m.get('format')} (current is {MANIFEST_FORMAT})"
    if not m.get("complete"):
        return m, "incomplete (stopped early or diverged)"
    if not isinstance(m.get("result"), dict):
        return m, "no result"
    return m, None


class RunRecorder:
    def __init__(self, run_name: str, cfg: dict, out_dir: Path, config_hash: str):
        self.run_name = run_name
        self.cfg = cfg
        self.config_hash = config_hash  # of the requested config, before the loaders fill in defaults
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.train_seconds: list[float] = []
        self.eval_seconds: list[float] = []
        self.started = time.time()

    def log_epoch(self, train_s: float, eval_s: float) -> None:
        self.train_seconds.append(train_s)
        self.eval_seconds.append(eval_s)

    def finish(self, summary: dict[str, Any], model, complete: bool) -> dict[str, Any]:
        n = len(self.train_seconds)
        manifest = {
            "format": MANIFEST_FORMAT,
            "run": self.run_name,
            "complete": complete,
            "config_hash": self.config_hash,
            "config": self.cfg,
            "environment": environment(),
            "model": {"parameters": sum(p.numel() for p in model.parameters())},
            "timing": {
                "total_seconds": round(time.time() - self.started, 2),
                "epochs": n,
                "mean_train_seconds": round(sum(self.train_seconds) / n, 3) if n else None,
                "mean_epoch_seconds": round(sum(self.train_seconds + self.eval_seconds) / n, 3) if n else None,
            },
            "result": summary,
        }
        (self.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
        return manifest
