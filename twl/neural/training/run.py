"""``twl-train``: train every cell x seed of a grid file, select on validation, test.

    twl-train --grid Configs/<dataset>/<task>.yaml [--cells CELL ...] [--seeds S ...]

A run ``<group>_<cell>_s<seed>`` writes ``Results/<name>/metrics.csv`` and ``manifest.json``
(``--save-weights`` adds ``best.pt``); a run whose manifest is complete is skipped.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import torch

from twl.neural.training.config import set_seed
from twl.neural.training.grid import load_grid, run_name
from twl.neural.training.loaders import build_loaders, mantra_probe_sets
from twl.neural.training.loop import evaluate, evaluate_binary, evaluate_mantra_target, train_epoch
from twl.neural.training.manifest import RunRecorder, config_hash, load_manifest
from twl.neural.training.mirror import first_record, require_sound_mirror
from twl.neural.training.registry import MODEL_REGISTRY


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid", required=True, help="a grid file: every cell x seed")
    parser.add_argument("--cells", nargs="*", help="only these cells")
    parser.add_argument("--seeds", nargs="*", type=int, default=None, help="only these seeds")
    parser.add_argument("--force", action="store_true", help="rerun cells whose results exist")
    parser.add_argument("--save-weights", action="store_true", help="also write the best-validation weights to Results/<name>/best.pt")
    parser.add_argument("--device", default=None, help="cuda, mps or cpu; default: the best available")
    parser.add_argument(
        "--stop-after", type=int, default=None, metavar="N",
        help="stop after N epochs, keeping the cell's schedule; the best-validation epoch is still tested",
    )
    args = parser.parse_args()
    wanted = set(args.cells or [])
    grid = load_grid(args.grid)
    unknown = sorted(wanted - {cell for cell, _, _ in grid})
    if unknown:
        print(f"{args.grid}: no cell named " + ", ".join(unknown), file=sys.stderr)
    for cell, cfg, seeds in grid:
        if wanted and cell not in wanted:
            continue
        for seed in args.seeds if args.seeds is not None else seeds:
            name = run_name(args.grid, cell, seed)
            cfg_run = json.loads(json.dumps(cfg))
            cfg_run["train"]["seed"] = seed
            requested = config_hash(cfg_run)
            out_dir = Path("Results") / name
            mf = out_dir / "manifest.json"
            if mf.exists() and not args.force:
                m, problem = load_manifest(mf)
                if problem is None and m.get("config_hash") != requested:
                    problem = "config changed"
                if problem is None:
                    print(f"skip {name}: Results/{name}/manifest.json is complete")
                    if args.save_weights and not (out_dir / "best.pt").exists():
                        print(f"  note: {name} has no best.pt; rerun it with --force to save the weights", file=sys.stderr)
                    continue
                print(f"rerun {name}: manifest {problem}")
            for stale in ("manifest.json", "best.pt"):
                (out_dir / stale).unlink(missing_ok=True)
            train_run(cfg_run, name, args.device, args.stop_after, args.save_weights, requested)


def train_run(cfg: dict, run_name: str, device_arg: str | None = None, stop_after: int | None = None, save_weights: bool = False, requested_hash: str | None = None):
    """Train one configuration under ``run_name``; writes ``Results/<run_name>/``."""
    requested_hash = requested_hash or config_hash(cfg)
    if cfg["train"].get("checkpoint_metric", "auc") not in ("auc", "acc"):
        raise ValueError(f"train.checkpoint_metric must be 'auc' or 'acc', got {cfg['train']['checkpoint_metric']!r}")
    set_seed(cfg["train"]["seed"])
    if device_arg:
        device = torch.device(device_arg)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Run: {run_name} | Device: {device}")

    train_loader, val_loader, test_loader, task = build_loaders(cfg)
    require_sound_mirror(cfg, first_record(train_loader))
    if task == "regression_rank":
        metric_name, train_label = "rank_acc", "l1"
    elif task == "binary_classification":
        metric_name, train_label = cfg["train"].get("checkpoint_metric", "auc"), "bce"
    elif task == "betti":
        metric_name, train_label = "betti_acc", "mse"
    else:
        metric_name, train_label = "acc", "acc"
    better = lambda new, best: new > best  # noqa: E731

    model_cfg = {k: v for k, v in cfg["model"].items() if k != "name"}
    model = MODEL_REGISTRY[cfg["model"]["name"]](**model_cfg).to(device)
    print(f"Task: {task} | Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # float(): YAML 1.1 parses 'lr: 5e-05' as a string.
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(cfg["train"]["lr"]),
        betas=tuple(float(b) for b in cfg["train"].get("betas", (0.9, 0.999))),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )
    warmup_epochs = cfg["train"].get("warmup_epochs", 0)
    total_epochs = cfg["train"]["epochs"]
    schedule = cfg["train"].get("schedule", "cosine")
    if schedule not in ("cosine", "constant"):
        raise ValueError(f"train.schedule must be 'cosine' or 'constant', got {schedule!r}")

    def _main_schedule(t_max: int):
        if schedule == "constant":
            return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max)

    if warmup_epochs > 0:
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1.0 / warmup_epochs, end_factor=1.0, total_iters=warmup_epochs
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup, _main_schedule(max(1, total_epochs - warmup_epochs))], milestones=[warmup_epochs]
        )
    else:
        scheduler = _main_schedule(total_epochs)

    out_dir = Path("Results") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    recorder = RunRecorder(run_name, cfg, out_dir, requested_hash)
    best_val, best_epoch, best_state, diverged_epoch = -float("inf"), 0, None, None
    with (out_dir / "metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "lr", f"train_{train_label}", f"val_{metric_name}", "train_s", "eval_s"])
        for epoch in range(1, total_epochs + 1):
            t0 = time.perf_counter()
            train_m = train_epoch(model, train_loader, optimizer, device, task, grad_clip=cfg["train"].get("grad_clip", 1.0))
            t1 = time.perf_counter()
            if not math.isfinite(train_m):
                diverged_epoch = epoch
                print(f"Epoch {epoch:03d} | training loss is not finite: stopping; best epoch is {best_epoch}", flush=True)
                break
            val_m = evaluate(model, val_loader, device, task, binary_metric=metric_name)
            t2 = time.perf_counter()
            lr = optimizer.param_groups[0]["lr"]
            scheduler.step()
            writer.writerow([epoch, f"{lr:.6g}", f"{train_m:.6f}", f"{val_m:.6f}", f"{t1 - t0:.3f}", f"{t2 - t1:.3f}"])
            f.flush()
            recorder.log_epoch(t1 - t0, t2 - t1)
            if better(val_m, best_val):
                best_val, best_epoch = val_m, epoch
                best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            if epoch % 10 == 0:
                print(f"Epoch {epoch:03d} | LR: {lr:.2e} | Train {train_label.upper()}: {train_m:.4f} | Val {metric_name.upper()}: {val_m:.4f}")
            if stop_after is not None and epoch >= stop_after:
                print(f"Stopping after epoch {epoch} (--stop-after)", flush=True)
                break

    if best_state is None:
        raise RuntimeError(f"training diverged at epoch {diverged_epoch} before any epoch could be selected")
    model.load_state_dict(best_state)
    if save_weights:
        torch.save(best_state, out_dir / "best.pt")
    test_m = evaluate(model, test_loader, device, task, binary_metric=metric_name)
    summary = {
        f"best_val_{metric_name}": best_val,
        f"test_{metric_name}": test_m,
        "best_epoch": best_epoch,
        "metric": metric_name,
        "diverged_epoch": diverged_epoch,
    }
    if task == "binary_classification":
        for split_name, loader in (("val", val_loader), ("test", test_loader)):
            summary.update({f"{split_name}_{k}": v for k, v in evaluate_binary(model, loader, device).items()})
    if cfg["data"].get("dataset") == "mantra" and task in ("classification", "betti"):
        summary.update({f"test_{k}": v for k, v in evaluate_mantra_target(model, test_loader, device, task).items()})
    if cfg["data"].get("dataset") == "mantra" and cfg["data"].get("target", "orientable") == "orientable":
        summary["probes"] = {
            label: evaluate_binary(model, loader, device) for label, loader in mantra_probe_sets(cfg).items()
        }
    complete = diverged_epoch is None and (stop_after is None or stop_after >= total_epochs)
    manifest = recorder.finish(summary, model, complete)
    t = manifest["timing"]
    print(f"\nBest Val {metric_name.upper()}: {best_val:.4f} | Test {metric_name.upper()}: {test_m:.4f}")
    print(f"Wall clock: {t['total_seconds']:.0f}s over {t['epochs']} epochs ({t['mean_epoch_seconds']}s/epoch)")


if __name__ == "__main__":
    main()
