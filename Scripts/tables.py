"""The paper's result tables from the runs under Results/, written to Results/tables/<name>.md.

    python Scripts/tables.py synthetic    # Tables 2 and 6
    python Scripts/tables.py mantra       # Tables 3(a), 8 and 9
    python Scripts/tables.py chiro        # Tables 3(b), 11 and 12
    python Scripts/tables.py timing       # Table 4 and the epoch times of Appendix G
    python Scripts/tables.py all [--results other/Results]

Means over the seeds present, ± the standard deviation; accuracies in percent; s/ep is the training time
per epoch averaged over epochs 2 to 10, from the runs of Scripts/timing.sh.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from twl.neural.training.manifest import config_hash, load_manifest  # noqa: E402


# --- runs -------------------------------------------------------------------------


def load_runs(results: Path) -> dict[str, dict]:
    """Complete runs of the current manifest format; the others are listed, not used."""
    runs, skipped = {}, []
    for mf in sorted(results.glob("*/manifest.json")):
        m, problem = load_manifest(mf)
        if problem is None:
            m["train_seconds"] = train_seconds(mf.parent)
            runs[mf.parent.name] = m
        else:
            skipped.append(f"{mf.parent.name}: {problem}")
    if skipped:
        print(f"ignoring {len(skipped)} run(s):\n  " + "\n  ".join(skipped), file=sys.stderr)
    return runs


def train_seconds(run_dir: Path) -> dict[int, float]:
    """The training seconds of each epoch, from the run's metrics.csv."""
    try:
        with open(run_dir / "metrics.csv", newline="") as f:
            return {int(r["epoch"]): float(r["train_s"]) for r in csv.DictReader(f)}
    except FileNotFoundError:
        return {}


def cells_of(runs: dict[str, dict]) -> dict[str, list[dict]]:
    """Runs grouped by cell (the name without its seed suffix).  The seeds of a cell
    must agree on everything but the seed, or the tables are not built; the run count per cell is printed."""
    out: dict[str, list[dict]] = {}
    for name, m in runs.items():
        out.setdefault(re.sub(r"_s\d+$", "", name), []).append(m)

    def without_seed(m):
        c = json.loads(json.dumps(m["config"]))
        c.get("train", {}).pop("seed", None)
        return config_hash(c)

    for cell, ms_ in out.items():
        groups: dict[str, list[str]] = {}
        for m in ms_:
            groups.setdefault(without_seed(m), []).append(m.get("run", "?"))
        if len(groups) > 1:
            lines = [f"  config {chr(97 + i)}: {', '.join(sorted(runs))}" for i, runs in enumerate(groups.values())]
            raise SystemExit(f"{cell}: its runs have {len(groups)} different configs\n" + "\n".join(lines)
                             + "\nrerun or remove the runs that do not belong, then build the tables again")
    if out:
        print("runs per cell: " + ", ".join(f"{c} {len(v)}" for c, v in sorted(out.items())), file=sys.stderr)
    return out


def ms(values, digits=1):
    if not values:
        return "--"
    mean = statistics.mean(values) * 100
    if len(values) == 1:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {statistics.stdev(values) * 100:.{digits}f}"


def field(cells, cell, key):
    return [m["result"][key] for m in cells.get(cell, []) if m["result"].get(key) is not None]


def params(cells, cell):
    ms_ = cells.get(cell, [])
    return f"{ms_[0]['model']['parameters']:,}" if ms_ else "--"


TIMED_EPOCHS = range(2, 11)


def sec_per_epoch(cells, cell, digits=1):
    """The training seconds per epoch of epochs 2 to 10, averaged over the epochs and then over the seeds;
    runs shorter than 10 epochs are not used.  digits=None: two decimals below 10 s, one from 10 s up."""
    v = []
    for m in cells.get(cell, []):
        t = m["train_seconds"]
        if all(e in t for e in TIMED_EPOCHS):
            v.append(statistics.mean(t[e] for e in TIMED_EPOCHS))
    if not v:
        return "--"
    sec = statistics.mean(v)
    return f"{sec:.{(2 if sec < 10 else 1) if digits is None else digits}f}"


def table(title, header, rows):
    lines = [f"### {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


# --- synthetic --------------------------------------------------------------------

VARIANTS = [("GIN", "gin"), ("PPGN", "ppgn"), ("CGN k=1", "cgn_k1"), ("CGN k=3, shuffled", "cgn_k3_shuf"),
        ("TGN-R, shuffled", "tgnr_shuf"), ("TGN-D, shuffled", "tgnd_shuf"), ("CGN k=3", "cgn_k3"), ("TGN-R", "tgnr"), ("TGN-D", "tgnd")]


def synthetic(cells) -> str:
    def acc(cell):
        return ms(field(cells, cell, "test_acc"))
    main = [(label, ms(field(cells, f"synthetic_maps_cwl_{variant}", "test_acc")).split(" ±")[0],
             ms(field(cells, f"synthetic_maps_2twlr_{variant}", "test_acc")).split(" ±")[0],
             ms(field(cells, f"synthetic_maps_complete_ext_{variant}", "test_acc")).split(" ±")[0],
             ms(field(cells, f"synthetic_genus_{variant}", "test_acc")).split(" ±")[0])
            for label, variant in VARIANTS if variant in ("gin", "ppgn", "cgn_k3", "tgnr", "tgnd")]
    full = [(label, params(cells, f"synthetic_maps_cwl_{variant}"),
             acc(f"synthetic_maps_cwl_{variant}"), acc(f"synthetic_maps_2twlr_{variant}"),
             acc(f"synthetic_maps_complete_ext_{variant}"), acc(f"synthetic_trees_{variant}"), acc(f"synthetic_genus_{variant}"))
            for label, variant in VARIANTS]
    return (table("Table 2: synthetic benchmarks, test accuracy (%)", ["Model", "G_CWL", "G_2TWL-R", "G_3TWL-R", "Genus"], main)
            + "\n" + table("Table 6: synthetic benchmarks in full", ["Model", "Params", "G_CWL", "G_2TWL-R", "G_3TWL-R", "Trees", "Genus"], full))


# --- MANTRA ---------------------------------------------------------------------------

MANTRA_MAIN = [("GIN", "gin"), ("PPGN", "ppgn"), ("CGN", "cgn_k3"), ("TGN-R", "tgnr")]
MANTRA_ABLATION = [("GIN", "gin"), ("PPGN (no rotation)", "ppgn"), ("CGN k=1", "cgn_k1"), ("CGN, shuffled", "cgn_k3_shuf"),
                   ("TGN-R, shuffled", "tgnr_shuf"), ("CGN", "cgn_k3"), ("TGN-R", "tgnr")]


def mantra(cells) -> str:
    def res(cell, key):
        return ms(field(cells, cell, key), digits=0)

    main = [(label, res(f"mantra_{variant}_e6", "test_balanced"), res(f"mantra_{variant}_e6", "test_auc"),
             res(f"mantra_{variant}_e6", "test_acc"), sec_per_epoch(cells, f"timing_mantra_{variant}")) for label, variant in MANTRA_MAIN]

    def bal_auc(cell, hard=False, digits=0):
        bs = field(cells, cell, "test_hard_balanced" if hard else "test_balanced")
        as_ = field(cells, cell, "test_hard_auc" if hard else "test_auc")
        if not bs or not as_:
            return "--"
        return f"{statistics.mean(bs) * 100:.{digits}f} ({statistics.mean(as_) * 100:.{digits}f})"

    abl = []
    for label, variant in MANTRA_ABLATION:
        e6, e100 = f"mantra_{variant}_e6", f"mantra_{variant}_e100"
        if e6 not in cells and e100 not in cells:
            continue
        abl.append((label, params(cells, e6 if e6 in cells else e100), bal_auc(e6), bal_auc(e6, True), bal_auc(e100), bal_auc(e100, True)))
    out = table("Table 3(a): MANTRA orientability, 6 epochs; s/ep from the timing runs", ["Model", "Bal. acc.", "AUROC", "Acc.", "s/ep"], main)
    out += "\n" + table("Table 8: orientability ablation, balanced accuracy (AUROC)", ["Model", "Params", "6 ep, full", "6 ep, hard", "100 ep, full", "100 ep, hard"], abl)

    # Table 9: the probes every MANTRA orientability run stores (loaders.mantra_probe_sets); two draws as "a / b".
    def probe(cell, label, key):
        return [m["result"]["probes"][label][key] for m in cells.get(cell, [])
                if m["result"].get("probes", {}).get(label, {}).get(key) is not None]

    keys = ("balanced", "auc", "hard_balanced", "hard_auc")

    def four(cell, labels):
        return [" / ".join(ms(probe(cell, lab, key)) for lab in labels) for key in keys]

    def spread(cell):
        """Largest change, in points, of a seed-mean score across the stored test inputs."""
        labels = {lab for m in cells.get(cell, []) for lab in m["result"].get("probes", {})}
        means = {k: [statistics.mean(v) * 100 for lab in labels if (v := probe(cell, lab, k))] for k in keys}
        return max((max(v) - min(v) for v in means.values() if v), default=float("nan"))

    arms = [("canonical", "mantra_tgnr_e100", [("canonical", ["canonical"]), ("relabelled", ["relabelled_1", "relabelled_2"]),
                                               ("coin-flipped", ["coinflip_1", "coinflip_2"]), ("shuffled", ["shuffled"])]),
             ("relabelled", "mantra_tgnr_relabelled_e100", [("canonical", ["canonical"]),
                                                           ("relabelled", ["relabelled_1", "relabelled_2"]),
                                                           ("coin-flipped", ["coinflip_1", "coinflip_2"]), ("shuffled", ["shuffled"])]),
             ("coin-flipped", "mantra_tgnr_coinflip_e100", [("any", ["canonical"])]),
             ("PPGN", "mantra_ppgn_e100", [("any", ["canonical"])]),
             ("coin-flipped, 300 ep", "mantra_tgnr_coinflip_e300", [("canonical", ["canonical"]),
                                                                   ("relabelled", ["relabelled_1", "relabelled_2"]),
                                                                   ("coin-flipped", ["coinflip_1", "coinflip_2"]), ("shuffled", ["shuffled"])])]
    link, notes = [], []
    for train, cell, tests in arms:
        if cell not in cells:
            continue
        link += [(train, test, *four(cell, labels)) for test, labels in tests]
        if tests[0][0] == "any":
            notes.append(f"{train}: largest change across test inputs {spread(cell):.2f} points")
    if link:
        out += "\n" + table("Table 9: TGN-R under different link directions; balanced accuracy and AUROC, full test split and hard subset",
                            ["Training", "Test", "Bal. acc.", "AUROC", "Bal. acc., hard", "AUROC, hard"], link)
        out += "".join(f"\n{n}" for n in notes) + ("\n" if notes else "")

    # The benchmark's own setting and the type and Betti targets (sentences in the paper, not tables).
    bench = []
    for lr in ("0.001", "0.01"):
        cell = f"mantra_tgnr_scalar_e6_lr{lr}"
        if cell in cells:
            per_seed = ", ".join(f"{v * 100:.0f}" for v in field(cells, cell, "test_balanced"))
            bench.append((lr, ms(field(cells, cell, "test_balanced"), digits=0), ms(field(cells, cell, "test_auc")), per_seed))
    if bench:
        out += "\n" + table("MANTRA in the benchmark's setting (raw degree, six epochs): TGN-R", ["Rate", "Bal. acc.", "AUROC", "Bal. acc. per seed"], bench)
    tb = []
    for feat in ("onehot", "nofeat"):
        # Orientability with the degree is the ablation's TGN-R at 100 epochs.
        o = "mantra_tgnr_e100" if feat == "onehot" else f"mantra_orientability_tgnr_{feat}_e100"
        t, b = f"mantra_type_tgnr_{feat}_e100", f"mantra_betti_tgnr_{feat}_e100"
        if t in cells or b in cells or o in cells:
            tb.append((feat, bal_auc(o, digits=1), bal_auc(o, True, digits=1), ms(field(cells, t, "test_acc")),
                       *(ms(field(cells, b, f"test_b{i}_acc")) for i in range(3))))
    if tb:
        out += "\n" + table("MANTRA with and without vertex features, TGN-R, 100 epochs: orientability balanced accuracy (AUROC), "
                            "homeomorphism type and Betti numbers test accuracy (%)",
                            ["Features", "Orientability", "Orientability, hard", "Type", "b0", "b1", "b2"], tb)
    return out


# --- ChIRo ------------------------------------------------------------------------------

def chiro(cells) -> str:
    rows = [("CGN", ms(field(cells, "chiro_rs_cgn", "test_acc")), ms(field(cells, "chiro_rank_cgn", "test_rank_acc")), sec_per_epoch(cells, "timing_chiro_cgn")),
            ("TGN-R", ms(field(cells, "chiro_rs_tgnr", "test_acc")), ms(field(cells, "chiro_rank_tgnr", "test_rank_acc")), sec_per_epoch(cells, "timing_chiro_tgnr"))]
    controls = [(label, params(cells, f"chiro_rs_{v}"), ms(field(cells, f"chiro_rs_{v}", "test_acc")),
                 params(cells, f"chiro_rank_{v}"), ms(field(cells, f"chiro_rank_{v}", "test_rank_acc")))
                for label, v in (("GIN", "gin"), ("PPGN", "ppgn"), ("CGN k=1", "cgn_k1"), ("CGN, shuffled", "cgn_shuf"),
                                  ("TGN-R, shuffled", "tgnr_shuf"), ("CGN", "cgn"), ("TGN-R", "tgnr"))]
    readouts = [(label, *[x for (model, task), chance in zip(READOUT_COLUMNS, CHANCE[suffix])
                          for x in (ms(field(cells, f"chiro_{task}_{model}{suffix}", "test_acc" if task == "rs" else "test_rank_acc")), chance)])
                for label, suffix in (("Single-pass (i)", "_single"), ("Joint (ii)", "_joint"), ("Ours", ""))]
    header = ["Readout"] + [x for model, task in READOUT_COLUMNS
                            for x in (f"{model.upper()} {'R/S' if task == 'rs' else 'Ranking'}", "At chance")]
    return (table("Table 3(b): ChIRo, accuracy (%) on R/S and ranking; ranking s/ep from the timing runs", ["Model", "R/S", "Ranking", "s/ep"], rows)
            + "\n" + table("Table 11: ChIRo controls in the settings of the reported CGN and TGN-R cells, accuracy (%)",
                           ["Model", "R/S params", "R/S", "Ranking params", "Ranking"], controls)
            + "\n" + table("Table 12: ChIRo readouts, each at the setting of its own hyperparameter search, accuracy (%)",
                           header, readouts)
            + "\n" + CHANCE_NOTE + "\n")


READOUT_COLUMNS = [("cgn", "rs"), ("cgn", "rank"), ("tgnr", "rs"), ("tgnr", "rank")]
CHANCE = {"_single": ("15/36", "0/36", "20/20", "0/24"), "_joint": ("3/36", "0/36", "9/20", "0/24"),
          "": ("0/36", "0/36", "0/20", "0/24")}
CHANCE_NOTE = ("The 'At chance' columns are fixed values: they count the settings of each readout's hyperparameter search "
               "that stay at chance, and the searches are not part of this repository.")


# --- runtimes ---------------------------------------------------------------------------

# Table 4's rows: label and cell suffix on the synthetic groups, MANTRA and ChIRo.
RUNTIME_ROWS = [("CGN", "cgn", "cgn_k3", "cgn"), ("TGN-R", "tgnr", "tgnr", "tgnr"), ("TGN-D", "tgnd", "tgnd", "tgnd")]
APPENDIX_G = [("GIN", "gin"), ("PPGN", "ppgn"), ("CGN", "cgn_k3"), ("TGN-R", "tgnr"), ("TGN-D", "tgnd")]


def timing(cells) -> str:
    def with_batch(cell, digits):
        s = sec_per_epoch(cells, cell, digits)
        return f"{s} ({cells[cell][0]['config']['train']['batch_size']})" if s != "--" else s

    rows = [(label, *(with_batch(f"timing_scale_n{n}_{syn}", None) for n in (10, 20, 40, 80)),
             with_batch(f"timing_mantra_{man}", 1), with_batch(f"timing_chiro_{chi}", 1))
            for label, syn, man, chi in RUNTIME_ROWS]
    app_g = [(label, sec_per_epoch(cells, f"timing_maps_2twlr_{v}", None)) for label, v in APPENDIX_G]
    return (table("Table 4: training time in seconds per epoch, batch size in parentheses",
                  ["Model", "n=10", "n=20", "n=40", "n=80", "MANTRA", "ChIRo"], rows)
            + "\n" + table("Appendix G: training time in seconds per epoch on the 2TWL-R group (identification)",
                           ["Model", "s/ep"], app_g))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", choices=["synthetic", "mantra", "chiro", "timing", "all"])
    ap.add_argument("--results", type=Path, default=ROOT / "Results")
    a = ap.parse_args()
    runs = load_runs(a.results)
    cells = cells_of(runs)
    out_dir = ROOT / "Results" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = {"synthetic": lambda: synthetic(cells), "mantra": lambda: mantra(cells), "chiro": lambda: chiro(cells),
             "timing": lambda: timing(cells)}
    for name in (list(parts) if a.which == "all" else [a.which]):
        text = parts[name]()
        (out_dir / f"{name}.md").write_text(text)
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
