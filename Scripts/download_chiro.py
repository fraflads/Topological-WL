"""Fetch ChIRo's R/S and ranking splits from figshare, checking that each file unpickles to a
ChIRo DataFrame; if figshare blocks the fetch, print where to download them by hand.

    python Scripts/download_chiro.py            # both tasks
    python Scripts/download_chiro.py --task rs  # one task
"""

from __future__ import annotations

import argparse
import pickle
import sys
import urllib.error
import urllib.request
from pathlib import Path

from twl.neural.datasets.chiro import FIGSHARE, TASKS, raw_path

ROOT = Path(__file__).resolve().parents[1]

UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)


def looks_like_a_pickle(path: Path, label: str) -> bool:
    """A real split unpickles to a DataFrame with the columns the loader reads, the label among them."""
    try:
        with open(path, "rb") as fh:
            frame = pickle.load(fh)
    except Exception:
        return False
    return all(
        c in getattr(frame, "columns", [])
        for c in ("ID", "SMILES_nostereo", "rdkit_mol_cistrans_stereo", label)
    )


def fetch(task: str, split: str, dest: Path) -> tuple[bool, str]:
    url = FIGSHARE.format(fid=TASKS[task]["files"][split])
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=900) as resp:
            body = resp.read()
    except urllib.error.HTTPError as exc:
        return False, f"HTTP {exc.code}"
    except Exception as exc:  # noqa: BLE001
        return False, type(exc).__name__
    if len(body) < 4096:
        return False, f"only {len(body)} bytes -- a challenge page, not data"
    tmp = dest.with_suffix(".partial")
    tmp.write_bytes(body)
    if not looks_like_a_pickle(tmp, TASKS[task]["label"]):
        tmp.unlink()
        return False, "downloaded bytes are not a ChIRo DataFrame"
    tmp.rename(dest)
    return True, f"{len(body) / 1048576:.1f} MB"


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--task", nargs="+", default=sorted(TASKS), choices=sorted(TASKS))
    ap.add_argument("--root", default=str(ROOT / "data"))
    args = ap.parse_args()

    blocked = []
    for task in args.task:
        for split in ("train", "val", "test"):
            dest = raw_path(args.root, task, split)
            if dest.exists() and looks_like_a_pickle(dest, TASKS[task]["label"]):
                print(f"  {task}/{split}: already present")
                continue
            ok, detail = fetch(task, split, dest)
            print(
                f"  {task}/{split}: {'ok ' + detail if ok else 'FAILED -- ' + detail}"
            )
            if not ok:
                blocked.append((task, split, dest))

    if blocked:
        print(
            "\nfigshare refused the automated fetch. The private link works in a\n"
            "browser, so open\n\n    https://figshare.com/s/e23be65a884ce7fc8543\n\n"
            "and download these files, keeping their names, into the directory\n"
            "shown. The three 'contrastive' files there are for a task we do not\n"
            "run and can be skipped.\n"
        )
        for task, split, dest in blocked:
            print(f"    {TASKS[task]['names'][split]}\n        -> {dest.parent}/")
        print(
            "\nThen re-run this script; it verifies each file unpickles to a real\n"
            "ChIRo DataFrame rather than trusting the filename."
        )
        return 1
    print("\nAll splits present and verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
