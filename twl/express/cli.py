"""Compare two embedded graphs with every applicable method (``twl-compare``).

    twl-compare twl/express/paper_examples/figure2c_cube_planar_and_toroidal.rotsys
    python -m twl.express.cli data/synthetic_maps/cube_planar_vs_toroidal.rotsys
    python -m twl.express.cli FILE --methods 2TWL-R,3TWL-R-cf,2TWL-D-cf
    python -m twl.express.cli FILE --blocks 0 3   # blocks of a multi-block file
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from twl.express.comparison import METHOD_ORDER, applicable, compare_all, format_results
from twl.express.graph import read_blocks
from twl.express.maps import (
    face_sizes,
    genus,
    is_connected,
    min_degree,
    rotation_isomorphic,
)


def describe(tag: str, graph) -> str:
    bits = [f"{graph.n} vertices", f"{graph.m} edges", f"delta={min_degree(graph)}"]
    if graph.has_rotation:
        bits += [f"genus {genus(graph)}", f"faces {list(face_sizes(graph))}"]
    if not is_connected(graph.adj):
        bits.append("DISCONNECTED")
    return f"{tag}: " + ", ".join(bits)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("path", type=Path, nargs="?", help="a .rotsys file")
    parser.add_argument("--methods", help="comma-separated subset of methods")
    parser.add_argument(
        "--blocks", nargs=2, type=int, default=(0, 1), metavar=("I", "J")
    )
    parser.add_argument("--list-methods", action="store_true")
    args = parser.parse_args(argv)

    if args.list_methods:
        print("\n".join(METHOD_ORDER))
        return 0
    if args.path is None:
        parser.error("the following arguments are required: path")

    blocks = read_blocks(args.path)
    i, j = args.blocks
    if max(i, j) >= len(blocks):
        parser.error(f"{args.path} has {len(blocks)} blocks; asked for {i} and {j}")
    g1, g2 = blocks[i], blocks[j]

    print(describe(f"block {i}", g1))
    print(describe(f"block {j}", g2))
    if g1.has_rotation and g2.has_rotation:
        same = rotation_isomorphic(g1, g2)
        print(f"ground truth: (G,pi) ~_r (G',pi')  ->  {same}")
    print()

    names = tuple(args.methods.split(",")) if args.methods else applicable(g1, g2)
    print(format_results(compare_all(g1, g2, names)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
