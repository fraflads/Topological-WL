# Topological-WL

Code for *Weisfeiler--Leman for Embedded Graphs: Topological Message Passing on
Surfaces*.

The package `twl` has two parts:
`twl/express` implements the Weisfeiler--Leman tests on embedded graphs (CWL, k-TWL-R and k-TWL-D).
`twl/neural` implements the GNN-based models (GIN, PPGN, CGN, TGN-R, TGN-D).

## Setup

```
pip install -e .                # only the WL-tests
pip install -e ".[neural]"      # WL-tests + GNNs
```
## Training
`Configs/` contains model configurations stored by dataset and task. Each config file contains a list of *cells* specifying individual runs.
To train a model, run

```
twl-train --grid Configs/<dataset>/<task>.yaml [--cells CELL ...] [--seeds S ...] [--save-weights]
```
Results are written to `Results/<dataset>_<cell>_s<seed>/metrics.csv` and `manifest.json`;
`--save-weights` also keeps the best-validation weights as `best.pt`.

## Reproducing the tables from the paper
### Expressivity examples in the paper

The three pairs of Figure 2 are in `twl/express/paper_examples`; `twl-compare` runs every
applicable test on a pair and prints which ones separate it:
```
twl-compare twl/express/paper_examples/figure2a_two_embedded_trees.rotsys
twl-compare twl/express/paper_examples/figure2b_two_planar_embeddings.rotsys
twl-compare twl/express/paper_examples/figure2c_cube_planar_and_toroidal.rotsys
```

### Synthetic benchmarks (Table 2, Table 6)

```
Scripts/synthetic.sh
python Scripts/tables.py synthetic
```

### MANTRA (Table 3a, Tables 8 and 9)

Dataset is downloaded automatically. The same commands also give the results stated in the text of
Appendix H: TGN-R in the benchmark's own setting, the homeomorphism type and Betti numbers, and
orientability without vertex features.
```
Scripts/mantra.sh
python Scripts/tables.py mantra
```
The s/ep column comes from `Scripts/timing.sh` (see Runtimes).

### ChIRo (Tables 3b, 11 and 12)

The download script fetches the six split files from the ChIRo authors' figshare
page. If figshare blocks it, it prints the link and the folder for each file:
download them in a browser and run the script again to check them.
```
python Scripts/download_chiro.py
Scripts/chiro.sh
python Scripts/tables.py chiro
```
The s/ep column comes from `Scripts/timing.sh` (see Runtimes).
Table 12's other readouts are the `*_single` (`equivariant_head: false`) and `*_joint` (`pair_head: true`)
cells; the counts at chance come from their searches and are printed as fixed values.

### Runtimes (s/ep of Table 3, Table 4, Appendix G)

Every runtime in the paper is the training time per epoch averaged over epochs 2 to 10, with each
model alone on an NVIDIA RTX 3080.
`Configs/timing/` holds the timed settings at 10 epochs: the 2TWL-R identification cells of
Appendix G, the four size groups of Table 4 (`data/scale_timing/`), MANTRA orientability and ChIRo
ranking, which needs the data of `Scripts/download_chiro.py`.
```
Scripts/timing.sh
python Scripts/tables.py timing
```
The runtimes of CellMP, ChIRo, ChiDeK and ChiENN were measured with their authors' code, which is not
part of this repository.

## New datasets

Write the graphs in a `.rotsys` file, one block per embedded graph: a `label:` line, then
one line per vertex with its neighbours in counter-clockwise order. Blocks are separated
by a blank line. Training splits the graphs 60/20/20 within each class, so give at least
three graphs per class, or add a `split: train|val|test` line to every block.

```
label: 1
1: 2 3 4
2: 1 4 3
3: 1 2 4
4: 1 3 2

label: 0
1: 2 3 4
2: 1 3 4
3: 1 2 4
4: 1 2 3
```
Train the models on it with a grid file whose `data` entry is
`{name: rotsys, path: my_graphs.rotsys}`, or read it from Python with
`twl.neural.datasets.rotsys.load_rotsys("my_graphs.rotsys")`.

## Our synthetic dataset
All files are in `data/synthetic_maps`. In the first three, the embeddings of each graph are pairwise
non-equivalent, and the two embeddings of a pair share their graph and face sizes, hence their genus.

- `synthetic_maps.json`: 253 graphs on 5 to 20 vertices (31 named, 120 from plantri, 39 from surftri,
  40 random, and the 23 graphs of `complete_group.json` not among these), 23,436 embeddings, 20,732 pairs,
  grouped by the weakest of CWL and 2-TWL-R that separates the pair: `CWL` (15,107), `2TWL-R` (5,620),
  or `complete` (5) if neither does.
- `complete_group.json` (group `complete_ext`): 28 graphs on 7 to 18 vertices, 137 embeddings,
  440 pairs that 2-TWL-D separates and 2-TWL-R does not: 3 found by the sampler, 2 constructed
  and 435 found by a targeted search; they include the 5 pairs of `complete`.
- `trees.rotsys`: 50 random trees on 11 to 40 vertices, 2 embeddings each that differ by one
  transposition at a branch vertex, in the labelled format above (one label per embedding,
  10 random relabellings each, with the split).
- 23 more `.rotsys` files: hand-built pairs of embedded graphs for `twl-compare`; each header states
  which tests separate the pair.

## Citation

If you use our code please cite us as

```
@inproceedings{desantis2027weisfeiler,
title={{Weisfeiler--Leman} for embedded graphs: Topological message passing on surfaces},
author={De Santis, Francesco Flaviano and Lüderssen, Sebastian and Indri, Patrick and Kriege, Nils Morten and Gärtner, Thomas and Drucks, Tamara},
booktitle={The Fifteenth International Conference on Learning Representations},
year={2027},
url={https://openreview.net/forum?id=Wsclgm9qCc}
}
```
