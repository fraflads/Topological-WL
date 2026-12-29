#!/usr/bin/env bash
# Synthetic benchmarks: embedding identification, genus on unseen graphs, embedded trees.
# Extra arguments go to twl-train (e.g. --cells maps_cwl_tgnr --seeds 0).
set -euo pipefail
twl-train --grid Configs/synthetic/maps.yaml "$@"
twl-train --grid Configs/synthetic/genus.yaml "$@"
twl-train --grid Configs/synthetic/trees.yaml "$@"
