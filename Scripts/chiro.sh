#!/usr/bin/env bash
# ChIRo R/S classification and enantiomer ranking; the first run of each task encodes its splits.
# Extra arguments go to twl-train (e.g. --cells rank_cgn --seeds 0).
set -euo pipefail
# rs_tgnr_joint fits a 10 GB GPU only with expandable segments, as in the paper's runs
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
twl-train --grid Configs/chiro/rs.yaml "$@"
twl-train --grid Configs/chiro/rank.yaml "$@"
