#!/usr/bin/env bash
# MANTRA: orientability (main models, ablation, link-direction robustness, the benchmark's own
# setting, no vertex features) and the homeomorphism type and Betti numbers.
# Extra arguments go to twl-train (e.g. --cells tgnr_e6 --seeds 0).
set -euo pipefail
twl-train --grid Configs/mantra/orientability.yaml "$@"
twl-train --grid Configs/mantra/link_orientation.yaml "$@"
twl-train --grid Configs/mantra/benchmark_setting.yaml "$@"
twl-train --grid Configs/mantra/type_betti.yaml "$@"
