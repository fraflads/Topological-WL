#!/usr/bin/env bash
# Runtimes (s/ep of Table 3, Table 4, Appendix G), alone on the GPU; the ChIRo cells need Scripts/download_chiro.py.
# Extra arguments go to twl-train (e.g. --cells mantra_tgnd).
set -euo pipefail
twl-train --grid Configs/timing/maps.yaml "$@"
twl-train --grid Configs/timing/scale.yaml "$@"
twl-train --grid Configs/timing/mantra.yaml "$@"
twl-train --grid Configs/timing/chiro.yaml "$@"
