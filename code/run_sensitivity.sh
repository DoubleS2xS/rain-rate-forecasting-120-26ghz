#!/usr/bin/env bash
# Sensitivity of forecast skill and switching gain to the rain dynamics:
# time-scale factor s in {0.5, 1, 2} x smoothing time tau_s in {0, 1, 2, 3, 5} min, 3 realisations each,
# persistence, AR(5) and GBM.  The same three noise realisations are used for every grid point.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
JOBS=$(mktemp)
for s in 0.5 1 2; do for t in 0 1 2 3 5; do for seed in 0 1 2; do
  echo "S${s}_T${t} $seed $s $t"; done; done; done > "$JOBS"
mkdir -p ../results/logs
P=${P:-4}
xargs -P "$P" -L 1 bash -c 'python3 run_forecast.py "$0" "$1" --models "Persistence,AR(5),GBM" --s "$2" --tau "$3" --tag sensitivity > ../results/logs/sens_$0_s$1.log 2>&1 && python3 run_switching.py "$0" "$1" --tag sensitivity --s "$2" --tau "$3" >> ../results/logs/sens_$0_s$1.log 2>&1 && echo "done $0 $1"' < "$JOBS"
