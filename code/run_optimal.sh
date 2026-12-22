#!/usr/bin/env bash
# Bayes-optimal benchmark (optimal.py) for every realisation of the study.
# Needs the test forecasts written by run_jobs.sh and run_sensitivity.sh in $ML_RAIN_WORK.
# Usage: bash run_optimal.sh [main|sensitivity|all] [jobs-file for main: lines "CASE SEED"]
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p ../results/logs
P=${P:-4}
PART=${1:-all}
JOBS=${2:-}
if [ "$PART" != sensitivity ]; then
  if [ -z "$JOBS" ]; then
    JOBS=$(mktemp)
    for c in P1853 SMOOTH3; do for seed in 0 1 2 3 4 5 6 7 8 9; do echo "$c $seed"; done; done > "$JOBS"
  fi
  xargs -P "$P" -L 1 bash -c 'python3 optimal.py "$0" "$1" > ../results/logs/optimal_$0_s$1.log 2>&1 && echo "done $0 $1"' < "$JOBS"
fi
if [ "$PART" != main ]; then
  for s in 0.5 1 2; do for t in 0 1 2 3 5; do for seed in 0 1 2; do echo "S${s}_T${t} $seed $s $t"; done; done; done |
    xargs -P "$P" -L 1 bash -c 'python3 optimal.py "$0" "$1" --tag sensitivity --s "$2" --tau "$3" > ../results/logs/optimal_sens_$0_s$1.log 2>&1 && echo "done $0 $1"'
fi
