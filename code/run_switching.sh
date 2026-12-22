#!/usr/bin/env bash
# Proactive switching (run_switching.py) for every realisation of the two main cases.
# Needs the test forecasts written by run_jobs.sh in $ML_RAIN_WORK.
# Usage: bash run_switching.sh [jobs-file]   (lines "CASE SEED"; default: both cases, seeds 0-9)
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
JOBS=${1:-}
if [ -z "$JOBS" ]; then
  JOBS=$(mktemp)
  for c in P1853 SMOOTH3; do for seed in 0 1 2 3 4 5 6 7 8 9; do echo "$c $seed"; done; done > "$JOBS"
fi
mkdir -p ../results/logs
P=${P:-4}
xargs -P "$P" -L 1 bash -c 'python3 run_switching.py "$0" "$1" > ../results/logs/switching_$0_s$1.log 2>&1 && echo "done $0 $1"' < "$JOBS"
