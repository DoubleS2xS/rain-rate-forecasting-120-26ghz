#!/usr/bin/env bash
# Run every forecasting job of the study, four at a time, one CPU thread each.
# Usage: bash run_jobs.sh [jobs-file]   (default: all cases, seeds 0-9, all models)
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 KERAS_BACKEND=jax
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
JOBS=${1:-}
if [ -z "$JOBS" ]; then
  JOBS=$(mktemp)
  for c in P1853 SMOOTH3; do for s in 0 1 2 3 4 5 6 7 8 9; do
    echo "$c $s Persistence,AR(5),GBM,MLP"; done; done > "$JOBS"
  for m in LSTM GRU; do for c in P1853 SMOOTH3; do for s in 0 1 2 3 4 5 6 7 8 9; do
    echo "$c $s $m"; done; done; done >> "$JOBS"
fi
mkdir -p ../results/logs
P=${P:-4}
xargs -P "$P" -L 1 bash -c 'python3 run_forecast.py "$0" "$1" --models "$2" > ../results/logs/forecast_$0_s$1_${2//[(),]/_}.log 2>&1 && echo "done $0 $1 $2"' < "$JOBS"
