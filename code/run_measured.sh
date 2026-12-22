#!/usr/bin/env bash
# Measured tropical sites: parse the raw downloads (optional), forecasts and switching per site,
# checks against ITU-R.  Usage: bash run_measured.sh [SITE ...]   (default: all five series)
# Raw data: see measured.py; parse with  python3 measured.py RAW_ASOS_DIR RAW_INPE_DIR
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 KERAS_BACKEND=jax
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
SITES=${*:-ATTO_RD80 ATTO_PARSIVEL TJSJ PGUM KMIA}
mkdir -p ../results/logs
P=${P:-4}
printf '%s\n' $SITES | xargs -P "$P" -I{} bash -c 'python3 run_measured.py {} > ../results/logs/measured_{}.log 2>&1 && echo "done {}"'
python3 check_gauge.py > ../results/logs/check_gauge.log 2>&1
python3 check_dynamics.py > ../results/logs/check_dynamics.log 2>&1
python3 check_folds.py > ../results/logs/check_folds.log 2>&1
python3 make_measured.py > ../results/logs/make_measured.log 2>&1
