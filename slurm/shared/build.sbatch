#!/bin/bash
#SBATCH -A m4392_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH --gpus 2
#SBATCH -c 64
#SBATCH -t 03:00:00
#SBATCH -J lob-build-sh
#SBATCH -o logs/build_shared_%j.out
# Shared-QOS build: census -> stock selection -> books. 2 GPUs' worth of a node = 32 cores
# (64 Slurm cpus) and 128 GB; the GPUs stay idle (the account has GPU hours only).
# Pass 1 runs at most MAX_DAY_PROCS day processes at once (each ~10-25 GB), pass 2 uses
# WORKERS processes. Submit from the repo root:
#   sbatch slurm/shared/build.sbatch
#   sbatch --export=ALL,MAX_DAY_PROCS=2,WORKERS=24 slurm/shared/build.sbatch   # if memory is tight
# Fails on any validation failure; idempotent (a rerun skips finished days / stock-days).
set -euo pipefail
source slurm/env.sh
CONFIG="${CONFIG:-configs/full.yaml}"
MAX_DAY_PROCS="${MAX_DAY_PROCS:-3}"
WORKERS="${WORKERS:-32}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
STOCKS_FILE=$(python - "$CONFIG" <<'PY'
import sys
from lobpred.config import read_yaml_tree
print(read_yaml_tree(sys.argv[1])["data"]["stocks_file"])
PY
)
echo "host $(hostname)  config $CONFIG  cpus ${SLURM_CPUS_PER_TASK:-?}  pass-1 procs $MAX_DAY_PROCS  pass-2 workers $WORKERS  $(date)"
git rev-parse --short HEAD
python scripts/census.py --config "$CONFIG" --runtime perlmutter
if python - "$STOCKS_FILE" <<'PY'
import sys
from lobpred.selection import read_stock_list
try:
    sys.exit(0 if read_stock_list(sys.argv[1]) else 1)
except FileNotFoundError:
    sys.exit(1)
PY
then
  echo "$STOCKS_FILE already has stocks: keeping it"
else
  python scripts/select_stocks.py --config "$CONFIG" --runtime perlmutter
fi
cat "$STOCKS_FILE"
python scripts/build_books.py --config "$CONFIG" --runtime perlmutter \
    --day-workers "$MAX_DAY_PROCS" --workers "$WORKERS"
echo "build OK $(date)"
