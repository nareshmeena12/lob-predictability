#!/bin/bash
#SBATCH -A m4392_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 02:00:00
#SBATCH -J lob-build
#SBATCH -o logs/build_%j.out
# Census -> stock selection -> books, CPU work on one full GPU node (the account has GPU
# hours only): 64 cores / 128 Slurm cpus, 256 GB. Submit from the repo root:
#   sbatch slurm/build.sbatch                                  # full plan (configs/full.yaml)
#   sbatch --export=ALL,CONFIG=configs/mini.yaml slurm/build.sbatch
# Pass 1: one process per day file (all days in parallel, ~10-25 GB each). Pass 2: a pool
# over stock-days. Peak RSS of every process is printed and kept in data/meta/build_log.
# Fails (non-zero exit) on any validation failure. Idempotent: a rerun skips done outputs.
set -euo pipefail
source slurm/env.sh
CONFIG="${CONFIG:-configs/full.yaml}"
NCPU="${SLURM_CPUS_PER_TASK:-128}"
WORKERS=$(( NCPU / 2 ))          # 2 hardware threads per core: one worker per physical core
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
STOCKS_FILE=$(python - "$CONFIG" <<'PY'
import sys
from lobpred.config import read_yaml_tree
print(read_yaml_tree(sys.argv[1])["data"]["stocks_file"])
PY
)
NDAYS=$(python - "$CONFIG" <<'PY'
import sys
from lobpred.config import read_yaml_tree
d = read_yaml_tree(sys.argv[1])["data"]["days"]
print(len(set(d["train"] + d["val"] + d["test"])))
PY
)
echo "host $(hostname)  config $CONFIG  cpus $NCPU  pass-1 procs $NDAYS  pass-2 workers $WORKERS  $(date)"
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
    --day-workers "$NDAYS" --workers "$WORKERS"
echo "build OK $(date)"
