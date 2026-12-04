#!/bin/bash
#SBATCH -A m4392_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH --gpus 2
#SBATCH -c 64
#SBATCH -t 01:30:00
#SBATCH -J lob-build
#SBATCH -o logs/build_%j.out
# Census -> stock selection -> books for the 3 days. CPU work on a shared GPU allocation
# (2 GPUs = 32 cores / 128 GB; the account has GPU hours only). Submit from the repo root:
#   sbatch slurm/build.sbatch
# Fails (non-zero exit) on any §2.5 validation failure. Idempotent: rerun skips done outputs.
set -euo pipefail
source slurm/env.sh
NCPU="${SLURM_CPUS_PER_TASK:-64}"
WORKERS=$(( NCPU / 2 ))          # 64 slurm cpus = 32 physical cores
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
echo "host $(hostname)  cpus $NCPU  workers $WORKERS  $(date)"
git rev-parse --short HEAD

python scripts/census.py --runtime perlmutter
if python - <<'PY'
import sys
from lobpred.selection import read_stock_list
try:
    sys.exit(0 if read_stock_list("configs/stocks.yaml") else 1)
except FileNotFoundError:
    sys.exit(1)
PY
then
  echo "configs/stocks.yaml already has stocks: keeping it"
else
  python scripts/select_stocks.py --runtime perlmutter
fi
cat configs/stocks.yaml

python scripts/build_books.py --runtime perlmutter --day-workers 3 --workers "$WORKERS"
echo "build OK $(date)"
