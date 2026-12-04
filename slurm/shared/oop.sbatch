#!/bin/bash
#SBATCH -A m4392_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH --gpus 2
#SBATCH -c 64
#SBATCH -t 03:00:00
#SBATCH -J lob-oop-sh
#SBATCH -o logs/oop_shared_%j.out
# Shared-QOS optional 2019/2020 check: build the out-of-period books for the plan's symbols
# (missing symbols logged) and apply the trained per-stock models. Needs the training shards
# finished and the 2 raw files (DOWNLOAD_2019=1 bash slurm/download.sh).
#   sbatch slurm/shared/oop.sbatch
set -uo pipefail
source slurm/env.sh
CONFIG="${CONFIG:-configs/full.yaml}"
OOP_DAYS=$(python - "$CONFIG" <<'PY'
import sys
from lobpred.config import read_yaml_tree
print(" ".join((read_yaml_tree(sys.argv[1]).get("oop") or {}).get("days", [])))
PY
)
echo "host $(hostname)  config $CONFIG  days $OOP_DAYS  $(date)"
git rev-parse --short HEAD
# shellcheck disable=SC2086
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python scripts/build_books.py --config "$CONFIG" \
    --runtime perlmutter --days $OOP_DAYS --allow-missing --day-workers 2 --workers "${WORKERS:-32}" \
    || echo "out-of-period build reported failures: invalid stock-days are skipped below"
OMP_NUM_THREADS=8 python scripts/run_oop.py --config "$CONFIG" --runtime perlmutter --enable
