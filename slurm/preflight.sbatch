#!/bin/bash
#SBATCH -A m4392_g
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --gpus 1
#SBATCH -c 32
#SBATCH -t 00:20:00
#SBATCH -J lob-preflight
#SBATCH -o logs/preflight_%j.out
# Every stage once on one stock with real books (1 epoch, 100 TSFM origins): per-stock
# training x 3 reps, pooled, Chronos-2, evaluation, figures. Prints samples/s per rep, peak
# GPU memory and a PASS/FAIL table; non-zero exit if anything fails. Submit from the repo root
# after the build (and slurm/prefetch_models.sh):
#   sbatch slurm/preflight.sbatch
#   sbatch --export=ALL,PREFLIGHT_ARGS="--stock XYZ --max-batches 300" slurm/preflight.sbatch
set -uo pipefail
source slurm/env.sh
CONFIG="${CONFIG:-configs/full.yaml}"
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-32} / 2 ))
echo "host $(hostname)  config $CONFIG  $(date)"
git rev-parse --short HEAD
nvidia-smi --query-gpu=index,name,memory.total --format=csv
# shellcheck disable=SC2086
python scripts/preflight.py --config "$CONFIG" --runtime perlmutter --clean ${PREFLIGHT_ARGS:-}
