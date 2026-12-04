#!/bin/bash
#SBATCH -A m4392_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH --gpus 1
#SBATCH -c 32
#SBATCH -t 00:45:00
#SBATCH -J lob-preflight-sh
#SBATCH -o logs/preflight_shared_%j.out
# Shared-QOS preflight (1 GPU, 16 cores, 64 GB): every stage once on the smallest stock.
# Non-zero exit (and, in the submit_all.sh chain, cancellation of everything after it) on any FAIL.
#   sbatch slurm/shared/preflight.sbatch
set -uo pipefail
source slurm/env.sh
CONFIG="${CONFIG:-configs/full.yaml}"
export OMP_NUM_THREADS=8
echo "host $(hostname)  config $CONFIG  gpus ${CUDA_VISIBLE_DEVICES:-?}  $(date)"
git rev-parse --short HEAD
nvidia-smi --query-gpu=index,name,memory.total --format=csv
# shellcheck disable=SC2086
python scripts/preflight.py --config "$CONFIG" --runtime perlmutter --clean ${PREFLIGHT_ARGS:-}
