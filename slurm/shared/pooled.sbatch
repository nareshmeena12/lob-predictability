#!/bin/bash
#SBATCH -A m4392_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH --gpus 1
#SBATCH -c 32
#SBATCH -t 08:00:00
#SBATCH -J lob-pooled-sh
#SBATCH -o logs/pooled_shared_%j.out
# Shared-QOS pooled model (1 GPU, 16 cores, 64 GB): trains its own model (independent of the
# per-stock jobs) -> in-sample and zero-shot predictions -> fine-tunes the held-out stocks
# (2 at a time on the same GPU). Skips itself if pooled.enabled is false. Resumable.
#   sbatch slurm/shared/pooled.sbatch
set -uo pipefail
source slurm/env.sh
CONFIG="${CONFIG:-configs/full.yaml}"
export OMP_NUM_THREADS=8
echo "host $(hostname)  config $CONFIG  gpus ${CUDA_VISIBLE_DEVICES:-?}  $(date)"
git rev-parse --short HEAD
python scripts/train_pooled.py --config "$CONFIG" --runtime perlmutter --gpus auto --jobs-per-gpu 2
