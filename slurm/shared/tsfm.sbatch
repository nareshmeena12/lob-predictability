#!/bin/bash
#SBATCH -A m4392_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH --gpus 1
#SBATCH -c 32
#SBATCH -t 04:00:00
#SBATCH -J lob-tsfm-sh
#SBATCH -o logs/tsfm_shared_%j.out
# Shared-QOS foundation-model baselines (1 GPU): Chronos-2 variants (+ Fluxion-Tide if a
# checkpoint is configured). Needs no trained model: test labels are rebuilt from the books
# when the per-stock deepLOB run has not finished. Model from the HF cache (prefetch first).
# Skips itself if tsfm.enabled is false. Finished stocks are skipped on resubmit.
#   sbatch slurm/shared/tsfm.sbatch
set -uo pipefail
source slurm/env.sh
CONFIG="${CONFIG:-configs/full.yaml}"
export OMP_NUM_THREADS=8
echo "host $(hostname)  config $CONFIG  gpus ${CUDA_VISIBLE_DEVICES:-?}  HF_HOME $HF_HOME  $(date)"
git rev-parse --short HEAD
python scripts/run_tsfm.py --config "$CONFIG" --runtime perlmutter
