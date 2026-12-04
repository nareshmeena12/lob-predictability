#!/bin/bash
#SBATCH -A m4392_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 05:00:00
#SBATCH -J lob-train
#SBATCH -o logs/train_%j.out
# All runs of the plan (full: 20 stocks x 3 reps = 60) on one node (4 x A100 40 GB),
# largest training set first, 3 runs per GPU; then evaluate + analyse, then copy
# tables/figures to $HOME/lob-results/<plan>. Submit from the repo root:
#   sbatch slurm/train.sbatch
#   sbatch --export=ALL,CONFIG=configs/mini.yaml slurm/train.sbatch
# Resubmit the same command after a timeout: finished runs are skipped, unfinished resume
# from their last epoch checkpoint.
# Options (environment): CONFIG, JOBS_PER_GPU (3), TRAIN_EXTRA (flags for scripts/train.py).
set -uo pipefail
source slurm/env.sh
exec bash slurm/run_all.sh
