#!/bin/bash
#SBATCH -A m4392_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 06:00:00
#SBATCH -J lob-train
#SBATCH -o logs/train_%j.out
# Everything after the build on one node (4 x A100 40 GB), see slurm/run_all.sh:
#   per-stock training (full: 60 runs, largest first, 3 per GPU) -> pooled model + fine-tuning
#   (GPUs 0-2) in parallel with the Chronos-2 baselines (GPU 3) -> optional 2019 check ->
#   evaluate -> analyse -> copy tables/figures to $HOME/lob-results/<plan>.
# Submit from the repo root:
#   sbatch slurm/train.sbatch
#   sbatch --export=ALL,RUN_2019=1 slurm/train.sbatch               # + out-of-period check
#   sbatch --export=ALL,RUN_TRAIN=0,RUN_POOLED=0 slurm/train.sbatch # only TSFM + evaluation
#   sbatch --export=ALL,CONFIG=configs/mini.yaml slurm/train.sbatch # mini plan (no Phase 2 stages)
# Resubmit the same command after a timeout: finished work is skipped, unfinished resumes.
set -uo pipefail
source slurm/env.sh
exec bash slurm/run_all.sh
