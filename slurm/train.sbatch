#!/bin/bash
#SBATCH -A m4392_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 02:00:00
#SBATCH -J lob-train
#SBATCH -o logs/train_%j.out
# All 30 runs on one node (4 x A100), then evaluate + analyse, then copy tables/figures
# to $HOME/lob-results (scratch is purged). Submit from the repo root:
#   sbatch slurm/train.sbatch
# Resubmit the same command if it times out: finished runs are skipped, unfinished resume.
# Override per submission, e.g.  JOBS_PER_GPU=2 sbatch slurm/train.sbatch
set -uo pipefail
source slurm/env.sh
JOBS_PER_GPU="${JOBS_PER_GPU:-3}"
CPUS=$(( ${SLURM_CPUS_PER_TASK:-128} / 2 ))    # physical cores
echo "host $(hostname)  gpus ${CUDA_VISIBLE_DEVICES:-?}  jobs/gpu $JOBS_PER_GPU  cores $CPUS  $(date)"
git rev-parse --short HEAD
nvidia-smi --query-gpu=index,name,memory.total --format=csv

python -m lobpred.train.launch --runtime perlmutter --gpus auto \
    --jobs-per-gpu "$JOBS_PER_GPU" --cpus "$CPUS" ${TRAIN_EXTRA:+--extra $TRAIN_EXTRA}
train_rc=$?
[ $train_rc -ne 0 ] && echo "some runs failed (rc=$train_rc); evaluating the finished ones"

python scripts/evaluate.py --runtime perlmutter || exit 1
python scripts/analyse.py --runtime perlmutter || exit 1
echo "results exported to $HOME/lob-results  $(date)"
exit $train_rc
