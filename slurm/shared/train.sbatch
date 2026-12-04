#!/bin/bash
#SBATCH -A m4392_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH --gpus 2
#SBATCH -c 64
#SBATCH -t 08:00:00
#SBATCH -J lob-train-sh
#SBATCH -o logs/train_shared_%j.out
# Shared-QOS per-stock training of one shard: SHARD=i/N picks a deterministic, size-balanced
# subset of the 60 runs (largest first); N jobs with i = 0..N-1 cover every run exactly once,
# and per-run lock files stop two jobs from training the same run. 2 GPUs x JOBS_PER_GPU runs.
#   sbatch --export=ALL,SHARD=0/2 slurm/shared/train.sbatch
#   sbatch --export=ALL,SHARD=1/2 slurm/shared/train.sbatch
# WINDOWS="W2 W3": after W1, the same shard of each rolling window (results/<plan>/<window>/).
# Resubmit the same command after a timeout: finished runs are skipped, the rest resume.
set -uo pipefail
source slurm/env.sh
CONFIG="${CONFIG:-configs/full.yaml}"
SHARD="${SHARD:-0/1}"
JOBS_PER_GPU="${JOBS_PER_GPU:-3}"
CPUS=$(( ${SLURM_CPUS_PER_TASK:-64} / 2 ))
WINDOWS="${WINDOWS:-}"
echo "host $(hostname)  config $CONFIG  windows [W1 $WINDOWS]  shard $SHARD  gpus ${CUDA_VISIBLE_DEVICES:-?}  jobs/gpu $JOBS_PER_GPU  cores $CPUS  $(date)"
git rev-parse --short HEAD
nvidia-smi --query-gpu=index,name,memory.total --format=csv
rc=0
for W in W1 $WINDOWS; do
  WARG=(); [ "$W" != W1 ] && WARG=(--window "$W")
  echo "=== $(date '+%F %T') window $W"
  # shellcheck disable=SC2086
  python -m lobpred.train.launch --config "$CONFIG" --runtime perlmutter ${WARG[@]+"${WARG[@]}"} --gpus auto       --jobs-per-gpu "$JOBS_PER_GPU" --cpus "$CPUS" --shard "$SHARD" ${TRAIN_EXTRA:+--extra $TRAIN_EXTRA} || rc=1
done
exit $rc
