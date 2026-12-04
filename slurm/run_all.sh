#!/bin/bash
# Shared body of train.sbatch and train_interactive.sh: launcher -> evaluate -> analyse.
# Expects to run on a GPU node with slurm/env.sh sourced.
set -uo pipefail
CONFIG="${CONFIG:-configs/full.yaml}"
JOBS_PER_GPU="${JOBS_PER_GPU:-3}"
NCPU="${SLURM_CPUS_PER_TASK:-$(nproc)}"
CPUS=$(( NCPU / 2 > 0 ? NCPU / 2 : 1 ))     # physical cores
echo "host $(hostname)  config $CONFIG  gpus ${CUDA_VISIBLE_DEVICES:-auto}  jobs/gpu $JOBS_PER_GPU  cores $CPUS  $(date)"
git rev-parse --short HEAD
nvidia-smi --query-gpu=index,name,memory.total --format=csv

# shellcheck disable=SC2086
python -m lobpred.train.launch --config "$CONFIG" --runtime perlmutter --gpus auto \
    --jobs-per-gpu "$JOBS_PER_GPU" --cpus "$CPUS" ${TRAIN_EXTRA:+--extra $TRAIN_EXTRA}
train_rc=$?
[ $train_rc -ne 0 ] && echo "some runs failed or are unfinished (rc=$train_rc); evaluating the finished ones"

python scripts/evaluate.py --config "$CONFIG" --runtime perlmutter || exit 1
python scripts/analyse.py --config "$CONFIG" --runtime perlmutter || exit 1
echo "done $(date)"
exit $train_rc
