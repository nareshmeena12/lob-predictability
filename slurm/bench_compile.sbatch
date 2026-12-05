#!/bin/bash
#SBATCH -A m4392_g
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --gpus 1
#SBATCH -c 32
#SBATCH -t 00:20:00
#SBATCH -J lob-bench-compile
#SBATCH -o logs/bench_compile_%j.out
# torch.compile vs eager on LRCX + the smallest stock, 2 epochs x 3 reps each (scripts/bench_compile.py).
#   sbatch slurm/bench_compile.sbatch
#   sbatch --export=ALL,BENCH_ARGS="--max-batches 800" slurm/bench_compile.sbatch
set -uo pipefail
source slurm/env.sh
CONFIG="${CONFIG:-configs/full.yaml}"
export OMP_NUM_THREADS=16
echo "host $(hostname)  config $CONFIG  $(date)  git $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
# shellcheck disable=SC2086
python scripts/bench_compile.py --config "$CONFIG" --runtime perlmutter ${BENCH_ARGS:-}
