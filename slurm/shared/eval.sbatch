#!/bin/bash
#SBATCH -A m4392_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH --gpus 1
#SBATCH -c 32
#SBATCH -t 02:00:00
#SBATCH -J lob-eval-sh
#SBATCH -o logs/eval_shared_%j.out
# Shared-QOS evaluation (CPU work; 1 GPU is the smallest shared allocation): metrics + MCS
# for every kind with predictions (main, TSFM, out-of-period), tables, figures, and the copy
# to $HOME/lob-results/<plan>.
#   sbatch slurm/shared/eval.sbatch
set -euo pipefail
source slurm/env.sh
CONFIG="${CONFIG:-configs/full.yaml}"
export OMP_NUM_THREADS=16
echo "host $(hostname)  config $CONFIG  $(date)"
git rev-parse --short HEAD
python scripts/evaluate.py --config "$CONFIG" --runtime perlmutter
python scripts/analyse.py --config "$CONFIG" --runtime perlmutter
WINDOWS="${WINDOWS:-}"                    # rolling windows: per-window evaluation + cross-window summary
if [ -n "$WINDOWS" ]; then
  for W in $WINDOWS; do
    python scripts/evaluate.py --config "$CONFIG" --runtime perlmutter --window "$W" --kind main
    python scripts/analyse.py --config "$CONFIG" --runtime perlmutter --window "$W"
  done
  # shellcheck disable=SC2086
  python scripts/cross_window.py --config "$CONFIG" --runtime perlmutter --windows W1 $WINDOWS
fi
echo "results in $HOME/lob-results  $(date)"
