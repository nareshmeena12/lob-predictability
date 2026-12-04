#!/bin/bash
# Same as train.sbatch, for an interactive allocation when the regular queue is slow:
#   salloc -A m4392_g -C gpu -q interactive -N 1 --gpus-per-node=4 -c 128 -t 04:00:00
#   bash slurm/train_interactive.sh                       # CONFIG=configs/mini.yaml for the mini plan
#   RUN_2019=1 bash slurm/train_interactive.sh            # same stage flags as train.sbatch
# 4 h is the interactive limit: if time runs out, start a new salloc and rerun; finished
# runs are skipped and unfinished ones resume. Output is also logged to logs/.
set -uo pipefail
source slurm/env.sh
log="logs/train_interactive_$(date +%Y%m%d_%H%M%S).out"
echo "logging to $log"
bash slurm/run_all.sh 2>&1 | tee "$log"
exit "${PIPESTATUS[0]}"
