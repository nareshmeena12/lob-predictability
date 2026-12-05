#!/bin/bash
# Shared body of train.sbatch and train_interactive.sh. Expects a GPU node with slurm/env.sh
# sourced. Stages (each idempotent: rerunning skips finished work and resumes the rest):
#   1. per-stock training (60 runs, all GPUs)                       RUN_TRAIN=1
#   2. pooled model -> zero-shot -> fine-tuning                       RUN_POOLED=1  (needs pooled.enabled)
#   3. foundation-model baselines (Chronos-2), in parallel with 2    RUN_TSFM=1    (needs tsfm.enabled)
#   4. 2019/2020 out-of-period: build books + inference              RUN_2019=0    (1 forces it on)
#   5. evaluate (main, TSFM, out-of-period) + analyse + export       always
# Rolling windows: WINDOWS="W2 W3" adds per-stock training + evaluation for those windows
# (results/<plan>/<window>/) and a cross-window summary (results/<plan>/windows/). Pooled,
# TSFM and out-of-period stay on W1 (the plan's own days).
# Other knobs: CONFIG, JOBS_PER_GPU (3), TRAIN_EXTRA (flags for scripts/train.py).
set -uo pipefail
CONFIG="${CONFIG:-configs/full.yaml}"
JOBS_PER_GPU="${JOBS_PER_GPU:-3}"
WINDOWS="${WINDOWS:-}"
RUN_TRAIN="${RUN_TRAIN:-1}" RUN_POOLED="${RUN_POOLED:-1}" RUN_TSFM="${RUN_TSFM:-1}" RUN_2019="${RUN_2019:-0}"
NCPU="${SLURM_CPUS_PER_TASK:-$(nproc)}"
CPUS=$(( NCPU / 2 > 0 ? NCPU / 2 : 1 ))     # physical cores
GPUS="${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)}"
NGPU=$(echo "$GPUS" | tr ',' '\n' | grep -c .)
COMMON=(--config "$CONFIG" --runtime perlmutter)
TRAIN=()                                   # COMPILE=1: opt-in torch.compile for per-stock + pooled training
if [ "${COMPILE:-0}" = "1" ]; then TRAIN=(--set train.compile=true); fi
rc=0
stamp() { echo "=== $(date '+%F %T') $*"; }
stamp "host $(hostname)  config $CONFIG  gpus [$GPUS]  jobs/gpu $JOBS_PER_GPU  cores $CPUS"
echo "stages: train=$RUN_TRAIN pooled=$RUN_POOLED tsfm=$RUN_TSFM 2019=$RUN_2019 windows=[W1 $WINDOWS]"
git rev-parse --short HEAD
nvidia-smi --query-gpu=index,name,memory.total --format=csv

if [ "$RUN_TRAIN" = "1" ]; then
  stamp "stage 1: per-stock training"
  # shellcheck disable=SC2086
  python -m lobpred.train.launch "${COMMON[@]}" "${TRAIN[@]}" --gpus auto --jobs-per-gpu "$JOBS_PER_GPU" \
      --cpus "$CPUS" ${TRAIN_EXTRA:+--extra $TRAIN_EXTRA} || { rc=1; echo "some per-stock runs failed"; }
  for W in $WINDOWS; do
    stamp "stage 1, window $W: per-stock training"
    # shellcheck disable=SC2086
    python -m lobpred.train.launch "${COMMON[@]}" "${TRAIN[@]}" --window "$W" --gpus auto --jobs-per-gpu "$JOBS_PER_GPU"         --cpus "$CPUS" ${TRAIN_EXTRA:+--extra $TRAIN_EXTRA} || { rc=1; echo "some $W runs failed"; }
  done
fi

# stages 2 and 3 share the node: TSFM on the last GPU, pooled (+ fine-tuning) on the others
POOLED_GPUS="$GPUS"; TSFM_GPU="${GPUS##*,}"
if [ "$RUN_POOLED" = "1" ] && [ "$RUN_TSFM" = "1" ] && [ "$NGPU" -gt 1 ]; then
  POOLED_GPUS="${GPUS%,*}"
fi
tsfm_pid=""
if [ "$RUN_TSFM" = "1" ]; then
  stamp "stage 3: foundation-model baselines on GPU $TSFM_GPU (log logs/tsfm_${SLURM_JOB_ID:-local}.log)"
  CUDA_VISIBLE_DEVICES="$TSFM_GPU" OMP_NUM_THREADS=8 python scripts/run_tsfm.py "${COMMON[@]}" \
      > "logs/tsfm_${SLURM_JOB_ID:-local}.log" 2>&1 &
  tsfm_pid=$!
fi
if [ "$RUN_POOLED" = "1" ]; then
  stamp "stage 2: pooled model on GPUs [$POOLED_GPUS]"
  CUDA_VISIBLE_DEVICES="$POOLED_GPUS" OMP_NUM_THREADS=8 python scripts/train_pooled.py "${COMMON[@]}" "${TRAIN[@]}" \
      --gpus auto --jobs-per-gpu 2 || { rc=1; echo "pooled stage failed"; }
fi
if [ -n "$tsfm_pid" ]; then
  wait "$tsfm_pid" || { rc=1; echo "TSFM stage failed (see logs/tsfm_${SLURM_JOB_ID:-local}.log)"; }
  tail -n 5 "logs/tsfm_${SLURM_JOB_ID:-local}.log"
fi

if [ "$RUN_2019" = "1" ]; then
  OOP_DAYS=$(python - "$CONFIG" <<'PY'
import sys
from lobpred.config import read_yaml_tree
print(" ".join((read_yaml_tree(sys.argv[1]).get("oop") or {}).get("days", [])))
PY
)
  stamp "stage 4: out-of-period books for $OOP_DAYS + inference"
  # shellcheck disable=SC2086
  OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python scripts/build_books.py "${COMMON[@]}" \
      --days $OOP_DAYS --allow-missing --day-workers 2 --workers "$CPUS" \
      || echo "out-of-period build reported failures: invalid stock-days are skipped below"
  python scripts/run_oop.py "${COMMON[@]}" --enable || { rc=1; echo "out-of-period inference failed"; }
fi

stamp "stage 5: evaluate + analyse"
python scripts/evaluate.py "${COMMON[@]}" || exit 1
python scripts/analyse.py "${COMMON[@]}" || exit 1
if [ -n "$WINDOWS" ]; then
  for W in $WINDOWS; do
    stamp "stage 5, window $W: evaluate + analyse"
    python scripts/evaluate.py "${COMMON[@]}" --window "$W" --kind main || { rc=1; continue; }
    python scripts/analyse.py "${COMMON[@]}" --window "$W" || rc=1
  done
  # shellcheck disable=SC2086
  python scripts/cross_window.py "${COMMON[@]}" --windows W1 $WINDOWS || rc=1
fi
stamp "done (rc=$rc)"
exit $rc
