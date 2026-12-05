#!/bin/bash
# deepLOB v2 + rolling windows + analysis fixes, in one command on a GPU node (interactive or batch).
# Order (every step resumable; rerun the script after a timeout and finished work is skipped):
#   0. rename the absolute-price deepLOB runs (W1) to deepLOB_abs            (once; idempotent)
#   1. TSFM W1 again, in the background on the last GPU: test + validation forecasts with raw
#      quantiles (forecasts.npz) and the calibrated <model>_cal predictions  RUN_TSFM=1
#   2. W1: train the 20 deepLOB v2 runs (all GPUs)                           RUN_W1=1
#   3. W2, W3: all per-stock runs (deepLOB v2, deepOF, deepVOL)              RUN_WINDOWS=1
#   4. evaluate W1 (per-stock + deepLOB_abs + pooled; TSFM; 2019 if present), W2, W3
#   5. cross-window summary  ->  6. analyse W1/W2/W3  ->  export to $HOME/lob-results/<plan>
# Pooled and TSFM models are not retrained here (TSFM only re-forecasts to save the quantiles).
#   bash slurm/run_partA.sh 2>&1 | tee logs/partA_$(date +%m%d_%H%M).log
# TSFM uses the model cache TSFM_HF_HOME (default /pscratch/sd/n/naresh/tideforge/hf), offline.
set -uo pipefail
cd "$(dirname "$0")/.."
source slurm/env.sh
CONFIG="${CONFIG:-configs/full.yaml}"
WINDOWS="${WINDOWS:-W2 W3}"
JOBS_PER_GPU="${JOBS_PER_GPU:-3}"
RUN_TSFM="${RUN_TSFM:-1}" RUN_W1="${RUN_W1:-1}" RUN_WINDOWS="${RUN_WINDOWS:-1}" RUN_EVAL="${RUN_EVAL:-1}"
NCPU="${SLURM_CPUS_PER_TASK:-$(nproc)}"
CPUS=$(( NCPU / 2 > 0 ? NCPU / 2 : 1 ))
GPUS="${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)}"
COMMON=(--config "$CONFIG" --runtime perlmutter)
TRAIN=()                                   # COMPILE=1: opt-in torch.compile for per-stock + pooled training
if [ "${COMPILE:-0}" = "1" ]; then TRAIN=(--set train.compile=true); fi
LOG_ID="${SLURM_JOB_ID:-local}"
mkdir -p logs
rc=0
stamp() { echo "=== $(date '+%F %T') $*"; }
stamp "host $(hostname)  config $CONFIG  gpus [$GPUS]  windows [W1 $WINDOWS]  cores $CPUS  git $(git rev-parse --short HEAD)"

stamp "step 0: deepLOB -> deepLOB_abs (absolute-price runs)"
python scripts/migrate_deeplob_abs.py "${COMMON[@]}" || exit 1

tsfm_pid=""
if [ "$RUN_TSFM" = "1" ]; then
  TSFM_GPU="${GPUS##*,}"
  stamp "step 1: TSFM W1 (forecasts + calibration) on GPU $TSFM_GPU in the background -> logs/tsfm_v2_$LOG_ID.log"
  CUDA_VISIBLE_DEVICES="$TSFM_GPU" OMP_NUM_THREADS=8 HF_HOME="${TSFM_HF_HOME:-/pscratch/sd/n/naresh/tideforge/hf}"       HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/run_tsfm.py "${COMMON[@]}" \
      > "logs/tsfm_v2_$LOG_ID.log" 2>&1 &
  tsfm_pid=$!
fi

if [ "$RUN_W1" = "1" ]; then
  stamp "step 2: W1 deepLOB v2 (20 runs)"
  python -m lobpred.train.launch "${COMMON[@]}" "${TRAIN[@]}" --reps deepLOB --gpus auto \
      --jobs-per-gpu "$JOBS_PER_GPU" --cpus "$CPUS" || { rc=1; echo "some W1 deepLOB runs failed"; }
fi
if [ "$RUN_WINDOWS" = "1" ]; then
  for W in $WINDOWS; do
    stamp "step 3: window $W, all per-stock runs"
    python -m lobpred.train.launch "${COMMON[@]}" "${TRAIN[@]}" --window "$W" --gpus auto \
        --jobs-per-gpu "$JOBS_PER_GPU" --cpus "$CPUS" || { rc=1; echo "some $W runs failed"; }
  done
fi
if [ -n "$tsfm_pid" ]; then
  stamp "waiting for TSFM"
  wait "$tsfm_pid" || { rc=1; echo "TSFM stage failed (logs/tsfm_v2_$LOG_ID.log)"; }
  tail -n 3 "logs/tsfm_v2_$LOG_ID.log"
fi

if [ "$RUN_EVAL" = "1" ]; then
  export OMP_NUM_THREADS=16
  stamp "step 4: evaluate W1 (main, tsfm, oop)"
  python scripts/evaluate.py "${COMMON[@]}" || exit 1
  for W in $WINDOWS; do
    stamp "step 4: evaluate $W"
    python scripts/evaluate.py "${COMMON[@]}" --window "$W" --kind main || exit 1
  done
  stamp "step 5: cross-window summary"
  # shellcheck disable=SC2086
  python scripts/cross_window.py "${COMMON[@]}" --windows W1 $WINDOWS || exit 1
  stamp "step 6: analyse W1 $WINDOWS + export"
  python scripts/analyse.py "${COMMON[@]}" || exit 1
  for W in $WINDOWS; do
    python scripts/analyse.py "${COMMON[@]}" --window "$W" || exit 1
  done
fi
stamp "done (rc=$rc); results in $HOME/lob-results/$(basename "$CONFIG" .yaml)"
exit $rc
