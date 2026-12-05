#!/bin/bash
# Databento 6-month study (Part B) on an interactive GPU node. Every stage is resumable: after
# the allocation ends, get a new one and rerun the same command; finished work is skipped.
#   STAGE=prep   convert (CPUs) -> windows from the data -> cross-check vs ITCH, then STOP
#                (review results/databento/tables/crosscheck.csv before any training)
#   STAGE=train  per-stock runs of all windows (W1..W5), then pooled + TSFM in W5
#                WINDOWS="W3" (env) limits train/eval to those windows; pooled + TSFM only if W5 is included.
#                One shared 2-GPU job per window: STAGE=train WINDOWS=W2 ..., then STAGE=eval (all windows)
#   STAGE=eval   evaluate W1..W5 -> cross-window -> analyse -> ITCH vs Databento figure -> export
#   STAGE=all    train + eval (after the cross-check was reviewed)
#                train/all refuse to start unless crosscheck.csv passes: time-weighted best bid/ask
#                agreement >= 99.5% on every stock-day (FORCE_TRAIN=1 overrides)
#   STAGE=budget GPU-hour estimate from the converted data
#   STAGE=prep bash slurm/run_databento.sh 2>&1 | tee logs/databento_prep_$(date +%m%d_%H%M).log
set -uo pipefail
cd "$(dirname "$0")/.."
source slurm/env.sh
STAGE="${STAGE:-prep}"
CONFIG="${CONFIG:-configs/databento.yaml}"
JOBS_PER_GPU="${JOBS_PER_GPU:-3}"
NCPU="${SLURM_CPUS_PER_TASK:-$(nproc)}"
CPUS=$(( NCPU / 2 > 0 ? NCPU / 2 : 1 ))
GPUS="${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | paste -sd, -)}"
COMMON=(--config "$CONFIG" --runtime perlmutter)
TRAIN=()                                   # COMPILE=1: opt-in torch.compile for per-stock + pooled training
if [ "${COMPILE:-0}" = "1" ]; then TRAIN=(--set train.compile=true); fi
ALL_WINDOWS=$(python - "$CONFIG" <<'PY'
import sys
from lobpred.config import read_yaml_tree
print(" ".join(read_yaml_tree(sys.argv[1]).get("windows") or {}))
PY
)
WINDOWS="${WINDOWS:-$ALL_WINDOWS}"     # env override, e.g. WINDOWS=W3 for one shared job per window
LAST="${ALL_WINDOWS##* }"              # pooled + TSFM run in the last window only
case " $WINDOWS " in *" $LAST "*) RUN_LAST=1 ;; *) RUN_LAST=0 ;; esac
stamp() { echo "=== $(date '+%F %T') $*"; }
stamp "stage $STAGE  host $(hostname)  config $CONFIG  windows [$WINDOWS] of [$ALL_WINDOWS]  gpus [$GPUS]  cores $CPUS  git $(git rev-parse --short HEAD)"
rc=0

if [ "$STAGE" = "prep" ]; then
  stamp "convert (one process per symbol-month)"
  OMP_NUM_THREADS=1 python scripts/databento_convert.py "${COMMON[@]}" || exit 1
  stamp "windows from the trading days in the data"
  python scripts/databento_windows.py "${COMMON[@]}" || exit 1
  stamp "cross-check vs the ITCH books (2025-12-08..12-12)"
  python scripts/databento_crosscheck.py "${COMMON[@]}"; rc=$?
  python scripts/databento_budget.py "${COMMON[@]}" || true
  stamp "STOP: review results/databento/tables/crosscheck.csv (and commit configs/databento_windows.yaml if it changed)"
  exit $rc
fi

if [ "$STAGE" = "budget" ]; then
  python scripts/databento_budget.py "${COMMON[@]}"; exit $?
fi

if [ "$STAGE" = "train" ] || [ "$STAGE" = "all" ]; then
  if [ "${FORCE_TRAIN:-0}" != "1" ]; then
    python scripts/databento_crosscheck.py "${COMMON[@]}" --gate || {
      stamp "STOP: cross-check gate failed (time-weighted best bid/ask >= 99.5% on every stock-day); FORCE_TRAIN=1 overrides"; exit 1; }
  fi
  for W in $WINDOWS; do
    stamp "window $W: per-stock runs"
    python -m lobpred.train.launch "${COMMON[@]}" "${TRAIN[@]}" --window "$W" --gpus auto --jobs-per-gpu "$JOBS_PER_GPU" \
        --cpus "$CPUS" || { rc=1; echo "some $W runs failed"; }
  done
  if [ "$RUN_LAST" = "1" ]; then
  TSFM_GPU="${GPUS##*,}"; POOLED_GPUS="${GPUS%,*}"; [ "$POOLED_GPUS" = "$GPUS" ] && POOLED_GPUS="$GPUS"
  stamp "window $LAST: TSFM on GPU $TSFM_GPU (background) + pooled on [$POOLED_GPUS]"
  CUDA_VISIBLE_DEVICES="$TSFM_GPU" OMP_NUM_THREADS=8 HF_HOME="${TSFM_HF_HOME:-/pscratch/sd/n/naresh/tideforge/hf}" \
      HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      python scripts/run_tsfm.py "${COMMON[@]}" --window "$LAST" > "logs/databento_tsfm_${SLURM_JOB_ID:-local}.log" 2>&1 &
  tsfm_pid=$!
  CUDA_VISIBLE_DEVICES="$POOLED_GPUS" OMP_NUM_THREADS=8 python scripts/train_pooled.py "${COMMON[@]}" "${TRAIN[@]}" --window "$LAST" \
      --gpus auto --jobs-per-gpu 2 || { rc=1; echo "pooled stage failed"; }
  wait "$tsfm_pid" || { rc=1; echo "TSFM failed (logs/databento_tsfm_${SLURM_JOB_ID:-local}.log)"; }
  else
    stamp "pooled + TSFM skipped: $LAST not in [$WINDOWS]"
  fi
fi

if [ "$STAGE" = "eval" ] || [ "$STAGE" = "all" ]; then
  export OMP_NUM_THREADS=16
  for W in $WINDOWS; do
    stamp "evaluate $W"
    python scripts/evaluate.py "${COMMON[@]}" --window "$W" || exit 1
  done
  stamp "cross-window summary"
  # shellcheck disable=SC2086
  python scripts/cross_window.py "${COMMON[@]}" --windows $WINDOWS || exit 1
  for W in $WINDOWS; do
    stamp "analyse $W"
    python scripts/analyse.py "${COMMON[@]}" --window "$W" || exit 1
  done
  stamp "ITCH vs Databento (needs the ITCH cross-window summary: slurm/run_partA.sh)"
  python scripts/compare_studies.py "${COMMON[@]}" || rc=1
fi
stamp "done (rc=$rc); results in results/databento and $HOME/lob-results/databento"
exit $rc
