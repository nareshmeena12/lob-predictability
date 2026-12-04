#!/bin/bash
# Queue the whole shared-QOS pipeline with one command (login node, repo root):
#   bash slurm/shared/submit_all.sh
#
#   build -> preflight -> [train shard 0/N ... N-1/N, pooled, tsfm] -> (2019) -> eval
#
# Jobs are chained with --dependency=afterok, so each starts only when the ones it needs
# succeeded; --kill-on-invalid-dep removes the rest of the chain if one fails (e.g. a
# preflight FAIL). Knobs (environment):
#   CONFIG=configs/full.yaml  NSHARDS=2  RUN_POOLED=1  RUN_TSFM=1  RUN_2019=0
#   SKIP_BUILD=0  SKIP_PREFLIGHT=0   (1 = already done; the chain starts after it)
#   JOBS_PER_GPU, MAX_DAY_PROCS, WORKERS, TRAIN_EXTRA, WINDOWS ("W2 W3") are passed through to the jobs.
# After a timeout or failure: fix/resubmit the failed job by hand, then rerun this script
# with SKIP_BUILD=1 SKIP_PREFLIGHT=1 -- finished runs and stages are skipped.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs
CONFIG="${CONFIG:-configs/full.yaml}"
NSHARDS="${NSHARDS:-2}"
RUN_POOLED="${RUN_POOLED:-1}" RUN_TSFM="${RUN_TSFM:-1}" RUN_2019="${RUN_2019:-0}"
SKIP_BUILD="${SKIP_BUILD:-0}" SKIP_PREFLIGHT="${SKIP_PREFLIGHT:-0}"
EXPORT="ALL,CONFIG=$CONFIG"
# stages switched off in the config (e.g. mini.yaml) are not submitted at all
U="${USER:-$(id -un)}"; : "${PSCRATCH:=/pscratch/sd/${U:0:1}/$U}"
LOB_VENV="${LOB_VENV:-$PSCRATCH/venvs/lob}"
# shellcheck disable=SC1091
[ -z "${VIRTUAL_ENV:-}" ] && [ -f "$LOB_VENV/bin/activate" ] && source "$LOB_VENV/bin/activate"
read -r CFG_POOLED CFG_TSFM < <(python - "$CONFIG" <<'PY' 2>/dev/null || echo "1 1"
import sys
from lobpred.config import read_yaml_tree
c = read_yaml_tree(sys.argv[1])
print(int(bool((c.get("pooled") or {}).get("enabled"))), int(bool((c.get("tsfm") or {}).get("enabled"))))
PY
)
[ "$CFG_POOLED" = "0" ] && RUN_POOLED=0
[ "$CFG_TSFM" = "0" ] && RUN_TSFM=0
SB=(sbatch --parsable --kill-on-invalid-dep=yes)

submit() {   # submit <dependency ids (space separated, may be empty)> <script> [extra exports] [sbatch args]
  local deps="$1" script="$2" extra="${3:-}"; shift 2; [ $# -gt 0 ] && shift
  local dep_arg=()
  deps="$(echo "$deps" | xargs)"
  if [ -n "$deps" ]; then dep_arg=(--dependency="afterok:${deps// /:}"); fi
  local id
  id=$("${SB[@]}" "${dep_arg[@]}" --export="$EXPORT${extra:+,$extra}" "$@" "$script")
  echo "${id%%;*}"
}

declare -A IDS
prev=""
if [ "$SKIP_BUILD" != "1" ]; then
  IDS[build]=$(submit "" slurm/shared/build.sbatch); prev="${IDS[build]}"
fi
if [ "$SKIP_PREFLIGHT" != "1" ]; then
  IDS[preflight]=$(submit "$prev" slurm/shared/preflight.sbatch); prev="${IDS[preflight]}"
fi
train_ids=""
for ((i = 0; i < NSHARDS; i++)); do
  id=$(submit "$prev" slurm/shared/train.sbatch "SHARD=$i/$NSHARDS" -J "lob-train-$i")
  IDS[train_$i]=$id; train_ids="$train_ids $id"
done
eval_deps="$train_ids"
if [ "$RUN_POOLED" = "1" ]; then
  IDS[pooled]=$(submit "$prev" slurm/shared/pooled.sbatch); eval_deps="$eval_deps ${IDS[pooled]}"
fi
if [ "$RUN_TSFM" = "1" ]; then
  IDS[tsfm]=$(submit "$prev" slurm/shared/tsfm.sbatch); eval_deps="$eval_deps ${IDS[tsfm]}"
fi
if [ "$RUN_2019" = "1" ]; then
  IDS[oop]=$(submit "$train_ids" slurm/shared/oop.sbatch); eval_deps="$eval_deps ${IDS[oop]}"
fi
IDS[eval]=$(submit "$eval_deps" slurm/shared/eval.sbatch)

echo "config $CONFIG; queued (job id <- after):"
for k in build preflight $(for ((i = 0; i < NSHARDS; i++)); do echo "train_$i"; done) pooled tsfm oop eval; do
  [ -n "${IDS[$k]:-}" ] && printf "  %-10s %s\n" "$k" "${IDS[$k]}"
done
echo "watch: sqs ; squeue --me -o '%.10i %.14j %.8T %.10M %.20E'   (last column: dependency)"
echo "logs:  logs/*_shared_<jobid>.out"
