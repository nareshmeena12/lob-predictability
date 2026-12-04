#!/bin/bash
# Download the 3 ITCH days in parallel. Run on a DATA TRANSFER node inside tmux:
#   ssh dtn01.nersc.gov      # then: tmux new -s dl
#   cd $PSCRATCH/lob-predictability && bash slurm/download.sh
# Resumable: rerun after a disconnect, finished files are skipped (size check).
set -uo pipefail
: "${PSCRATCH:=/pscratch/sd/${USER:0:1}/$USER}"
LOB_ROOT="${LOB_ROOT:-$PSCRATCH/lob-predictability}"
LOB_VENV="${LOB_VENV:-$PSCRATCH/venvs/lob}"
cd "$LOB_ROOT"
mkdir -p logs
# DTNs have no module system for pytorch; the venv's python is enough if it starts,
# otherwise fall back to any python3 with pyyaml (the downloader needs only stdlib + yaml).
export PYTHONPATH="$LOB_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"   # lobpred.config needs only stdlib + yaml
PY="$LOB_VENV/bin/python"
if ! "$PY" -c "import yaml" 2>/dev/null; then
  PY=python3
  "$PY" -c "import yaml" 2>/dev/null || { echo "need pyyaml: python3 -m pip install --user pyyaml"; exit 1; }
fi
DAYS=$("$PY" - <<'PY'
import yaml
d = yaml.safe_load(open("configs/default.yaml", encoding="utf-8"))["data"]["days"]
print(" ".join(d["train"] + d["val"] + d["test"]))
PY
)
echo "days: $DAYS"
"$PY" scripts/download_itch.py --runtime perlmutter --list-only
pids=()
for day in $DAYS; do
  "$PY" scripts/download_itch.py --runtime perlmutter --days "$day" > "logs/download_$day.log" 2>&1 &
  pids+=($!)
  echo "started $day (pid $!) -> logs/download_$day.log"
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
tail -n 3 logs/download_*.log
ls -l data/raw/
[ $rc -eq 0 ] && echo "download OK" || { echo "a download FAILED: rerun this script"; exit 1; }
