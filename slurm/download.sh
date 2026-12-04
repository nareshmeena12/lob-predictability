#!/bin/bash
# Download all ITCH days of the plan in parallel (full: 6 days, ~60 GB). Run on a DATA
# TRANSFER node inside tmux:
#   ssh dtn01.nersc.gov      # then: tmux new -s dl
#   cd $PSCRATCH/lob-predictability && bash slurm/download.sh
#   CONFIG=configs/mini.yaml bash slurm/download.sh     # only the 3 mini days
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
CONFIG="${CONFIG:-configs/full.yaml}"
DAYS=$("$PY" - "$CONFIG" <<'PY'
import sys
from lobpred.config import read_yaml_tree
d = read_yaml_tree(sys.argv[1])["data"]["days"]
print(" ".join(dict.fromkeys(d["train"] + d["val"] + d["test"])))
PY
)
echo "config $CONFIG, days: $DAYS"
"$PY" scripts/download_itch.py --config "$CONFIG" --runtime perlmutter --list-only
pids=()
for day in $DAYS; do
  "$PY" scripts/download_itch.py --config "$CONFIG" --runtime perlmutter --days "$day" > "logs/download_$day.log" 2>&1 &
  pids+=($!)
  echo "started $day (pid $!) -> logs/download_$day.log"
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
tail -n 3 logs/download_*.log
ls -l data/raw/
[ $rc -eq 0 ] && echo "download OK" || { echo "a download FAILED: rerun this script"; exit 1; }
