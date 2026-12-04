#!/bin/bash
# Download the foundation models into the HF cache on scratch. Run on a LOGIN node (compute
# nodes have no internet), after slurm/setup_env.sh:
#   bash slurm/prefetch_models.sh
# Jobs then read them offline (slurm/env.sh sets HF_HOME and, inside Slurm, HF_HUB_OFFLINE=1).
set -euo pipefail
source slurm/env.sh
CONFIG="${CONFIG:-configs/full.yaml}"
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
echo "HF_HOME=$HF_HOME"
python - "$CONFIG" <<'PY'
import sys
from huggingface_hub import snapshot_download
from lobpred.config import read_yaml_tree
tc = read_yaml_tree(sys.argv[1]).get("tsfm", {})
model_id = (tc.get("chronos2") or {}).get("model_id", "amazon/chronos-2")
path = snapshot_download(model_id)
print(f"{model_id} -> {path}")
ft = tc.get("fluxion_tide") or {}
if ft.get("checkpoint"):
    print(f"Fluxion-Tide checkpoint configured: {ft['checkpoint']} (copy it to scratch yourself)")
PY
# offline load test: the same call the jobs make
HF_HUB_OFFLINE=1 python - "$CONFIG" <<'PY'
import sys
from lobpred.config import read_yaml_tree
from lobpred.tsfm.chronos2 import Chronos2Forecaster
tc = read_yaml_tree(sys.argv[1]).get("tsfm", {})
f = Chronos2Forecaster((tc.get("chronos2") or {}).get("model_id", "amazon/chronos-2"), device="cpu")
print(f"offline load OK: {len(f.levels)} quantile levels")
PY
