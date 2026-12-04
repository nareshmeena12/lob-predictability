#!/bin/bash
# Run ONCE on a LOGIN node (compute nodes have no internet):
#   bash slurm/setup_env.sh
# Creates $PSCRATCH/venvs/lob on top of the pytorch module and installs the package.
set -euo pipefail
: "${PSCRATCH:=/pscratch/sd/${USER:0:1}/$USER}"
LOB_ROOT="${LOB_ROOT:-$PSCRATCH/lob-predictability}"
LOB_VENV="${LOB_VENV:-$PSCRATCH/venvs/lob}"
module load pytorch/2.8.0 2>/dev/null || module load pytorch
if [ ! -d "$LOB_VENV" ]; then
  python -m venv --system-site-packages "$LOB_VENV"
fi
# shellcheck disable=SC1091
source "$LOB_VENV/bin/activate"
cd "$LOB_ROOT"
python -m pip install --upgrade pip
TORCH_BEFORE=$(python -c "import torch; print(torch.__version__)")
python -m pip install -e ".[tsfm]"   # torch comes from the module (system site packages), not pip
TORCH_AFTER=$(python -c "import torch; print(torch.__version__)")
if [ "$TORCH_BEFORE" != "$TORCH_AFTER" ]; then
  echo "ERROR: pip replaced the module's torch ($TORCH_BEFORE -> $TORCH_AFTER)"; exit 1
fi
mkdir -p logs "$HOME/lob-results"
python - <<'PY'
import importlib, sys, torch
print("python", sys.version.split()[0])
print("torch", torch.__version__, "| CUDA build", torch.version.cuda,
      "| cuda available here:", torch.cuda.is_available(), "(False on a login node is fine)")
for m in ["numpy", "numba", "polars", "pyarrow", "scipy", "arch", "huggingface_hub", "yaml", "matplotlib",
          "transformers", "chronos"]:
    mod = importlib.import_module(m)
    print(f"{m:16s}", getattr(mod, "__version__", "?"))
import lobpred
from lobpred.config import load_config
cfg = load_config(runtime="perlmutter")
print("runtime root     ", cfg["runtime"]["root"])
print("books            ", cfg["paths"]["books"])
print("runs             ", cfg["paths"]["runs"])
print("export           ", cfg["runtime"]["export_root"])
PY
echo "setup OK"
