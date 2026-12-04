# Source from every Perlmutter script:  source slurm/env.sh
# Loads NERSC's PyTorch module and the project venv (created by slurm/setup_env.sh).
: "${PSCRATCH:=/pscratch/sd/${USER:0:1}/$USER}"
export PSCRATCH
export LOB_ROOT="${LOB_ROOT:-$PSCRATCH/lob-predictability}"
export LOB_VENV="${LOB_VENV:-$PSCRATCH/venvs/lob}"
module load pytorch/2.8.0 2>/dev/null || module load pytorch
# shellcheck disable=SC1091
source "$LOB_VENV/bin/activate"
cd "$LOB_ROOT"
mkdir -p logs
export PYTHONUNBUFFERED=1
# Hugging Face cache on scratch (models from slurm/prefetch_models.sh). Inside a Slurm job
# (compute node, no internet) never try the network.
export HF_HOME="${HF_HOME:-$PSCRATCH/hf-cache}"
if [ -n "${SLURM_JOB_ID:-}" ]; then
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fi
