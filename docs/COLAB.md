# Colab workflow

## One-time setup
1. The code lives in the **public** GitHub repo `nareshmeena12/lob-predictability` (no token needed to clone). Data stays out of git; the processed books live in the **private** HF dataset.
2. Colab → Secrets (key icon): add `HF_TOKEN` (write access) and enable it for the notebook.
3. Create the Drive folder `MyDrive/lob-predictability/results/`.

## Every session (first cells of each notebook)
```python
from google.colab import drive, userdata
drive.mount('/content/drive')
import os
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
!git clone -q https://github.com/nareshmeena12/lob-predictability.git /content/lob-predictability || git -C /content/lob-predictability pull -q
%cd /content/lob-predictability
!pip install -q -e .
!nvidia-smi --query-gpu=name,memory.total --format=csv
!python scripts/pull_hf.py --runtime colab        # processed books -> /content/data (local disk, fast)
%load_ext autoreload
%autoreload 2                                      # picks up `git pull` changes without restarting
from lobpred.config import load_config
cfg = load_config("configs/full.yaml", runtime="colab")   # or configs/mini.yaml
```

## Notebooks (created from M5; short, importing from `lobpred`)
| Notebook | Runtime | Does |
|---|---|---|
| `00_build_data_colab.ipynb` | CPU, high-RAM | Fallback if the 48-core box is unavailable: for each day, download → `build_books.py` → `push_hf.py` → delete raw file. Peak disk ~25 GB. |
| `01_smoke.ipynb` | T4 / L4 | 1 stock × 3 inputs × 1 epoch via `lobpred.train`; kill and restart to confirm resume; prints samples/s. |
| `02_train.ipynb` | A100 | Builds the list of stock × input runs, skips finished ones, runs ~6 at a time (`lobpred.train.launch`), resumes after disconnects. |
| `03_evaluate.ipynb` | CPU or any GPU | `lobpred.eval` metrics, MCS and analysis; tables and figures saved to Drive. Extra exploratory plots are fine here. |

## M5–M6 commands
- Smoke (T4/L4): `notebooks/01_smoke.ipynb`, or `!python scripts/train.py --runtime colab --stock SYM --rep deepLOB --max-epochs 1`.
- All runs (A100): `notebooks/02_train.ipynb`, or `!python -m lobpred.train.launch --runtime colab --jobs 6`.
- Runs live in `MyDrive/lob-predictability/results/runs/train/<SYM>__<rep>/`: `last.pt` (resume), `best.pt`, `run.json`, `done.json`, `preds_test.npz`, `stdout.log`.

## Rules of thumb
- Run M6 in batches of about 2 hours and check progress on Drive between batches; a disconnect costs at most one epoch per running job.
- Keep data on `/content` (local SSD). Reading training data from Drive is slow.
- `df -h /content` at the start: process one day at a time if disk is tight.
- bf16 on A100/L4; T4 has no bf16, so the code falls back to fp16 + GradScaler automatically.
