# Perlmutter (NERSC) workflow

The account `m4392_g` has **GPU hours only**, so every job runs on GPU nodes (`-C gpu`), including the CPU-bound data build.
Compute nodes have **no internet**: clone, `pip install` and downloads happen on login or DTN nodes.
Colab/Hugging Face remain supported (`docs/COLAB.md`) but are not needed here.

Two plans (`docs/PLAN.md`):

| Plan | Config | Runs |
|---|---|---|
| **full** (default) | `configs/full.yaml` | 20 stocks × 6 days, 60 runs |
| **mini** (fallback) | `configs/mini.yaml` | 10 stocks × 3 days, 30 runs |

Every script takes `CONFIG=...`. Books are shared between the plans; results are kept apart per plan.

| What | Where |
|---|---|
| repo + data + results | `$PSCRATCH/lob-predictability` (runtime `perlmutter`) |
| venv | `$PSCRATCH/venvs/lob` (on top of `module load pytorch`) |
| stock lists | `configs/stocks_full.yaml`, `configs/stocks_mini.yaml` (written by the build job; commit them) |
| books / meta | `data/books/<SYM>/<day>.parquet`, `data/meta/{validation,build_log,stock_day_stats}.parquet` |
| Slurm logs | `logs/{build,train}_<jobid>.out`, `logs/train_interactive_*.out`, `logs/download_<day>.log` |
| per-run training log | `results/<plan>/runs/train/<STOCK>__<rep>/stdout.log` (+ `run.json`, `done.json`) |
| tables / figures | `results/<plan>/{tables,figures}/`, copied to `$HOME/lob-results/<plan>/` |

`$PSCRATCH` is purged after 8 weeks without access and is not backed up. Only `$HOME/lob-results` is kept.

## Command order (full plan)

```bash
# 1. login node: clone + environment (once)
ssh perlmutter.nersc.gov
cd $PSCRATCH && git clone https://github.com/nareshmeena12/lob-predictability.git
cd lob-predictability && bash slurm/setup_env.sh

# 2. data-transfer node: download the 6 ITCH days in parallel (~60 GB), inside tmux
ssh dtn01.nersc.gov
tmux new -s dl
cd $PSCRATCH/lob-predictability && bash slurm/download.sh     # rerun if interrupted (resumes)

# 3. login node: census -> select 20 stocks -> books for 20 x 6 stock-days (1 node, <= 2 h)
cd $PSCRATCH/lob-predictability && sbatch slurm/build.sbatch

# 4. optional 30-min GPU smoke run (1 epoch, 2 stocks, separate results folder)
salloc -A m4392_g -C gpu -q interactive -N 1 --gpus-per-node=4 -c 128 -t 00:30:00
source slurm/env.sh
python -m lobpred.train.launch --runtime perlmutter --gpus auto --jobs-per-gpu 3 \
    --stocks <SYM1> <SYM2> --set paths.runs=results/smoke/runs --extra --max-epochs 1
exit

# 5. 60 runs on 4 A100s (3 per GPU, largest first) -> evaluate -> analyse -> export (<= 5 h)
sbatch slurm/train.sbatch            # on timeout, resubmit: done runs skipped, others resume
#    if the regular queue is slow, use an interactive allocation instead (4 h max, rerun to resume):
#    salloc -A m4392_g -C gpu -q interactive -N 1 --gpus-per-node=4 -c 128 -t 04:00:00
#    bash slurm/train_interactive.sh
```

**Mini plan** (fallback). It needs only 3 of the 6 days, and its 10 stocks are a subset of the full 20:
```bash
CONFIG=configs/mini.yaml bash slurm/download.sh                  # skip if the full download ran
sbatch --export=ALL,CONFIG=configs/mini.yaml slurm/build.sbatch  # near-instant if the full books exist
sbatch --export=ALL,CONFIG=configs/mini.yaml slurm/train.sbatch
```

Notes:
- `build.sbatch` keeps an existing non-empty stock list. To redo the selection, empty the list (`stocks: []`) and resubmit.
- The build prints the peak RSS of every pass-1 (day) and pass-2 (stock-day) process, plus a summary line. All values are kept in `data/meta/build_log.parquet` and in the build's `run.json`.
- `JOBS_PER_GPU=2 sbatch slurm/train.sbatch` changes the number of runs per GPU. `TRAIN_EXTRA="--max-epochs 1"` passes flags through to every `scripts/train.py` call.
- Evaluation alone, after training: inside any allocation, `source slurm/env.sh && python scripts/evaluate.py --runtime perlmutter && python scripts/analyse.py --runtime perlmutter`.

## Monitoring

```bash
sqs                                   # your queued/running jobs
squeue --me --start                   # estimated start times
sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS,ExitCode
scancel <jobid>
tail -f logs/train_<jobid>.out        # launcher progress ([start]/[done]/FAILED lines)
tail -f results/full/runs/train/<STOCK>__deepLOB/stdout.log
ssh <nid> nvidia-smi                  # node name from sqs; GPU use of a running job
```
