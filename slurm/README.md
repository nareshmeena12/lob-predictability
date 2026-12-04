# Perlmutter (NERSC) workflow

Account `m4392_g` has **GPU hours only**, so every job runs on GPU nodes (`-C gpu`), including the CPU-bound data build.
Compute nodes have **no internet**: clone, `pip install` and downloads happen on login or DTN nodes.
Colab/Hugging Face remain supported (`docs/COLAB.md`) but are not needed here.

| What | Where |
|---|---|
| repo + data + results | `$PSCRATCH/lob-predictability` (runtime `perlmutter`) |
| venv | `$PSCRATCH/venvs/lob` (on top of `module load pytorch`) |
| Slurm logs | `$PSCRATCH/lob-predictability/logs/{build,train}_<jobid>.out` |
| per-run training log | `results/runs/train/<STOCK>__<rep>/stdout.log` (+ `run.json`, `done.json`) |
| tables / figures | `results/tables/`, `results/figures/`, copied to `$HOME/lob-results/` |

`$PSCRATCH` is purged after 8 weeks without access and is not backed up. Only `$HOME/lob-results` is kept.

## Command order

```bash
# 1. login node: clone + environment (once)
ssh perlmutter.nersc.gov
cd $PSCRATCH && git clone https://github.com/nareshmeena12/lob-predictability.git
cd lob-predictability && bash slurm/setup_env.sh          # prints torch / CUDA / package versions

# 2. data-transfer node: download the 3 ITCH days (~10 GB each), inside tmux
ssh dtn01.nersc.gov
tmux new -s dl
cd $PSCRATCH/lob-predictability && bash slurm/download.sh  # rerun if interrupted (resumes)
# detach: Ctrl-b d ; reattach: tmux attach -t dl

# 3. login node: build books (census -> select_stocks -> build_books), ~1 h
cd $PSCRATCH/lob-predictability && sbatch slurm/build.sbatch
#    check: data/meta/validation.parquet, data/meta/build_log.parquet, configs/stocks.yaml

# 4. optional 30-min GPU smoke before the real run (1 epoch, 2 stocks)
salloc -A m4392_g -C gpu -q interactive -N 1 --gpus-per-node=4 -t 00:30:00
source slurm/env.sh
python -m lobpred.train.launch --runtime perlmutter --gpus auto --jobs-per-gpu 3 \
    --stocks <SYM1> <SYM2> --set paths.runs=results/smoke_runs --extra --max-epochs 1
exit

# 5. train 30 runs on 4 A100s, then evaluate + analyse + export
sbatch slurm/train.sbatch
#    on timeout just resubmit: done runs are skipped, partial ones resume from last.pt
```

Notes:
- `build.sbatch` keeps an existing non-empty `configs/stocks.yaml`. To redo the selection, delete it and resubmit.
- `train.sbatch` options come from environment variables. `JOBS_PER_GPU=2 sbatch slurm/train.sbatch` runs 2 jobs per GPU, and `TRAIN_EXTRA="--max-epochs 1"` passes extra flags through to `scripts/train.py`.
- Evaluation alone, after training has finished: `salloc ... -q interactive`, then `source slurm/env.sh && python scripts/evaluate.py --runtime perlmutter && python scripts/analyse.py --runtime perlmutter`.

## Monitoring

```bash
sqs                                   # your queued/running jobs
squeue --me --start                   # estimated start times
sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS,ExitCode
scancel <jobid>
tail -f logs/train_<jobid>.out        # launcher progress ([start]/[done]/FAILED lines)
tail -f results/runs/train/<STOCK>__deepLOB/stdout.log
ssh <nid> nvidia-smi                  # node name from sqs; GPU utilisation of a running job
```
