# Perlmutter (NERSC) workflow

The account `m4392_g` has **GPU hours only**, so every job runs on GPU nodes (`-C gpu`), including the CPU-bound data build.
Compute nodes have **no internet**: clone, `pip install`, model downloads and ITCH downloads happen on login or DTN nodes.
Colab/Hugging Face remain supported (`docs/COLAB.md`) but are not needed here.

Two plans (`docs/PLAN.md`):

| Plan | Config | Runs | Phase 2 stages |
|---|---|---|---|
| **full** (default) | `configs/full.yaml` | 20 stocks × 6 days, 60 per-stock runs | pooled + TSFM on; 2019 check via `RUN_2019=1` |
| **mini** (fallback) | `configs/mini.yaml` | 10 stocks × 3 days, 30 runs | all off |

Every script takes `CONFIG=...`. Books are shared between the plans; results are kept apart per plan.

| What | Where |
|---|---|
| repo + data + results | `$PSCRATCH/lob-predictability` (runtime `perlmutter`) |
| venv | `$PSCRATCH/venvs/lob` (on top of `module load pytorch`, with the `[tsfm]` extra) |
| model cache | `$PSCRATCH/hf-cache` (`HF_HOME`; jobs run with `HF_HUB_OFFLINE=1`) |
| stock lists | `configs/stocks_full.yaml`, `configs/stocks_mini.yaml` (written by the build job; commit them) |
| books / meta | `data/books/<SYM>/<day>.parquet`, `data/meta/{validation,build_log,stock_day_stats}.parquet` |
| Slurm logs | `logs/{build,preflight,train}_<jobid>.out`, `logs/tsfm_<jobid>.log`, `logs/download_<day>.log` |
| runs | `results/<plan>/runs/{train,pooled,finetune,tsfm,oop}/<STOCK>__<model>/` (`stdout.log`, `done.json`, `preds_test.npz`) |
| preflight | `results/<plan>/preflight/` (`preflight.json` + its own runs/tables/figures) |
| tables / figures | `results/<plan>/{tables,figures}/`, copied to `$HOME/lob-results/<plan>/` |

`$PSCRATCH` is purged after 8 weeks without access and is not backed up. Only `$HOME/lob-results` is kept.

## Command order (full plan)

setup → prefetch models → download → build → preflight → train (per-stock) → pooled → TSFM → evaluate → analyse.
The last five steps run in one job (`train.sbatch`).

```bash
# 1. login node: clone + environment (once)
ssh perlmutter.nersc.gov
cd $PSCRATCH && git clone https://github.com/nareshmeena12/lob-predictability.git
cd lob-predictability && bash slurm/setup_env.sh

# 2. login node: foundation models into the scratch HF cache (+ offline load test)
bash slurm/prefetch_models.sh

# 3. data-transfer node: the 6 ITCH days in parallel, inside tmux (rerun to resume)
ssh dtn01.nersc.gov
tmux new -s dl
cd $PSCRATCH/lob-predictability && bash slurm/download.sh
#   with the optional 2019 check: DOWNLOAD_2019=1 bash slurm/download.sh   (+2 days)

# 4. login node: census -> 20 stocks -> 120 stock-day books (1 node, <= 2 h)
cd $PSCRATCH/lob-predictability && sbatch slurm/build.sbatch

# 5. preflight: every stage once on the smallest stock (debug QOS, 1 GPU, 20 min)
sbatch slurm/preflight.sbatch
#    read the PASS/FAIL table at the end of logs/preflight_<jobid>.out before going on

# 6. per-stock training -> pooled + TSFM -> (2019) -> evaluate -> analyse -> export (<= 6 h)
sbatch slurm/train.sbatch                     # add --export=ALL,RUN_2019=1 for the 2019 check
#    on timeout, resubmit the same command: finished work is skipped, the rest resumes
#    if the regular queue is slow, use an interactive allocation (4 h max per salloc, rerun to resume):
#    salloc -A m4392_g -C gpu -q interactive -N 1 --gpus-per-node=4 -c 128 -t 04:00:00
#    bash slurm/train_interactive.sh
```

Stage switches for `train.sbatch` and `train_interactive.sh` (pass them with `--export=ALL,...` or as environment variables):

| Variable | Default | Stage |
|---|---|---|
| `RUN_TRAIN` | 1 | 60 per-stock runs on all GPUs, 3 per GPU, largest first |
| `RUN_POOLED` | 1 | pooled model on 15 stocks → in-sample and zero-shot predictions → fine-tune 5 held-out stocks (needs `pooled.enabled`) |
| `RUN_TSFM` | 1 | Chronos-2 mid-only and with covariates, 2,000 origins per stock, on the last GPU in parallel with pooled (needs `tsfm.enabled`) |
| `RUN_2019` | 0 | 1 = build the 2019-12-30 / 2020-01-30 books for the 20 symbols, then run per-stock inference |
| `JOBS_PER_GPU`, `TRAIN_EXTRA`, `CONFIG` | 3, –, full | as before |
| `WINDOWS` | – | `"W2 W3"`: also per-stock training + evaluation on the rolling windows (`results/<plan>/<window>/`), then `scripts/cross_window.py` (`results/<plan>/windows/`). About 1.25× more training than W1 alone; resubmit to continue |

**Mini plan** (fallback). Phase 2 stages are off in `mini.yaml`, so they skip themselves:
```bash
sbatch --export=ALL,CONFIG=configs/mini.yaml slurm/build.sbatch   # near-instant if the full books exist
sbatch --export=ALL,CONFIG=configs/mini.yaml slurm/train.sbatch
```

Notes:
- `build.sbatch` keeps an existing non-empty stock list. To redo the selection, empty the list (`stocks: []`) and resubmit.
- The pooled split is fixed by rule: the 2nd stock of deciles 2/4/6/8/10 is held out. To pin explicit lists instead, set `pooled.train_stocks` / `pooled.holdout_stocks` in `configs/full.yaml` before training.
- Fluxion-Tide runs only if `tsfm.fluxion_tide.checkpoint` and `factory` are set (contract: `lobpred/tsfm/base.py`). Copy the checkpoint to scratch from a login node.
- Evaluation alone, after the runs: inside any allocation, `source slurm/env.sh && python scripts/evaluate.py --runtime perlmutter && python scripts/analyse.py --runtime perlmutter`.

## deepLOB v2 + rolling windows + analysis fixes (one command)

After the W1 results exist, `slurm/run_partA.sh` runs on any GPU node (interactive or batch). Every step is resumable, so after a timeout you rerun the same command and finished work is skipped:

1. `scripts/migrate_deeplob_abs.py` renames the absolute-price `<STOCK>__deepLOB` runs to `deepLOB_abs`.
2. TSFM for W1 runs again (model cache `TSFM_HF_HOME`, default `/pscratch/sd/n/naresh/tideforge/hf`, offline) on the last GPU, in the background: forecasts for the test and validation origins, the raw quantiles in `forecasts.npz`, and `<model>_cal` predictions.
3. W1: the 20 deepLOB v2 runs.
4. W2 and W3: all 60 + 60 per-stock runs.
5. Evaluate W1 (incl. deepLOB_abs, pooled, TSFM, 2019 if present), W2 and W3.
6. `cross_window.py`, then `analyse.py` for W1/W2/W3, then the export to `$HOME/lob-results/full/{,W2/,W3/,windows/}`.

```bash
bash slurm/run_partA.sh 2>&1 | tee logs/partA_$(date +%m%d_%H%M).log
#   steps can be switched off: RUN_TSFM=0 RUN_W1=0 RUN_WINDOWS=0 RUN_EVAL=0; WINDOWS="W2 W3"
```

## Part B: Databento 6-month study

The data must stay on Perlmutter: `data/databento/` is git-ignored, never push it to Hugging Face, and the key comes only from `DATABENTO_API_KEY`.

```bash
# login node (internet): stock list with coverage check + ETHZ replacement, then fetch the missing files
export DATABENTO_API_KEY=...             # not in any file
python scripts/databento_stocks.py --runtime perlmutter
python scripts/databento_fetch.py --runtime perlmutter     # prints cost, asks before downloading
# interactive GPU node: convert + windows + cross-check, then STOP and review crosscheck.csv
STAGE=prep bash slurm/run_databento.sh 2>&1 | tee logs/databento_prep_$(date +%m%d_%H%M).log
# after review: training (rerun in each new allocation until done), then evaluation and figures
STAGE=train bash slurm/run_databento.sh 2>&1 | tee -a logs/databento_train.log
STAGE=eval  bash slurm/run_databento.sh 2>&1 | tee -a logs/databento_eval.log
```

## Shared QOS (≤ 2 GPUs / 32 cores / 128 GB per job)

`slurm/shared/` runs the same stages as separate small jobs on `-q shared` (the full-node scripts above stay as they are).
After setup, prefetch and download, one command queues the whole chain with `afterok` dependencies:

```bash
cd $PSCRATCH/lob-predictability && bash slurm/shared/submit_all.sh          # full plan
CONFIG=configs/mini.yaml bash slurm/shared/submit_all.sh                     # mini (pooled/TSFM off -> not submitted)
```

```
build -> preflight -> [train 0/2, train 1/2, pooled, tsfm] -> (oop) -> eval
```

| Job | Script | GPUs | Slurm cpus | Time | Does |
|---|---|---|---|---|---|
| build | `build.sbatch` | 2 | 64 | 3 h | census → selection (if the list is empty) → books; `MAX_DAY_PROCS`=3 pass-1 days at once, `WORKERS`=32 |
| preflight | `preflight.sbatch` | 1 | 32 | 45 min | every stage once on one stock; FAIL stops the chain |
| train i/N | `train.sbatch` | 2 | 64 | 8 h | per-stock runs of shard `SHARD=i/N`, `JOBS_PER_GPU`=3 |
| pooled | `pooled.sbatch` | 1 | 32 | 8 h | pooled model → predictions → fine-tune held-out stocks (independent of the per-stock runs) |
| tsfm | `tsfm.sbatch` | 1 | 32 | 4 h | Chronos-2 (+ Fluxion-Tide); labels are rebuilt from the books, so no trained run is needed |
| oop | `oop.sbatch` | 2 | 64 | 3 h | only with `RUN_2019=1`; after the training shards |
| eval | `eval.sbatch` | 1 | 32 | 2 h | evaluate (main/tsfm/oop) + analyse + export |

Rolling windows: `WINDOWS="W2 W3" bash slurm/shared/submit_all.sh` makes each training shard also train its share of W2 and W3, and makes `eval` add the per-window tables and the cross-window summary. With windows, use `NSHARDS=4`, or resubmit a shard after it times out: finished runs are skipped.

Knobs (environment variables for `submit_all.sh`): `CONFIG`, `NSHARDS` (2), `RUN_POOLED`/`RUN_TSFM` (1; forced to 0 if disabled in the config), `RUN_2019` (0), `SKIP_BUILD`, `SKIP_PREFLIGHT`, plus `MAX_DAY_PROCS`, `WORKERS`, `JOBS_PER_GPU` passed through to the jobs.

**Sharding and locks.** `launch --shard i/N` splits the 3 × n_stocks runs deterministically: runs are sorted by training-set size (largest first) and greedily assigned to the least-loaded shard, so shards have about equal work and never share a run. As a second guard each running run holds `<run_dir>/run.lock` (host, pid, job id; refreshed every poll); another job skips a locked run, and a lock older than `--lock-stale-min` (10 min) is taken over.

**Resume.** If a job fails or times out, its dependants are cancelled (`--kill-on-invalid-dep=yes`). Fix the cause and rerun the chain without the finished stages, e.g. `SKIP_BUILD=1 SKIP_PREFLIGHT=1 bash slurm/shared/submit_all.sh`. Finished runs are skipped and unfinished ones resume from their last checkpoint. A single shard can also be resubmitted alone: `sbatch --export=ALL,SHARD=1/2 slurm/shared/train.sbatch`.

Logs: `logs/<stage>_shared_<jobid>.out`.

## Monitoring

```bash
sqs                                   # your queued/running jobs
squeue --me --start                   # estimated start times
sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS,ExitCode
scancel <jobid>
tail -f logs/train_<jobid>.out        # stage banners (=== ...) and launcher [start]/[done]/FAILED lines
tail -f logs/tsfm_<jobid>.log         # foundation-model stage
tail -f results/full/runs/train/<STOCK>__deepLOB/stdout.log
ssh <nid> nvidia-smi                  # node name from sqs; GPU use of a running job
```
