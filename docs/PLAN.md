# Plan — Phase 1

**Full plan (default, `configs/full.yaml`):** 20 stocks (2 per activity decile: one low-, one
high-priced) × 6 days of 2025 ITCH data: train 2025-11-28 (half day, session 09:40–12:50),
2025-12-08, 2025-12-09, 2025-12-10; validation 2025-12-11; test 2025-12-12. 3 representations →
**60 runs**. Training samples every 10th event (as in the paper), ≤ 30 epochs, patience 5.

**Mini plan (fallback, `configs/mini.yaml`):** 10 stocks (1 per decile) × 3 days (train 2025-12-08,
val 2025-12-09, test 2025-12-10), every 5th event, ≤ 15 epochs, patience 3 → 30 runs. Use it if
the full build or training does not fit the time/budget. Books (`data/`) are shared between plans;
results go to `results/<plan>/` and `$HOME/lob-results/<plan>/`. Every script takes
`--config configs/mini.yaml`; the Slurm scripts take `CONFIG=configs/mini.yaml`.

Compute: NERSC Perlmutter (account m4392_g, GPU nodes, `slurm/`); the Colab/HF path stays
available but optional.

Each milestone ends with a check that must pass before the next one starts.

| # | Milestone | Where | Done when |
|---|---|---|---|
| M0 | Environment, `pyproject.toml`, download script for the ITCH days, public GitHub repo | local | `scripts/download_itch.py` resumes partial downloads and verifies file sizes |
| M1 | ITCH parser + book rebuild (numba) + unit tests | local | `pytest` passes on hand-written message sequences; one stock on one day rebuilds in seconds |
| M2 | Stock selection (§3) | Perlmutter (`slurm/build.sbatch`) | `configs/stocks_full.yaml` with 20 stocks (two per decile) and the reason for each (mini: `stocks_mini.yaml`, 10) |
| M3 | Full build: 20 stocks × 6 days → Parquet + metadata + validation report | Perlmutter (`slurm/build.sbatch`) | all §2.5 checks pass; `validation.parquet` saved |
| M4 | (optional) Push to private HF dataset `nareshmeena12/lob-predictability-data` | Perlmutter login node | only if Colab is used; data otherwise stays on `$PSCRATCH` |
| M5 | Labels, three input builders, model, GPU-resident training loop, checkpoint/resume, Colab notebooks | local + Colab T4/L4 | 1 stock × 3 inputs × 1 epoch runs on Colab; killing and restarting the run resumes from the checkpoint; samples/s logged; label class shares ≈ 1/3 each on training days |
| M6 | All 60 training runs (mini: 30) | Perlmutter, 1 node × 4 A100 (`slurm/train.sbatch`) | every run has a checkpoint, logs and test predictions |
| M7 | Evaluation: CE, accuracy, F1, benchmark, MCS (99%) | same job as M6 | `metrics.parquet` and `mcs.parquet` complete for 20 × 9 × 4 |
| M8 | Analysis: predictability horizon per stock, 3 figures, results table (CSV + LaTeX) | same job as M6 | saved in `results/` and copied to `$HOME/lob-results/<plan>` |
| M9 | Report | — | draft with replication table vs. paper and the stock-characteristics analysis |

## GPU budget (Perlmutter, full plan with Phase 2)

| Item | Node-hours (1 node = 4 × A100) |
|---|---|
| Build: 1 full node (`regular`, ≤ 2 h; CPU-bound): census, selection, pass 1 (6 day processes in parallel), books (pool over 120 stock-days) | ~1 |
| Preflight (`debug`, 1 GPU, ≤ 20 min; node-exclusive) | ~0.3 |
| 60 per-stock runs + test inference (3 per GPU, largest first) | ~2–4 |
| Pooled model (15 stocks, GPUs 0–2) + 5 fine-tunes, in parallel with Chronos-2 (20 stocks × 2 variants × 2,000 origins, GPU 3) | ~0.5–1 |
| Optional 2019 check: build 2 days + inference (`RUN_2019=1`) | ~0.5 |
| Evaluation + analysis | ~0.2 |
| Optional rolling windows W2 + W3 (3 + 2 training days: ~1.25× the W1 training) | ~2.5–5 |
| Reruns / debugging buffer | ~1 |
| **Total** | **~5–8** |

`train.sbatch` covers the per-stock, pooled, TSFM, 2019, evaluation and analysis stages in one 6 h job. Resubmitting resumes it.

Assumptions: 0.1–3 M book events per stock-day (decile 10 to decile 1). Training samples =
train-day events / 10 over 4 days (3.5 sessions) ≈ 0.35× the events of one day per epoch,
≤ 30 epochs. Measured CPU throughput in M5: 90–320 samples/s per process; Chronos-2 on CPU:
~0.6 s per 1,000-step forecast (GPU not yet measured). The preflight prints GPU samples/s and
peak memory: update this table after it runs.
Mini plan: ≤ 0.75 node-h build (or 0 if the full books exist) + ≤ 2 node-h training; Phase 2 off.

Alternative: the shared QOS (`slurm/shared/`, ≤ 2 GPUs per job, charged per GPU, i.e. ½ node-h per
2-GPU hour). Same stages as separate jobs queued by `bash slurm/shared/submit_all.sh`:
build (2 GPUs) → preflight (1) → [2 training shards × 2 GPUs, pooled (1), TSFM (1)] → eval (1).
About the same GPU-hours as above (the build is slower: 3 pass-1 days at once instead of 6),
usually with shorter queue waits; up to 6 GPUs run at once in the training phase.

## Timeline

- 1–2 h: Perlmutter setup, model prefetch, downloads (DTN, 6 days in parallel), M2–M3 build job
- 20 min: preflight
- 3–6 h: `train.sbatch` (per-stock → pooled ‖ TSFM → optional 2019 → M7–M8); resubmit to resume if it times out
- rest: inspect results, M9 report

## Phase 2 (implemented, switchable; off in `mini.yaml`)

| Extension | Config | Stage | Output |
|---|---|---|---|
| Pooled cross-stock model (deepOF), 15 train / 5 held-out stocks; zero-shot and ≤ 5-epoch fine-tuning; included in the MCS ('all' set) | `pooled.*` | `scripts/train_pooled.py` (`RUN_POOLED`) | `runs/pooled`, `runs/finetune`, fig4 |
| Chronos-2 zero-shot (mid; mid + covariates), Fluxion-Tide plug-in | `tsfm.*` | `scripts/run_tsfm.py` (`RUN_TSFM`) | `runs/tsfm`, `tsfm_metrics/mcs`, `summary_tsfm`, fig5 |
| 2019-12-30 / 2020-01-30 out-of-period inference | `oop.*` | `scripts/run_oop.py` (`RUN_2019`) | `runs/oop`, `oop_metrics`, `summary_oop` |
| Rolling windows W2, W3 (DEVIATIONS #19) | `windows:` in `full.yaml`, `--window` | `launch --window`, `WINDOWS="W2 W3"` in `run_all.sh` / shared jobs, `scripts/cross_window.py` | `results/full/<window>/`, `results/full/windows/` (cross_window_*, fig1/fig3 per window) |
| Preflight of all stages on one stock | — | `slurm/preflight.sbatch` | `results/<plan>/preflight/preflight.json` |

Not done: 30+ stocks.

## Part B: Databento 6-month study (DEVIATIONS #23–25)

Databento XNAS.ITCH mbp-10, 2025-11-03 to 2026-04-30, 20 stocks (`configs/stocks_databento.yaml`). The data came from free academic credits: it stays in `data/databento/` on `$PSCRATCH`, which is git-ignored and never pushed to Hugging Face. The API key comes only from `DATABENTO_API_KEY`.

| Step | Where | Script |
|---|---|---|
| B1 stock list, coverage check, ETHZ replacement | login node | `scripts/databento_stocks.py` |
| B2 fetch the missing symbol-months (only the replacement) | login node | `scripts/databento_fetch.py` |
| B3 convert mbp-10 to books + stats | GPU node CPUs | `STAGE=prep slurm/run_databento.sh` |
| B4 cross-check vs ITCH: time-weighted best bid/ask ≥ 99.5% gates `STAGE=train`; `scripts/databento_diagnose.py` for failing days | same | (in `prep`) |
| B5 windows from the data | same | `scripts/databento_windows.py` (in `prep`) |
| B6 train W1–W5, pooled + TSFM in W5, evaluate, cross-window, figures, ITCH vs Databento | GPU node | `STAGE=train`, then `STAGE=eval` |
| B8 GPU budget from the measured events/day | any | `STAGE=budget` |

## Future work (not planned)

- **Second market (crypto): dropped.** The Hugging Face dataset `Goooddy/crypto-lob-stream` was checked on 2026-12-05. It holds only Binance BTC/ETH/SOL for 2026-06 to 2026-08. Its depth diffs break their sequence every hour (about 5 continuous minutes per hour), and full snapshots are about 48 h apart, so a book cannot be resynchronised after a gap. A possible alternative is Tardis.dev, whose free first-of-month files include full L2 incremental books with snapshots, at one day per month. No crypto code exists in the repo.
