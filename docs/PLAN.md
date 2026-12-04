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

## GPU budget (Phase 1, Perlmutter, full plan)

| Item | Node-hours (1 node = 4 × A100) |
|---|---|
| Build: 1 full node (`regular`, ≤ 2 h; CPU-bound): census, selection, pass 1 (6 day processes in parallel), books (pool over 120 stock-days) | ~1 |
| 60 training runs + test inference (3 per GPU, largest first) + evaluation + analysis (`train.sbatch`, ≤ 5 h) | ~2–4 |
| Smoke tests / reruns buffer (debug or interactive QOS) | ~1 |
| **Total** | **~4–6** |

Assumptions: 0.1–3 M book events per stock-day (decile 10 to decile 1). Training samples =
train-day events / 10 over 4 days (3.5 sessions) ≈ 0.35× the events of one day per epoch,
≤ 30 epochs. Measured CPU throughput in M5: 90–320 samples/s per process (GPU not yet
measured); `done.json` of every run records samples/s; update this table after M6.
Mini plan: ≤ 0.75 node-h build (or 0 if the full books exist) + ≤ 2 node-h training.

## Timeline

- 1–2 h: Perlmutter setup, downloads (DTN, 6 days in parallel), M2–M3 build job
- 2–5 h: M6 training job (M7–M8 run at its end; resubmit to resume if it times out)
- rest: inspect results, M9 report

## Phase 2 (only after M9)

- Pooled model across stocks; transfer to held-out stocks with/without fine-tuning
- Chronos-2 and Fluxion-Tide zero-shot baselines (quantiles → class probabilities), with/without book covariates
- 2019 ITCH days as out-of-period test
- 30+ stocks
