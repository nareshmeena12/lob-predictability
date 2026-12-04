# Plan — Phase 1 (mini replication)

**Scope cut (~10 h of work left):** 10 stocks (one per activity decile) × 3 days of 2025 ITCH data
(train 2025-12-08, validation 2025-12-09, test 2025-12-10) × 3 representations = **30 runs**.
Training samples every 5th event, ≤ 15 epochs, patience 3. Compute: NERSC Perlmutter (account
m4392_g, GPU nodes, `slurm/`); the Colab/HF path stays available but optional.

Each milestone ends with a check that must pass before the next one starts.

| # | Milestone | Where | Done when |
|---|---|---|---|
| M0 | Environment, `pyproject.toml`, download script for the ITCH days, public GitHub repo | local | `scripts/download_itch.py` resumes partial downloads and verifies file sizes |
| M1 | ITCH parser + book rebuild (numba) + unit tests | local | `pytest` passes on hand-written message sequences; one stock on one day rebuilds in seconds |
| M2 | Stock selection (§3) | Perlmutter (`slurm/build.sbatch`) | `configs/stocks.yaml` with 10 stocks (one per decile) and the reason for each |
| M3 | Full build: 10 stocks × 3 days → Parquet + metadata + validation report | Perlmutter (`slurm/build.sbatch`) | all §2.5 checks pass; `validation.parquet` saved |
| M4 | (optional) Push to private HF dataset `nareshmeena12/lob-predictability-data` | Perlmutter login node | only if Colab is used; data otherwise stays on `$PSCRATCH` |
| M5 | Labels, three input builders, model, GPU-resident training loop, checkpoint/resume, Colab notebooks | local + Colab T4/L4 | 1 stock × 3 inputs × 1 epoch runs on Colab; killing and restarting the run resumes from the checkpoint; samples/s logged; label class shares ≈ 1/3 each on training days |
| M6 | All 30 training runs | Perlmutter, 1 node × 4 A100 (`slurm/train.sbatch`) | every run has a checkpoint, logs and test predictions |
| M7 | Evaluation: CE, accuracy, F1, benchmark, MCS (99%) | same job as M6 | `metrics.parquet` and `mcs.parquet` complete for 10 × 9 × 4 |
| M8 | Analysis: predictability horizon per stock, 3 figures, results table (CSV + LaTeX) | same job as M6 | saved in `results/` and copied to `$HOME/lob-results` |
| M9 | Report | — | draft with replication table vs. paper and the stock-characteristics analysis |

## GPU budget (Phase 1, Perlmutter)

| Item | Node-hours (4 × A100) |
|---|---|
| Build (shared QOS, 2 GPUs, ≤ 1.5 h; CPU-bound) | ≤ 0.75 |
| 30 training runs + test inference + evaluation, 2-3 jobs per GPU | ≤ 2 |
| Debugging / reruns buffer | ~1 |
| **Total** | **≤ 4** |

Assumptions: 0.1–3 M book events per stock-day (decile 10 to decile 1), training samples = train-day
events / 5, ≤ 15 epochs. Measured CPU throughput in M5: 90–320 samples/s per process (GPU not yet
measured); `done.json` of every run records samples/s; update this table after M6.

## Timeline (~10 hours)

- 1 h: Perlmutter setup, downloads (DTN, in parallel), M2–M3 build job
- 2–3 h: M6 training job (M7–M8 run at its end)
- rest: inspect results, M9 report

## Phase 2 (only after M9)

- Pooled model across stocks; transfer to held-out stocks with/without fine-tuning
- Chronos-2 and Fluxion-Tide zero-shot baselines (quantiles → class probabilities), with/without book covariates
- 2019 ITCH days as out-of-period test
- 30+ stocks
