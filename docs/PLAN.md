# Plan — Phase 1

Each milestone ends with a check that must pass before the next one starts.

| # | Milestone | Where | Done when |
|---|---|---|---|
| M0 | Environment, `pyproject.toml`, download script for the 6 ITCH days, public GitHub repo | local | `scripts/download_itch.py` resumes partial downloads and verifies file sizes |
| M1 | ITCH parser + book rebuild (numba) + unit tests | local | `pytest` passes on hand-written message sequences; one stock on one day rebuilds in seconds |
| M2 | Stock selection (§3) | box or Colab CPU | `configs/stocks.yaml` with 20 stocks and the reason for each |
| M3 | Full build: 20 stocks × 6 days → Parquet + metadata + validation report | box or Colab CPU | all §2.5 checks pass; `validation.parquet` saved |
| M4 | Push to private HF dataset `nareshmeena12/lob-predictability-data` | box or Colab CPU | download in a fresh Colab session reproduces identical file hashes |
| M5 | Labels, three input builders, model, GPU-resident training loop, checkpoint/resume, Colab notebooks | local + Colab T4/L4 | 1 stock × 3 inputs × 1 epoch runs on Colab; killing and restarting the run resumes from the checkpoint; samples/s logged; label class shares ≈ 1/3 each on training days |
| M6 | All 60 training runs, in batches of ~2 h | Colab A100 | every run has a checkpoint, logs and test predictions |
| M7 | Evaluation: CE, accuracy, F1, benchmark, MCS | Colab (CPU is enough) | `metrics.parquet` and `mcs.parquet` complete for 20 × 9 × 4 |
| M8 | Analysis figures and tables (§9) | Colab or local | 5 figures/tables saved in `results/` |
| M9 | Report | — | draft with replication table vs. paper and the stock-characteristics analysis |

## GPU budget (Phase 1)

| Item | GPU-hours |
|---|---|
| 60 training runs (20 stocks × 3 inputs, ≤30 epochs, ×10 downsampling) | ~2.5 |
| Test-day inference (all events) | ~0.5 |
| Debugging / reruns buffer | ~2 |
| **Total** | **~5** |

Assumptions: ~300k book events per stock-day, ~20k training samples/s with GPU-resident data. Both are measured in M5; update this table with the measured numbers.

Debug on local CPU or a Colab T4/L4; use the Colab A100 only for M6. Throughput on Colab may differ from the estimate: re-measure in M5 and update this table.

## Timeline (working days)

- Days 1–3: M0–M4
- Days 4–5: M5
- Day 6: M6
- Days 7–8: M7–M8
- Days 9–10: M9

## Phase 2 (only after M9)

- Pooled model across stocks; transfer to held-out stocks with/without fine-tuning
- Chronos-2 and Fluxion-Tide zero-shot baselines (quantiles → class probabilities), with/without book covariates
- 2019 ITCH days as out-of-period test
- 30+ stocks
