# lob-predictability

MA-654 course project (IIT Mandi). Replication and extension of:

> L. Lucchese, M. S. Pakkanen, A. E. D. Veraart (2024). *The short-term predictability of returns in order book markets: a deep learning perspective.* International Journal of Forecasting 40(4), 1587–1621.
> arXiv: https://arxiv.org/abs/2211.13777 · DOI: https://doi.org/10.1016/j.ijforecast.2024.02.001

## Question

From the current state of the limit order book, can a deep network predict whether the mid-price moves **up / stays flat / goes down** h order-book events ahead? How far ahead does this work, does the **input representation** matter, and **which stock properties** make a stock more predictable?

## Data

Free Nasdaq TotalView-ITCH 5.0 sample files (full message-level data for every Nasdaq stock):
https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/

| Split | Days |
|---|---|
| Train | 2025-11-28 (half day), 2025-12-08, 2025-12-09, 2025-12-10 |
| Validation | 2025-12-11 |
| Test | 2025-12-12 |

We rebuild 10-level order books for **20 stocks** ourselves (CPU, 48 cores), store them as Parquet and push them to a **private** Hugging Face dataset. The GPU machine only downloads the processed books.

## Phase 1 — core (this is the project)

1. ITCH parser + order book rebuild + validation checks (CPU)
2. Stock selection, book snapshots → Parquet → private HF dataset
3. Labels (paper's definition) and three input representations: **deepLOB, deepOF, deepVOL** (all from L2 / 10 levels)
4. DeepLOB-style network, one model per stock × representation, 9 horizon heads
5. Evaluation: test cross-entropy vs. the unconditional benchmark, **Model Confidence Sets**, accuracy / F1
6. Analysis: how far predictability lasts per stock vs. stock characteristics (updates-to-price-changes ratio, spread, relative tick size, activity)
7. Report

GPU budget for Phase 1: **~5 GPU-hours** on a Colab A100. Training and evaluation run on Google Colab (`docs/COLAB.md`); the data build runs on a 48-core box or a Colab CPU runtime. See `docs/PLAN.md`.

## Phase 2 — extensions (only after Phase 1 is complete)

- One pooled model across stocks + transfer to unseen stocks
- Time-series foundation models (Chronos-2, Fluxion-Tide) as baselines, with/without book covariates
- 2019 ITCH days as an out-of-period robustness test
- More stocks (30+)

## Layout

```
configs/        default.yaml (shared base), full.yaml (default plan), mini.yaml (fallback), stock lists
notebooks/      thin Colab notebooks that call scripts/ (created in M5)
docs/           SPEC.md (technical spec), PLAN.md (milestones, budget)
scripts/        entry points (download, build, push, train, evaluate, analyse)
src/lobpred/    package: itch/, features/, models/, train/, eval/
tests/          unit tests (synthetic ITCH streams, labels, features)
data/           raw ITCH, rebuilt books, metadata   (git-ignored)
results/        runs, tables, figures               (git-ignored except tables/figures)
```

## Working with Claude Code

`CLAUDE.md` holds the working rules; `docs/SPEC.md` is the source of truth for what to build. Heavy jobs (data build, training) are run by hand, not by the agent.
