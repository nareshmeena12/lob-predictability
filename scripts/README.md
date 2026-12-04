# Scripts (one per step; logic lives in `src/lobpred`)

| Script | Milestone | Runs on |
|---|---|---|
| `download_itch.py` | M0 | box / Colab CPU (resumable, size-checked) |
| `smoke_itch_slice.py` | M1 | local (first 30 MB of a day via HTTP Range) |
| `census.py` | M2 | box / Colab CPU (one pass over 2025-12-08, every symbol) |
| `select_stocks.py` | M2 | anywhere (reads the census, writes `data.stocks_file`: `configs/stocks_full.yaml` / `stocks_mini.yaml`) |
| `build_books.py` | M3 | box (one process per day file, then a pool over stock-days); `--pilot` for 3 stocks × 1 day |
| `push_hf.py` / `pull_hf.py` | M4 | box or Colab / GPU machine (private HF dataset + sha256 manifest) |
| `train.py` | M5–M6 | GPU (one stock × representation per call; a launcher runs ~6 at once) |
| `train_pooled.py` | Phase 2 | GPU (pooled model on 15 stocks → zero-shot / in-sample predictions → fine-tune the 5 held-out stocks) |
| `run_tsfm.py` | Phase 2 | GPU (zero-shot Chronos-2 variants, Fluxion-Tide plug-in; needs the per-stock deepLOB runs) |
| `run_oop.py` | Phase 2 (optional) | GPU (trained per-stock models on 2019-12-30 / 2020-01-30; books via `build_books.py --days ... --allow-missing`) |
| `preflight.py` | Phase 2 | GPU, ≤ 20 min (`slurm/preflight.sbatch`): every stage once on one stock with real books, PASS/FAIL table, samples/s, peak GPU memory |
| `evaluate.py` | M7 | CPU, a few minutes (metrics + 99%/95% MCS per stock × horizon → `tables/metrics.parquet`, `mcs.parquet`) |
| `analyse.py` | M8 | CPU (predictability horizons, 3 figures, `summary_by_*.{csv,tex}`; copies to `runtime.export_root`) |
| `cross_window.py` | Windows | CPU, seconds (after `evaluate.py`/`analyse.py --window W` for each window): cross-window CE improvement, share of windows with the benchmark outside the 99% MCS, fig1/fig3 per window → `results/<plan>/windows/` |
| `migrate_deeplob_abs.py` | deepLOB v2 | seconds, once: renames the absolute-price `<STOCK>__deepLOB` runs (no `input_version` in `run.json`) to `<STOCK>__deepLOB_abs`, so deepLOB v2 trains from scratch |
| `databento_stocks.py` / `databento_fetch.py` | Part B | login node: coverage check + ETHZ replacement (B1); fetch missing symbol-months with cost confirmation (B2) |
| `databento_convert.py` / `databento_windows.py` / `databento_crosscheck.py` | Part B | CPU: mbp-10 → books + stats (B3); 5 windows from the data (B5); cross-check vs ITCH, stop and review (B4) |
| `databento_budget.py` / `compare_studies.py` | Part B | GPU-hour estimate (B8); ITCH vs Databento figure (B6) |

Every script takes `--config configs/full.yaml|configs/mini.yaml` (default full), `--runtime local|box|colab|perlmutter`, `--set key=value` config overrides and a tiny mode
(`--raw DAY=slice.gz`, `--limit-messages 1e6`, `--stocks AAPL`), skips finished outputs unless
`--force`, and prints its wall time.

Order for the data build: `download_itch.py --days 2025-12-08` → `census.py` → `select_stocks.py`
→ `build_books.py --pilot --stocks A B C` (check the OHLC table and plots) → `download_itch.py` →
`build_books.py` → `push_hf.py`. The Colab fallback is `notebooks/00_build_data_colab.ipynb`.

On Perlmutter the whole sequence is in `slurm/README.md`.
