# Technical specification — Phase 1

Reference: Lucchese, Pakkanen & Veraart (2024), arXiv 2211.13777. "VERIFY" marks details to confirm in the paper before implementing.

## 1. Data

### 1.1 Source
- Nasdaq TotalView-ITCH 5.0 sample files: https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/
- Days (check exact file names in the directory listing; the late-2025 files are named like `S120825-v50.txt.gz`, i.e. S + MMDDYY):

| Date | Role | Note |
|---|---|---|
| 2025-11-28 | train | half day, market closes 13:00 ET |
| 2025-12-08 | train | |
| 2025-12-09 | train | |
| 2025-12-10 | train | |
| 2025-12-11 | validation | |
| 2025-12-12 | test | |

Each file is ~5–13 GB compressed. Phase 2 may add the 2019 files.

### 1.2 ITCH 5.0 essentials
- File framing: each message is preceded by a 2-byte big-endian length.
- Common header: type (1 B), stock locate (2), tracking number (2), timestamp (6 B, ns since midnight ET).
- Prices: uint32 with 4 implied decimals. Order reference numbers are unique within the day.
- Message types that change the visible book:
  - `A` add order (ref, side B/S, shares, stock, price); `F` add with MPID (same plus attribution)
  - `E` order executed (ref, executed shares, match no.); `C` executed with price (adds printable flag, execution price)
  - `X` order cancel (ref, cancelled shares); `D` order delete (ref)
  - `U` order replace (original ref, new ref, shares, price) = delete original + add new on the same side
- Other useful types: `R` stock directory (locate ↔ symbol, issue classification, ETP flag), `S` system events (market open/close), `H` trading action (halts), `P` non-displayed trade (does **not** change the visible book).
- Spec PDF: search "NQTVITCHspecification.pdf" on nasdaqtrader.com.

### 1.3 Session filter
- Keep events between **10:00 and 15:30 ET** (10:00–12:30 ET on the 13:00-close half day). VERIFY the paper's exact intraday filter and use it if stated.
- Drop stock-days with a trading halt; log them.

## 2. Book rebuild (CPU, numba)

### 2.1 Pass 1 — split by stock (one process per day file)
- Stream the file, read the `R` directory messages, keep messages whose stock locate is in the selected set (§3), write compact per-stock message arrays (`.npy` or Parquet) with columns: `ts_ns, type, ref, new_ref, side, shares, price`.
- For `E`/`C`/`X`/`D`/`U`, side and price are not in the message: keep an order map `ref → (locate, side, price, shares)` across **all** stocks of the day while streaming; filter by locate after resolving. (Typed dict in numba, or a preallocated hash table.)

### 2.2 Pass 2 — rebuild per stock-day (process pool, 48 cores)
- Book representation: per side, a **tick-indexed array** of aggregated displayed shares (price in cents → index; stocks are restricted to price ≥ $5, so the tick is $0.01). Track best bid/ask; find the top 10 non-empty levels by scanning outward from the best price.
- Apply every book-changing message in order. After each message that changes **any of the top 10 levels** on either side, emit one snapshot row (= one event of the order-book clock). VERIFY against the paper's definition of the order-book clock (Sec. 3) and LOBSTER's 10-level message semantics.

### 2.3 Snapshot schema (Parquet, one file per stock-day: `data/books/{SYMBOL}/{YYYY-MM-DD}.parquet`)

| column | type | meaning |
|---|---|---|
| `ts_ns` | int64 | ns since midnight ET |
| `etype` | int8 | 1 add, 2 execute, 3 cancel (partial), 4 delete, 5 replace |
| `eside` | int8 | +1 bid, −1 ask |
| `eprice` | int64 | event price × 10 000 |
| `eshares` | int32 | event shares |
| `ask_p_1..10`, `bid_p_1..10` | int64 | level prices × 10 000; empty level = 0 |
| `ask_q_1..10`, `bid_q_1..10` | int32 | level shares; empty level = 0 |

Order flow and deepVOL are **derived** from consecutive snapshots at load time (§4), so they are not stored. Use zstd compression.

### 2.4 Metadata (`data/meta/`)
- `stocks.parquet`: symbol, locate, issue classification, mean price, per-day event counts.
- `stock_day_stats.parquet` (per stock-day): n_events, n_mid_changes, **updates-to-price-changes ratio** (n_events / n_mid_changes), mean and median spread in ticks, share of time spread = 1 tick, relative tick (0.01 / mean mid), traded volume, mean depth at levels 1 and 1–10.

### 2.5 Validation checks (build fails if any check fails)
1. Best bid < best ask on every snapshot outside crossed/locked moments the exchange allows (log the count; it should be ~0 inside 10:00–15:30).
2. Every `E`/`C` execution consumes shares that exist at that order's price; no negative level sizes ever.
3. Every `X`/`D`/`U` refers to a live order with enough shares.
4. An executed resting order (`E`/`C`) sits at the best price **on its own side** in the pre-event snapshot (a bid order executes at the best bid).
5. Number of live orders at end of day equals adds − deletes − fully executed (bookkeeping identity).
6. Visual spot check: plot best bid/ask and trade prices for 3 stocks over one hour; save the figures to `results/figures/validation/`.

Write a per-stock-day check report to `data/meta/validation.parquet`.

## 3. Stock selection

- From 2025-12-08, Nasdaq-listed **common stocks** (issue classification from `R`; exclude ETPs, ADRs optional), mean price ≥ $5, no halts in the six days.
- Rank by events per day (from a quick pass on one day). Pick **20 stocks**: 2 from each decile of events/day among the top ~1000 names, choosing within each decile to spread mean price (→ relative tick size). Save the list to `configs/stocks.yaml` and do not change it after training starts.
- The paper's own 10 tickers can be included if they are still listed — optional.

## 4. Model inputs (built on the GPU at load time)

All inputs use a look-back of **T = 100** events and **L = 10** levels. Normalisation statistics come from the **training days only**, per stock. (Paper uses rolling statistics over the previous 5 days; we do not have 5 prior days — record this in DEVIATIONS.md.)

- **deepLOB (L2):** per event `[ask_p_l, ask_q_l, bid_p_l, bid_q_l]` for l = 1..10 → T × 40. Z-score prices with price statistics and sizes with size statistics. VERIFY the paper's exact normalisation (Sec. 3 / appendix).
- **deepOF (L2):** per level, bid and ask order flow (Kolm, Turiel & Westray 2023) from consecutive snapshots:
  - bOF_l = q^b_l(t) if p^b_l(t) > p^b_l(t−1); q^b_l(t) − q^b_l(t−1) if equal; −q^b_l(t−1) if lower
  - aOF_l = −q^a_l(t−1) if p^a_l(t) > p^a_l(t−1); q^a_l(t) − q^a_l(t−1) if equal; q^a_l(t) if lower
  - → T × 20, z-scored. Enters the network at the **second** convolutional block.
- **deepVOL (L2):** volumes on the **price grid** at the first W = 10 ticks on each side of the mid (empty ticks = 0), ordered from the deepest bid to the deepest ask → T × W × 2. Max-scaled over the whole input array. First layer: 3D convolution with kernel (2,2,1), stride (1,1,1); then as deepLOB. VERIFY the exact grid alignment and layout in the paper (Sec. 3, Table 13).
  - The 10-tick grid is fully determined by the 10 non-empty levels, so it can be computed from the stored snapshots.

## 5. Labels

- Mid-price m_t = (ask_p_1 + bid_p_1) / 2.
- Horizons h ∈ {10, 20, 30, 50, 100, 200, 300, 500, 1000} events.
- Return uses a mid-price **smoothed over a 5-event window**. VERIFY the exact formula in Sec. 3.2.2 (which window, relative to t+h) and implement it exactly.
- Classes: down if r < −γ, up if r > γ, flat otherwise.
- γ per stock and horizon, from training-day returns: γ = ( |Q̂(0.33)| + Q̂(0.66) ) / 2, where Q̂ is the empirical quantile function.
- Drop events whose label window crosses the day end or the session filter.

## 6. Model

DeepLOB backbone (Zhang, Zohren & Roberts 2019, arXiv 1808.03668), as used in the paper (VERIFY layer list in the paper's Table 13):

```
input (1, 100, 40)
block 1: Conv(1×2, stride 1×2) → Conv(4×1) → Conv(4×1)   32 filters, LeakyReLU(0.01), 'same' padding in time
block 2: Conv(1×2, stride 1×2) → Conv(4×1) → Conv(4×1)
block 3: Conv(1×10)            → Conv(4×1) → Conv(4×1)
inception: [1×1 → 3×1] | [1×1 → 5×1] | [3×1 maxpool → 1×1]   concat
LSTM(64) → last step → 9 heads, each Linear(64 → 3)
```

- deepOF skips block 1 (input T × 20 enters block 2). deepVOL replaces block 1 with the 3D conv.
- **Deviation (cost):** one model with **9 horizon heads** instead of 9 single-horizon models. Loss = mean of the 9 weighted cross-entropies. Record in DEVIATIONS.md. Optional check: train single-horizon models for 2 stocks × 2 horizons and compare.

## 7. Training

- One model per **stock × representation** (20 × 3 = 60 runs), 1 seed.
- Training samples: every 10th event of the training days (downsampling ×10, as in the paper). Validation: every 10th event of the validation day. Test: **every** event of the test day.
- Adam, lr 0.01, β = (0.9, 0.999), ε = 1 (as in the paper), batch 256.
- Weighted cross-entropy: class weights from training class frequencies, per horizon.
- Max 30 epochs, early stopping on mean validation cross-entropy with patience 5. (Paper: 50 / 10 — record in DEVIATIONS.md.)
- bf16 autocast. Run ~6 jobs concurrently on one GPU.

## 8. Evaluation

- Per stock × horizon × model: test **categorical cross-entropy** (unweighted), accuracy, macro-F1.
- **Benchmark:** predicts the training-set class frequencies for every event (the paper's unpredictive benchmark).
- **Model Confidence Set** (Hansen, Lunde & Nason 2011) over {benchmark, deepLOB, deepOF, deepVOL}, per stock × horizon, on per-event loss series of the test day, at 95% and 99%. Use `arch.bootstrap.MCS` with a block bootstrap (block length chosen for autocorrelated losses; report it). VERIFY the paper's MCS settings.
- A stock is "predictable at horizon h" if the benchmark is **excluded** from the 99% MCS.
- Outputs: `results/tables/metrics.parquet` (long format), `results/tables/mcs.parquet`.

## 9. Analysis (main figures and tables)

1. Test cross-entropy improvement over benchmark vs. horizon, one line per representation (median and IQR across stocks).
2. Share of stock × horizon cases where each representation is in the 99% MCS (paper's Table 5 equivalent).
3. Per stock: **predictability horizon** = largest h with benchmark excluded from the 99% MCS.
4. Predictability horizon and CE improvement vs. stock characteristics (§2.4): scatter plots + Spearman correlations. Main hypothesis from the paper: higher updates-to-price-changes ratio → predictability lasts longer. Our addition: relative tick size and spread.
5. Table comparing our headline numbers with the paper's.

## 10. Hardware

- Data build: 48-core Linux box (≥ 64 GB RAM, ~150 GB disk), or a Colab CPU runtime processing one day at a time (download → build → upload → delete; peak disk ~25 GB).
- Training and evaluation: Google Colab, A100 for the final runs; L4/T4 are fine for debugging. Models are tiny (~60k parameters), so GPU memory is never the limit. Workflow: `docs/COLAB.md`.
