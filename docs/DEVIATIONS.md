# Deviations from the paper

One line each: what differs, why, and expected effect.

| # | Paper | Ours | Why |
|---|---|---|---|
| 1 | LOBSTER data, 10 stocks, Jan 2019 – Jan 2020, 11 rolling 5-week windows | **Mini replication:** rebuilt from free Nasdaq ITCH samples, 10 stocks (one per activity decile), 3 days of 2025 data, one split (train 2025-12-08, val 2025-12-09, test 2025-12-10) | Data access and a ~10-hour budget; results are one test day per stock, so much noisier than the paper's 11 windows |
| 2 | Rolling normalisation over the previous 5 days | Per-stock statistics from the single training day | Not enough prior days |
| 3 | Separate single-horizon models and seq2seq models | One model with 9 horizon heads | 9× less compute |
| 4 | Max 50 epochs, patience 10 | Max 15 epochs, patience 3 | Time budget |
| 5 | L1, L2 and L3 representations | L2 only | Paper finds L3 adds little over L2 |
| 6 | Early stopping on validation loss (single horizon) | Mean unweighted validation CE over the 9 heads | One model for 9 horizons (#3) |
| 7 | Crossed states removed (App. A.3) | Crossed **and one-sided** states removed at load time | No mid-price without both sides; rare inside the session |
| 8 | γ from the training-set returns | γ from all training-day events (training samples are every 5th) | Same population, lower estimation noise |
| 9 | Validation: 5 random days out of 4 weeks | 1 validation day (2025-12-09) | 3 days of data (#1) |
| 10 | No general halt filter | Stock-days with a trading halt in the session are dropped | Halts break the event clock; logged by the build |
| 11 | Not stated how labels near the day end are handled | A horizon whose smoothing window passes the day end is ignored for that sample; the sample stays if h = 10 is valid | Keeps short-horizon samples near the close |
| 12 | Training samples every 10th event | Every 5th event | Only one training day; recovers half the sample size lost by #1 |
| 13 | 115-ticker universe, 10 tickers spread over liquidity quantiles (App. A.8) | 10 Nasdaq-listed common stocks, one per decile of the top 1000 by regular-hours book messages on 2025-12-08, alternating low/high price | Same idea (spread in activity), plus spread in relative tick size |
| 14 | MCS on the per-event loss series; block length and replications not stated | Per-event test CE averaged over non-overlapping blocks of 100 events, then a stationary-bootstrap MCS (T_max, 1000 reps). Block length = Politis–White optimal length of the loss differentials vs. the benchmark (reported in `mcs.parquet` and `evaluate.json`) | Keeps the ~300k-event bootstrap tractable. Block means preserve the mean loss, and each bootstrap block spans ≥ 100 events |
