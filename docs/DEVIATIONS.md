# Deviations from the paper

One line each: what differs, why, and expected effect.

| # | Paper | Ours | Why |
|---|---|---|---|
| 1 | LOBSTER data, 10 stocks, Jan 2019 – Jan 2020, 11 rolling 5-week windows | Rebuilt from free Nasdaq ITCH samples, one split. **Full plan:** 20 stocks (2 per activity decile), 6 days of 2025 data (train 2025-11-28, 12-08, 12-09, 12-10; val 12-11; test 12-12). **Mini fallback:** 10 stocks × 3 days (train 12-08, val 12-09, test 12-10) | Data access and time budget. One test day per stock, so results are much noisier than the paper's 11 windows |
| 2 | Rolling normalisation over the previous 5 days | Per-stock statistics from the training days (4 in the full plan, 1 in the mini plan) | Not enough prior days for a rolling window |
| 3 | Separate single-horizon models and seq2seq models | One model with 9 horizon heads | 9× less compute |
| 4 | Max 50 epochs, patience 10 | Full: max 30, patience 5. Mini: max 15, patience 3 | Time budget |
| 5 | L1, L2 and L3 representations | L2 only | Paper finds L3 adds little over L2 |
| 6 | Early stopping on validation loss (single horizon) | Mean unweighted validation CE over the 9 heads | One model for 9 horizons (#3) |
| 7 | Crossed states removed (App. A.3) | Crossed **and one-sided** states removed at load time | No mid-price without both sides; rare inside the session |
| 8 | γ from the training-set returns | γ from all training-day events (training samples are every 5th) | Same population, lower estimation noise |
| 9 | Validation: 5 random days out of 4 weeks | 1 validation day (full: 2025-12-11, mini: 2025-12-09) | Only 6 (3) days of data (#1) |
| 10 | No general halt filter | Stock-days with a trading halt in the session are dropped | Halts break the event clock; logged by the build |
| 11 | Not stated how labels near the day end are handled | A horizon whose smoothing window passes the day end is ignored for that sample; the sample stays if h = 10 is valid | Keeps short-horizon samples near the close |
| 12 | Training samples every 10th event | Full: every 10th event, as in the paper. Mini: every 5th | The mini plan has one training day, so it recovers half the sample size |
| 13 | 115-ticker universe, 10 tickers spread over liquidity quantiles (App. A.8) | Nasdaq-listed common stocks from the top 1000 by regular-hours book messages on 2025-12-08. Full: 20 stocks, 2 per decile (nearest the 0.25 and 0.75 log-price quantiles). Mini: 10, the first of each decile's pair (low and high price alternate), so mini ⊂ full | Same idea (spread in activity), plus spread in relative tick size |
| 14 | MCS on the per-event loss series; block length and replications not stated | Per-event test CE averaged over non-overlapping blocks of 100 events, then a stationary-bootstrap MCS (T_max, 1000 reps). Block length = Politis–White optimal length of the loss differentials vs. the benchmark (reported in `mcs.parquet` and `evaluate.json`) | Keeps the ~300k-event bootstrap tractable. Block means preserve the mean loss, and each bootstrap block spans ≥ 100 events |
| 15 | Training days are regular sessions | Full plan trains on the half day 2025-11-28 (close 13:00), session 09:40–12:50 by the same first/last-10-minutes rule | One more training day. The shorter session is handled per day (labels never cross the day end) |
| 16 | Phase 2 pooled model (SPEC: one model across stocks) | deepOF by default. 15 training stocks, 5 held out (the 2nd stock of deciles 2/4/6/8/10). Balanced per-stock sampling, with each stock's own z-score, γ and class weights. Held-out zero-shot uses the held-out stock's training-day normalisation and γ. Fine-tuning: ≤ 5 epochs at lr 0.001 on its training days. The MCS is computed twice: 'core' (benchmark + per-stock reps, defines the predictability horizon) and 'all' (adds pooled / zero-shot / fine-tuned) | Keeps the Phase 1 predictability definition unchanged while adding the pooled comparison. Zero-shot still needs per-stock input scaling and γ for the labels; both come from the held-out stock's training days, with no weight updates |
