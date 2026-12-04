# Deviations from the paper

One line each: what differs, why, and expected effect.

| # | Paper | Ours | Why |
|---|---|---|---|
| 1 | LOBSTER data, 10 stocks, Jan 2019 – Jan 2020, 11 rolling 5-week windows | Rebuilt from free Nasdaq ITCH samples, 20 stocks, 6 days (Nov–Dec 2025), one split | Data access and time |
| 2 | Rolling normalisation over the previous 5 days | Per-stock statistics from the 4 training days | Not enough prior days |
| 3 | Separate single-horizon models and seq2seq models | One model with 9 horizon heads | 9× less compute |
| 4 | Max 50 epochs, patience 10 | Max 30 epochs, patience 5 | Compute budget |
| 5 | L1, L2 and L3 representations | L2 only | Paper finds L3 adds little over L2 |
| 6 | Early stopping on validation loss (single horizon) | Mean unweighted validation CE over the 9 heads | One model for 9 horizons (#3) |
| 7 | Crossed states removed (App. A.3) | Crossed **and one-sided** states removed at load time | No mid-price without both sides; rare inside the session |
| 8 | γ from the training-set returns | γ from all training-day events (training samples are every 10th) | Same population, lower estimation noise |
| 9 | Validation: 5 random days out of 4 weeks | 1 validation day (2025-12-11) | Only 6 days of data (#1) |
| 10 | No general halt filter | Stock-days with a trading halt in the session are dropped | Halts break the event clock; logged by the build |
| 11 | Not stated how labels near the day end are handled | A horizon whose smoothing window passes the day end is ignored for that sample; the sample stays if h = 10 is valid | Keeps short-horizon samples near the close |
