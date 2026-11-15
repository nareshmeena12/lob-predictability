# Deviations from the paper

One line each: what differs, why, and expected effect.

| # | Paper | Ours | Why |
|---|---|---|---|
| 1 | LOBSTER data, 10 stocks, Jan 2019 – Jan 2020, 11 rolling 5-week windows | Rebuilt from free Nasdaq ITCH samples, 20 stocks, 6 days (Nov–Dec 2025), one split | Data access and time |
| 2 | Rolling normalisation over the previous 5 days | Per-stock statistics from the 4 training days | Not enough prior days |
| 3 | Separate single-horizon models and seq2seq models | One model with 9 horizon heads | 9× less compute |
| 4 | Max 50 epochs, patience 10 | Max 30 epochs, patience 5 | Compute budget |
| 5 | L1, L2 and L3 representations | L2 only | Paper finds L3 adds little over L2 |
