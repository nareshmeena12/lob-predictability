# VERIFY notes: paper vs. implementation

Source: Lucchese, Pakkanen & Veraart, arXiv 2211.13777 **v3** (8 Oct 2023), read from the arXiv HTML
(the PDF text was not machine-readable). Table cells come from the HTML conversion; items marked
**(PDF check)** should be confirmed against the PDF when convenient. Deviations: `DEVIATIONS.md`.

| Item | Paper (section / equation / table) | Implemented | Where |
|---|---|---|---|
| Smoothed return | Sec. 3.2.2: r = (m̄⁽ᵏ⁾ₜ₊ₕ − mₜ)/mₜ, m̄⁽ᵏ⁾ₜ₊ₕ = 1/(2k+1) Σᵢ₌₋ₖᵏ mₜ₊ₕ₊ᵢ, **k = 5** for all h | Exactly this: an **11-event window centred on t+h**, denominator mₜ. SPEC's "5-event window" was the k, not the window length. | `features/labels.py` |
| Horizons | Sec. 3.2.2: h ∈ {10, 20, 30, 50, 100, 200, 300, 500, 1000} | Same | config `labels.horizons` |
| Threshold γ | Sec. 3.2.2: γ̂ₕ = (\|Q̂ₕ(0.33)\| + Q̂ₕ(0.66))/2 on training returns; window-, horizon- and ticker-specific (Sec. 4; App. A.4.2 "based on the training data set only") | Per stock × horizon, from training-day returns only (all training events, see DEVIATIONS #8) | `labels.gamma_from_returns`, `features/dataset.py` |
| Classes | Sec. 2.2: ↓ r < −γ, = r ∈ [−γ, γ], ↑ r > γ | 0 down / 1 flat / 2 up, same inequalities | `labels.classify` |
| Event clock | Sec. 3.2: ticks per order-book event, "conditional on the updating event being in the first 10 levels"; App. A.3 item 2: same-nanosecond states collapsed onto the last | Snapshot emitted when the top-10 vector changes (M1), then **same-timestamp collapse at load time** | `itch/book.py: preprocess_book` |
| Levels, look-back | Remark 4.1: L = 10, T = 100 | Same | config |
| Intraday filter | Sec. 3: 9:30–16:00; App. A.3 item 3: "first and last 10 minutes … dropped"; item 1: crossed states removed | **Session 09:40–15:50** (half day 2025-11-28: 09:40–12:50); crossed and one-sided states dropped at load | config `data.session`, `preprocess_book` |
| Halts | App. A.3 mentions one halt inconsistency (WBA); no general filter | Halted stock-days dropped (DEVIATIONS #10) | `dataset.halted_days` |
| deepLOB normalisation | Sec. 2.3.1: "feature-wise rolling window z-score … mean and standard deviation of the first level ask volumes over the previous five days" | **Feature-wise** z-score (one mean/std per input column, 40 for deepLOB, 20 for deepOF) from training days (DEVIATIONS #2). SPEC's pooled price/size statistics were replaced by the paper's per-feature version. | `features/normalize.py` |
| deepLOB input | Table 13: (T, 4L, 1), per level (pₐ, vₐ, p_b, v_b) | Same order; prices in $ | `inputs.lob_features` |
| deepOF | Sec. 2.3.2: bOF/aOF (Kolm et al.), input (T, 2L) of (aOF⁽ˡ⁾, bOF⁽ˡ⁾); enters at the 2nd conv block | Same; first row of a day has no previous state, and windows start at row ≥ 1 | `inputs.of_features` |
| aOF third case | Printed as v_b,t for p_a,t < p_a,t−1, an evident typo **(PDF check)** | q_a(t), as in Kolm et al. and SPEC | `inputs.of_features` |
| deepVOL grid | Sec. 2.4.1: x = (s_b⁽ᵂ⁾ … s_b⁽¹⁾, s_a⁽¹⁾ … s_a⁽ᵂ⁾), j-th tick from the mid, zeros for empty ticks; App. A.3.1: W = L = 10; folded to (T, W, 2) | Bid tick j = j-th cent strictly below the mid, ask tick j = j-th cent strictly above; stored as [j−1, side]. With an even spread the mid tick is empty and belongs to neither side. With W = L every non-empty grid tick is a stored level. | `inputs.vol_features` |
| deepVOL scaling | Sec. 3.2.1: "max-scaling over the whole input array" | Each window divided by its own max (no training statistics needed) | `inputs.max_scale` |
| deepVOL first layer | Sec. 2.4.1 text: 3D conv "(2×2×1) filter, (1×1×1) stride"; Table 14: 32 (1×2×2) → (T, W−1, 32) **(PDF check: axis order)** | Conv3d kernel (1, 2, 2) over (T, W, 2) → (T, W−1); only this order gives Table 14's output shape | `models/deeplob.py: VolStem` |
| Conv blocks | Table 13: block 1 (1×2, stride 1×2) + 2 × (4×1); block 2 same; block 3 (1×L) + 2 × (4×1); 32 filters (Remark 4.1) | Same; temporal convs use Keras-style 'same' padding (1 before, 2 after) | `models/deeplob.py` |
| Inception | Table 13: 64 (1×1) → 64 (3×1); 64 (1×1) → 64 (5×1); max-pool (3×1) → 64 (1×1); concat → (T, 192) | Same (SPEC/config had 32, now 64). The deepOF column prints the pool branch conv as "4×1", likely a conversion error **(PDF check)**; we use 1×1 for all stems. | `Inception` |
| LSTM / output | Table 13: LSTM 64 → dense softmax (3) | LSTM(64) → 9 heads Linear(64→3) (DEVIATIONS #3) | `DeepLOB` |
| BN, dropout | App. A.9: batch normalisation (momentum 0.6) after every conv layer and the inception block; dropout 0.2 after inception | BN after every conv (PyTorch momentum 0.4 = Keras 0.6), dropout 0.2 after inception | `DeepLOB` |
| Activation | Not stated | LeakyReLU(0.01), as in DeepLOB (Zhang et al. 2019) | `DeepLOB` |
| Optimiser | Remark 4.1: Adam, η = 0.01, ε = 1, β = (0.9, 0.999); batch 256 | Same | `train/loop.py` |
| Epochs / patience | Remark 4.1: 50 / 10 | 30 / 5 (DEVIATIONS #4) | config |
| Loss | App. A.1.2: −1/\|I\| Σ w_c 1{yᵢ=c} log p_c, w_c = \|I_train\| / #{c} | Same per horizon (reduction = mean over samples, not over weights); 9 heads averaged | `train/loop.masked_ce` |
| Subsampling | Remark 4.1, footnote 6: training set subset by a factor of 10 | Train and validation every 10th window end; test every event | `features/dataset.py` |
| Validation split | Sec. 4: 5 random days out of the 4 weeks | 1 day (2025-12-11) (DEVIATIONS #1) | config |
| Benchmark | Remark 2.1, App. A.4.2: unconditional label distribution of **train + validation** | Class counts over all labelled train and val events (`class_count_*` in `preds_test.npz`), normalised; the same distribution is predicted for every test event (SPEC said train only) | `eval/metrics.benchmark_dist` |
| MCS | Sec. 4, App. A.2: loss = test CE; T_max statistic; α = 0.05, 0.01; bootstrap per Hansen et al. (2011) | `arch` MCS, method "max", stationary bootstrap, 1000 reps; one run gives MCS p-values for both levels. Block length is not stated in the paper: losses are aggregated into 100-event means and the block length is chosen by Politis–White, then reported (DEVIATIONS #14) | `eval/mcs.py` |
