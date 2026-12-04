"""Book preprocessing and the three model inputs (SPEC §4; paper Sec. 2.3-2.4, 3.2, App. A.3).

Preprocessing of one stock-day (numpy, before anything reaches the GPU):
  * keep the session window (paper: 09:30-16:00 minus the first/last 10 minutes);
  * collapse states sharing a nanosecond timestamp onto the last one (App. A.3 item 2);
  * drop crossed states (App. A.3 item 1) and one-sided states (no mid-price).

Inputs per event (torch, any device):
  deepLOB  (n, 40)    [ask_p, ask_q, bid_p, bid_q] for levels 1..10, prices relative to the
                      current mid in ticks ((p - mid) / tick; 0 for an empty level), v2
  deepLOB_abs (n, 40) the same with absolute prices in $ (v1, the paper's input; DEVIATIONS #21)
  deepOF   (n, 20)    [aOF_l, bOF_l] for l = 1..10 (Kolm et al. / paper Sec. 2.3.2)
  deepVOL  (n, W, 2)  volume at the j-th price tick strictly below (bid, [:, j-1, 0]) and
                      above (ask, [:, j-1, 1]) the mid, j = 1..W, zero for empty ticks
Windows are gathered by index arithmetic: rows[t - T + 1 .. t] for a window ending at t.
"""

from __future__ import annotations

import numpy as np
import torch

from ..itch.book import preprocess_book  # noqa: F401  (numpy-only, shared with the build)

BOOK_COLS = ("ask_p", "ask_q", "bid_p", "bid_q")
CENTS = 100  # ITCH price units (x10 000) per cent


def book_arrays(df, levels: int = 10) -> dict[str, np.ndarray]:
    """Polars snapshot frame (SPEC §2.3) -> dict of (n, L) int64 arrays + ts_ns."""
    out = {"ts_ns": df["ts_ns"].to_numpy().astype(np.int64)}
    for c in BOOK_COLS:
        out[c] = np.stack([df[f"{c}_{lv}"].to_numpy() for lv in range(1, levels + 1)],
                          axis=1).astype(np.int64)
    return out


def mid_price(book: dict[str, np.ndarray]) -> np.ndarray:
    """Mid in $ (float64)."""
    return (book["ask_p"][:, 0] + book["bid_p"][:, 0]) / 2e4


def lob_price_columns(n_cols: int) -> list[int]:
    """Price columns (ask_p, bid_p of every level) of the (n, 4L) deepLOB input."""
    return [i for i in range(n_cols) if i % 4 in (0, 2)]


def lob_features(book: dict[str, np.ndarray], relative: bool = True, tick: int = CENTS) -> torch.Tensor:
    """(n, 4L) float32: per level [ask_p, ask_q, bid_p, bid_q].

    relative=True (deepLOB v2): prices as (p - mid) / tick, i.e. ticks from the current mid
    (ask levels >= +0.5, bid levels <= -0.5); empty levels (price 0) are 0. This removes the
    day-to-day price level, which a z-score fitted on the training days cannot.
    relative=False (deepLOB_abs): prices in $."""
    ap, aq, bp, bq = (torch.as_tensor(book[c]).double() for c in BOOK_COLS)
    if relative:
        mid = (ap[:, :1] + bp[:, :1]) / 2
        rel = lambda p: torch.where(p > 0, (p - mid) / tick, torch.zeros_like(p))
        pa, pb = rel(ap), rel(bp)
    else:
        pa, pb = ap / 1e4, bp / 1e4
    x = torch.stack([pa, aq, pb, bq], dim=2)                   # (n, L, 4)
    return x.reshape(x.shape[0], -1).float()


def of_features(book: dict[str, np.ndarray]) -> torch.Tensor:
    """(n, 2L) float32 order flow [aOF_l, bOF_l]; row 0 (no previous state) is 0.

    bOF = q_b(t) if p_b(t) > p_b(t-1); q_b(t) - q_b(t-1) if equal; -q_b(t-1) if lower
    aOF = -q_a(t-1) if p_a(t) > p_a(t-1); q_a(t) - q_a(t-1) if equal; q_a(t) if lower
    """
    ap, aq, bp, bq = (torch.as_tensor(book[c]).double() for c in BOOK_COLS)
    def prev(x):
        return torch.cat([x[:1], x[:-1]])
    bof = torch.where(bp > prev(bp), bq, torch.where(bp == prev(bp), bq - prev(bq), -prev(bq)))
    aof = torch.where(ap > prev(ap), -prev(aq), torch.where(ap == prev(ap), aq - prev(aq), aq))
    x = torch.stack([aof, bof], dim=2).reshape(ap.shape[0], -1)
    x[0] = 0
    return x.float()


def vol_features(book: dict[str, np.ndarray], w: int = 10) -> torch.Tensor:
    """(n, W, 2) float32 volumes on the price grid around the mid (paper Sec. 2.4.1).

    Bid tick j is the j-th cent strictly below the mid, ask tick j the j-th cent strictly
    above it. With W = L = 10 every non-empty tick in the grid is one of the stored top-10
    levels (10 ticks hold at most 10 levels), so the snapshots determine the grid exactly.
    """
    ap, aq, bp, bq = (torch.as_tensor(book[c]) for c in BOOK_COLS)
    a_c, b_c = ap // CENTS, bp // CENTS                        # cents (0 = empty level)
    s = a_c[:, :1] + b_c[:, :1]                                # 2 x mid in cents
    bid1 = (s + 1) // 2 - 1                                    # largest cent < mid
    ask1 = s // 2 + 1                                          # smallest cent > mid
    jb, ja = bid1 - b_c, a_c - ask1                            # 0-based tick index
    over = torch.full_like(jb, w)
    jb = torch.where((bp > 0) & (jb >= 0) & (jb < w), jb, over)
    ja = torch.where((ap > 0) & (ja >= 0) & (ja < w), ja, over)
    n = ap.shape[0]
    out = torch.zeros(n, w + 1, 2, dtype=torch.float32)        # column w = overflow bin
    out[:, :, 0].scatter_add_(1, jb, bq.float())
    out[:, :, 1].scatter_add_(1, ja, aq.float())
    return out[:, :w].contiguous()


def window_offsets(lookback: int, device=None) -> torch.Tensor:
    return torch.arange(-lookback + 1, 1, device=device)


def gather_windows(x: torch.Tensor, ends: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """(B, T, ...) windows of x ending at rows `ends` (no copy of the full array)."""
    return x[ends[:, None] + offsets[None, :]]


def max_scale(win: torch.Tensor) -> torch.Tensor:
    """deepVOL: divide each window by its own maximum (paper Sec. 3.2.1)."""
    m = win.flatten(1).amax(dim=1).clamp_min(1.0)
    return win / m.view(-1, *([1] * (win.dim() - 1)))
