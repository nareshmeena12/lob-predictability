"""B5: paper-style rolling windows over the available trading days.

Each window: a block of `block` (20) consecutive trading days, of which `n_val` (5) random days
(seeded per window) are held out for validation and the rest train; then the next `n_test` (5)
trading days are the test days (paper Sec. 4.1: 4 weeks train incl. 5 random validation days,
1 week test). The `n` window starts are spread evenly over the days (first block at the start,
last test week at the end). The last window carries the Phase 2 stages (pooled, TSFM).
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np

# NYSE/Nasdaq full-day holidays in the period (used only before the data exists)
HOLIDAYS = ("2025-11-27", "2025-12-25", "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03")


def calendar_days(first: str = "2025-11-03", last: str = "2026-04-30") -> list[str]:
    d, end, out = date.fromisoformat(first), date.fromisoformat(last), []
    while d <= end:
        if d.weekday() < 5 and d.isoformat() not in HOLIDAYS:
            out.append(d.isoformat())
        d += timedelta(days=1)
    return out


def data_days(stats, min_share: float = 0.5) -> list[str]:
    """Trading days = days with a book for at least `min_share` of the stocks."""
    n = stats["symbol"].nunique()
    c = stats.groupby("day")["symbol"].nunique()
    return sorted(c[c >= min_share * n].index)


def paper_windows(days: list[str], n: int = 5, block: int = 20, n_val: int = 5, n_test: int = 5,
                  seed: int = 0) -> dict[str, dict]:
    span = block + n_test
    if len(days) < span:
        raise ValueError(f"{len(days)} trading days < one window ({span})")
    starts = np.round(np.linspace(0, len(days) - span, n)).astype(int)
    out = {}
    for k, s in enumerate(starts, 1):
        blk = days[s:s + block]
        rng = np.random.default_rng(seed + k)
        val = sorted(rng.choice(blk, n_val, replace=False).tolist())
        out[f"W{k}"] = {"train": [d for d in blk if d not in val], "val": val,
                        "test": days[s + block:s + span], "phase2": k == n}
    return out
