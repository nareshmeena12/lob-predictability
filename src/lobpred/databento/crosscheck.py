"""B4: Databento books vs our ITCH books on the common days (2025-12-08 .. 12-12).

Both books are loaded with `load_day` (session filter, same-timestamp collapse, crossed /
one-sided states dropped), so the comparison is on the event clock the models use. Both clocks
are the Nasdaq ITCH timestamp in ET, so they are aligned directly: at every ITCH event time t
the Databento state is the last one with ts <= t.

Per stock-day: best bid/ask agreement rate, top-10 (40 values) agreement rate, event-count
ratio (Databento / ITCH), mid-price-change count ratio.
"""

from __future__ import annotations

import numpy as np

from ..features.inputs import BOOK_COLS


def _mid_changes(b: dict) -> int:
    m = b["ask_p"][:, 0] + b["bid_p"][:, 0]
    return int((np.diff(m) != 0).sum())


def compare_books(itch: dict, dbn: dict) -> dict:
    n_i, n_d = int(itch["ts_ns"].size), int(dbn["ts_ns"].size)
    out = {"n_events_itch": n_i, "n_events_dbn": n_d, "event_ratio": n_d / n_i if n_i else np.nan,
           "mid_changes_itch": _mid_changes(itch) if n_i else 0, "mid_changes_dbn": _mid_changes(dbn) if n_d else 0}
    out["mid_change_ratio"] = out["mid_changes_dbn"] / out["mid_changes_itch"] if out["mid_changes_itch"] else np.nan
    if not n_i or not n_d:
        return {**out, "best_agree": np.nan, "top10_agree": np.nan, "n_compared": 0}
    k = np.searchsorted(dbn["ts_ns"], itch["ts_ns"], side="right") - 1
    ok = k >= 0                                     # ITCH events before the first Databento state: skipped
    k = k[ok]
    best = (itch["bid_p"][ok, 0] == dbn["bid_p"][k, 0]) & (itch["ask_p"][ok, 0] == dbn["ask_p"][k, 0])
    top = np.ones(k.size, bool)
    for c in BOOK_COLS:
        top &= (itch[c][ok] == dbn[c][k]).all(1)
    return {**out, "best_agree": float(best.mean()), "top10_agree": float(top.mean()), "n_compared": int(k.size)}
