"""Stock-day characteristics (SPEC §2.4), computed from session snapshots and messages.

- n_events: order-book-clock events in the session after the same-timestamp collapse
  (`preprocess_book`, the clock the models use)
- n_mid_changes: events where the mid-price changes; updates_per_price_change = ratio
- spread in ticks: event-weighted mean / median, time-weighted share at 1 tick
- relative tick = $0.01 / mean mid
- traded volume in the session (displayed E/C, non-displayed P)
- mean depth: level 1 = (bid_q_1 + ask_q_1) / 2; levels 1-10 = sum over both sides / 2
"""

from __future__ import annotations

import numpy as np

from ..itch.trades import trades

TICK = 100  # $0.01 in ITCH units


def stock_day_stats(snap: dict[str, np.ndarray], msgs: dict[str, np.ndarray],
                    session: tuple[int, int]) -> dict[str, float]:
    """Book characteristics (`book_stats`) + traded volume from the ITCH messages."""
    out = book_stats(snap, session)
    tts, _, tsh, hidden = trades(msgs)
    in_s = (tts >= session[0]) & (tts < session[1])
    out["volume_displayed"] = int(tsh[in_s & ~hidden].sum())
    out["volume_hidden"] = int(tsh[in_s & hidden].sum())
    out["volume"] = out["volume_displayed"] + out["volume_hidden"]
    return out


def book_stats(snap: dict[str, np.ndarray], session: tuple[int, int]) -> dict[str, float]:
    """Characteristics from the preprocessed session snapshots alone (ITCH and Databento)."""
    ts = snap["ts_ns"]
    a1, b1 = snap["ask_p"][:, 0], snap["bid_p"][:, 0]
    both = (a1 > 0) & (b1 > 0)
    n = int(ts.size)
    out: dict[str, float] = {"n_events": n, "n_two_sided": int(both.sum())}

    mid = np.where(both, (a1 + b1) / 2.0, np.nan)
    m = mid[both]
    n_mid = int((np.diff(m) != 0).sum()) if m.size > 1 else 0
    out["n_mid_changes"] = n_mid
    out["updates_per_price_change"] = n / n_mid if n_mid else np.nan

    spread = (a1 - b1)[both] / TICK
    if spread.size:
        dur = np.diff(np.append(ts, session[1]))[both].astype(np.float64)
        out.update(spread_mean_ticks=float(spread.mean()),
                   spread_median_ticks=float(np.median(spread)),
                   share_time_spread_1tick=float(dur[spread == 1].sum() / max(dur.sum(), 1)),
                   mean_mid=float(m.mean() / 1e4),
                   relative_tick=float(0.01 / (m.mean() / 1e4)))
    else:
        out.update(spread_mean_ticks=np.nan, spread_median_ticks=np.nan,
                   share_time_spread_1tick=np.nan, mean_mid=np.nan, relative_tick=np.nan)

    if n:
        bq, aq = snap["bid_q"].astype(np.int64), snap["ask_q"].astype(np.int64)
        out["depth_l1"] = float(((bq[:, 0] + aq[:, 0]) / 2).mean())
        out["depth_l1_10"] = float(((bq.sum(1) + aq.sum(1)) / 2).mean())
    else:
        out["depth_l1"] = out["depth_l1_10"] = np.nan
    return out
