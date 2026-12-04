"""Trades from pass-1 messages and OHLC bars (pilot validation against public daily bars).

A trade is: E (at the resting order's price), C with printable = 'Y' (at its
execution price), P (non-displayed order, at its trade price). Q (opening /
closing cross) prices are reported separately, because the official daily
open/close are the Nasdaq crosses, not the first/last continuous trade.
"""

from __future__ import annotations

import numpy as np


def trades(msgs: dict[str, np.ndarray]) -> tuple[np.ndarray, ...]:
    """(ts_ns, price x10 000, shares, hidden) of all continuous-trading executions, in
    order; hidden = non-displayed order (P)."""
    t = msgs["type"]
    e = t == ord("E")
    c = (t == ord("C")) & (msgs["flag"] == ord("Y"))
    p = t == ord("P")
    m = e | c | p
    px = np.where(e, msgs["price"], msgs["xprice"])
    return msgs["ts_ns"][m], px[m], msgs["shares"][m], p[m]


def ohlc(msgs: dict[str, np.ndarray], start_ns: int, end_ns: int) -> dict[str, float]:
    """Open/high/low/close/volume/VWAP of trades in [start, end) plus cross prices (in $)."""
    ts, px, sh, _ = trades(msgs)
    w = (ts >= start_ns) & (ts < end_ns) & (sh > 0)
    px, sh = px[w], sh[w]
    row: dict[str, float] = {"n_trades": int(w.sum()), "volume": int(sh.sum())}
    if px.size:
        row.update(open=px[0] / 1e4, high=px.max() / 1e4, low=px.min() / 1e4,
                   close=px[-1] / 1e4, vwap=float((px * sh).sum() / sh.sum() / 1e4))
    else:
        row.update(open=np.nan, high=np.nan, low=np.nan, close=np.nan, vwap=np.nan)
    q = (msgs["type"] == ord("Q")) & (msgs["shares"] > 0)
    for code, name in ((ord("O"), "open_cross"), (ord("C"), "close_cross")):
        hit = q & (msgs["flag"] == code)
        row[name] = msgs["xprice"][hit][-1] / 1e4 if hit.any() else np.nan
        row[name + "_shares"] = int(msgs["shares"][hit].sum())
    return row
