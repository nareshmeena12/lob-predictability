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


# ------------------------------------------------------------------ time-weighted agreement
def _state_on(grid: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """Index of the book state in force at each grid time (-1 before the first state)."""
    return np.searchsorted(ts, grid, side="right") - 1


def timeline(itch: dict, dbn: dict, session: tuple[int, int]) -> dict:
    """Union of both books' event times in the session: per segment [t_k, t_k+1) the duration
    and whether best bid/ask and top-10 agree."""
    t = np.union1d(itch["ts_ns"], dbn["ts_ns"])
    t = t[(t >= session[0]) & (t < session[1])]
    dur = np.diff(np.append(t, session[1])).astype(np.float64)
    i, d = _state_on(t, itch["ts_ns"]), _state_on(t, dbn["ts_ns"])
    ok = (i >= 0) & (d >= 0)
    i, d = np.where(ok, i, 0), np.where(ok, d, 0)
    best = ok & (itch["bid_p"][i, 0] == dbn["bid_p"][d, 0]) & (itch["ask_p"][i, 0] == dbn["ask_p"][d, 0])
    top = ok.copy()
    for c in BOOK_COLS:
        top &= (itch[c][i] == dbn[c][d]).all(1)
    return {"t": t, "dur": dur, "ok": ok, "best": best, "top": top}


def time_weighted(itch: dict, dbn: dict, session: tuple[int, int]) -> dict:
    tl = timeline(itch, dbn, session)
    w = tl["dur"][tl["ok"]]
    tot = w.sum()
    if not tot:
        return {"best_agree_time": np.nan, "top10_agree_time": np.nan}
    return {"best_agree_time": float(tl["dur"][tl["best"]].sum() / tot),
            "top10_agree_time": float(tl["dur"][tl["top"]].sum() / tot)}


def mismatch_episodes(itch: dict, dbn: dict, session: tuple[int, int], raw_ts: dict | None = None,
                      what: str = "best") -> "pd.DataFrame":
    """Maximal runs of disagreement on the union timeline: start, duration, number of segments,
    and whether the episode starts at a timestamp where either raw book has several rows
    (a same-timestamp burst / multi-record packet). raw_ts: {"itch": ts, "dbn": ts} before the
    same-timestamp collapse."""
    import pandas as pd
    tl = timeline(itch, dbn, session)
    bad = tl["ok"] & ~tl[what]
    if not bad.any():
        return pd.DataFrame(columns=["start_ns", "duration_ns", "n_segments", "burst_start"])
    edges = np.diff(np.concatenate([[0], bad.astype(np.int8), [0]]))
    s, e = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    cs = np.concatenate([[0], np.cumsum(tl["dur"])])
    start = tl["t"][s]
    burst = np.zeros(s.size, bool)
    for ts in (raw_ts or {}).values():
        u, c = np.unique(ts, return_counts=True)
        burst |= np.isin(start, u[c > 1])
    return pd.DataFrame({"start_ns": start, "duration_ns": cs[e] - cs[s], "n_segments": e - s, "burst_start": burst})


def classify(ep: "pd.DataFrame", session_ns: float, short_ns: float = 1e6) -> dict:
    """Short episodes (< short_ns, default 1 ms) = event grouping / clock alignment; the rest
    = books that really differ for a while."""
    if ep.empty:
        return {"n_episodes": 0, "cause": "none"}
    d = ep["duration_ns"].to_numpy(float)
    short = d < short_ns
    out = {"n_episodes": int(len(ep)), "mismatch_share_of_session": float(d.sum() / session_ns),
           "duration_ms_p50": float(np.median(d) / 1e6), "duration_ms_p90": float(np.quantile(d, 0.9) / 1e6),
           "duration_ms_p99": float(np.quantile(d, 0.99) / 1e6), "duration_ms_max": float(d.max() / 1e6),
           "share_episodes_short": float(short.mean()), "share_time_in_short": float(d[short].sum() / d.sum()),
           "share_episodes_burst_start": float(ep["burst_start"].mean()),
           "share_time_burst_start": float(d[ep["burst_start"].to_numpy()].sum() / d.sum())}
    long_time = 1 - out["share_time_in_short"]
    out["cause"] = ("event grouping / alignment" if long_time < 0.5 else "real book difference (long episodes)")
    return out
