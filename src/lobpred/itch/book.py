"""Book rebuild on tick-indexed arrays; one 10-level snapshot per top-10 change (§2.2-2.3).

Input: one stock-day of pass-1 messages (side/price already resolved). Each side
is a dense int64 array of displayed shares per cent tick over the day's price
range. The book is rebuilt over the whole day; a snapshot is emitted when an
event falls inside the session window and the 40-value top-10 vector
(prices and sizes, both sides) differs from the previous one. This is our
"order-book clock" event (docs/SPEC.md §2.2).

Check counters (row 0 all day, row 1 inside the session), see `CHECK_NAMES`.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from numba import njit

BOOK_TYPES = np.array([ord(c) for c in "AFECXDU"], np.uint8)
ETYPE = {ord("A"): 1, ord("F"): 1, ord("E"): 2, ord("C"): 2, ord("X"): 3, ord("D"): 4,
         ord("U"): 5}
CHECK_NAMES = ("neg_level", "subpenny", "exec_not_best", "crossed", "locked", "events",
               "snapshots")
NEG, SUBPENNY, EXEC_NOT_BEST, CROSSED, LOCKED, EVENTS, SNAPS = range(7)
TICK = 100          # $0.01 in ITCH price units (x10 000)
DAY_NS = 24 * 3600 * 10**9


@njit(cache=True, inline="always")
def _apply(q, idx, d, isbid, best, nt, cnt, s):
    q[idx] += d
    if q[idx] < 0:
        cnt[0, NEG] += 1
        cnt[1, NEG] += s
        q[idx] = 0
    if isbid:
        if q[idx] > 0 and idx > best:
            best = idx
        elif q[idx] == 0 and idx == best:
            while best >= 0 and q[best] == 0:
                best -= 1
    else:
        if q[idx] > 0 and idx < best:
            best = idx
        elif q[idx] == 0 and idx == best:
            while best < nt and q[best] == 0:
                best += 1
    return best


@njit(cache=True)
def _fill(bq, aq, bb, ba, nt, L, bpx, bsz, apx, asz):
    j = 0
    i = bb
    while i >= 0 and j < L:
        if bq[i] > 0:
            bpx[j] = i
            bsz[j] = bq[i]
            j += 1
        i -= 1
    for r in range(j, L):
        bpx[r] = -1
        bsz[r] = 0
    j = 0
    i = ba
    while i < nt and j < L:
        if aq[i] > 0:
            apx[j] = i
            asz[j] = aq[i]
            j += 1
        i += 1
    for r in range(j, L):
        apx[r] = -1
        asz[r] = 0


@njit(cache=True)
def _rebuild(ts, typ, side, sh, px, opx, osh, etmap, start, end, base, nt, L,
             o_ts, o_et, o_es, o_ep, o_eq, o_ap, o_aq, o_bp, o_bq, cnt):
    bq = np.zeros(nt, np.int64)
    aq = np.zeros(nt, np.int64)
    bb = -1
    ba = nt
    bpx = np.full(L, -1, np.int64); bsz = np.zeros(L, np.int64)
    apx = np.full(L, -1, np.int64); asz = np.zeros(L, np.int64)
    pbpx = bpx.copy(); pbsz = bsz.copy(); papx = apx.copy(); pasz = asz.copy()
    k = 0
    for n in range(ts.size):
        et = etmap[typ[n]]
        if et == 0:
            continue
        s = 1 if (ts[n] >= start and ts[n] < end) else 0
        cnt[0, EVENTS] += 1
        cnt[1, EVENTS] += s
        p = px[n]
        if p % TICK != 0:
            cnt[0, SUBPENNY] += 1
            cnt[1, SUBPENNY] += s
        idx = p // TICK - base
        isbid = side[n] == 1
        if et == 2:  # execution of a resting order: must sit at its own side's best
            if (isbid and idx != bb) or ((not isbid) and idx != ba):
                cnt[0, EXEC_NOT_BEST] += 1
                cnt[1, EXEC_NOT_BEST] += s
        if et == 5:
            oidx = opx[n] // TICK - base
            if isbid:
                bb = _apply(bq, oidx, -osh[n], True, bb, nt, cnt, s)
                bb = _apply(bq, idx, sh[n], True, bb, nt, cnt, s)
            else:
                ba = _apply(aq, oidx, -osh[n], False, ba, nt, cnt, s)
                ba = _apply(aq, idx, sh[n], False, ba, nt, cnt, s)
        else:
            d = sh[n] if et == 1 else -sh[n]
            if isbid:
                bb = _apply(bq, idx, d, True, bb, nt, cnt, s)
            else:
                ba = _apply(aq, idx, d, False, ba, nt, cnt, s)
        if bb >= 0 and ba < nt:
            if bb > ba:
                cnt[0, CROSSED] += 1
                cnt[1, CROSSED] += s
            elif bb == ba:
                cnt[0, LOCKED] += 1
                cnt[1, LOCKED] += s
        _fill(bq, aq, bb, ba, nt, L, bpx, bsz, apx, asz)
        changed = False
        for r in range(L):
            if (bpx[r] != pbpx[r] or bsz[r] != pbsz[r] or apx[r] != papx[r]
                    or asz[r] != pasz[r]):
                changed = True
                break
        if not changed:
            continue
        for r in range(L):
            pbpx[r] = bpx[r]; pbsz[r] = bsz[r]; papx[r] = apx[r]; pasz[r] = asz[r]
        if s == 0:
            continue
        o_ts[k] = ts[n]; o_et[k] = et; o_es[k] = side[n]; o_ep[k] = p; o_eq[k] = sh[n]
        for r in range(L):
            o_ap[k, r] = (apx[r] + base) * TICK if apx[r] >= 0 else 0
            o_bp[k, r] = (bpx[r] + base) * TICK if bpx[r] >= 0 else 0
            o_aq[k, r] = asz[r]
            o_bq[k, r] = bsz[r]
        k += 1
    cnt[0, SNAPS] = k
    cnt[1, SNAPS] = k
    return k


def rebuild_book(msgs: dict[str, np.ndarray], session: tuple[int, int] = (0, DAY_NS),
                 levels: int = 10) -> tuple[dict[str, np.ndarray], dict[str, dict[str, int]]]:
    """Rebuild one stock-day. Returns (snapshot arrays, {"all_day"|"session": counters}).

    Snapshot arrays: ts_ns, etype, eside, eprice, eshares (1-D) and ask_p, ask_q, bid_p,
    bid_q (n x levels). Prices x10 000 (int64), empty level = 0.
    """
    typ = msgs["type"]
    book = np.isin(typ, BOOK_TYPES)
    px = msgs["price"]
    prices = np.concatenate([px[book], msgs["old_price"][book & (typ == ord("U"))]])
    if prices.size:
        base = int(prices.min()) // TICK
        nt = int(prices.max()) // TICK - base + 1
    else:
        base, nt = 0, 1
    etmap = np.zeros(256, np.int8)
    for code, e in ETYPE.items():
        etmap[code] = e
    n = int(book.sum())
    o = {"ts_ns": np.empty(n, np.int64), "etype": np.empty(n, np.int8),
         "eside": np.empty(n, np.int8), "eprice": np.empty(n, np.int64),
         "eshares": np.empty(n, np.int32)}
    for c, dt in (("ask_p", np.int64), ("ask_q", np.int32), ("bid_p", np.int64),
                  ("bid_q", np.int32)):
        o[c] = np.empty((n, levels), dt)
    cnt = np.zeros((2, len(CHECK_NAMES)), np.int64)
    k = _rebuild(msgs["ts_ns"], typ, msgs["side"], msgs["shares"], px, msgs["old_price"],
                 msgs["old_shares"], etmap, int(session[0]), int(session[1]), base, nt,
                 levels, o["ts_ns"], o["etype"], o["eside"], o["eprice"], o["eshares"],
                 o["ask_p"], o["ask_q"], o["bid_p"], o["bid_q"], cnt)
    snap = {c: v[:k] for c, v in o.items()}
    counters = {"all_day": dict(zip(CHECK_NAMES, map(int, cnt[0]))),
                "session": dict(zip(CHECK_NAMES, map(int, cnt[1]))),
                "tick_range": {"base_cents": base, "n_ticks": nt}}
    return snap, counters


def snapshots_to_frame(snap: dict[str, np.ndarray]) -> pl.DataFrame:
    """SPEC §2.3 schema: ask_p_1..L, ask_q_1..L, bid_p_1..L, bid_q_1..L as columns."""
    cols = {c: snap[c] for c in ("ts_ns", "etype", "eside", "eprice", "eshares")}
    for c in ("ask_p", "ask_q", "bid_p", "bid_q"):
        for lv in range(snap[c].shape[1]):
            cols[f"{c}_{lv + 1}"] = snap[c][:, lv]
    return pl.DataFrame(cols)


def session_ns(start: str, end: str) -> tuple[int, int]:
    """'10:00', '15:30' (ET) -> ns since midnight."""
    def f(s: str) -> int:
        h, m = map(int, s.split(":"))
        return (h * 3600 + m * 60) * 10**9
    return f(start), f(end)
