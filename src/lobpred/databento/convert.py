"""B3: Databento mbp-10 (XNAS.ITCH) -> SPEC §2.3 book snapshots per stock-day.

Event clock, chosen to match our ITCH books:
* every mbp-10 record carries the top 10 levels after it. Only records that close an event
  packet (F_LAST flag) are candidates (intermediate records of a multi-record packet show
  half-applied states). A candidate is an event if its top-10 state (40 values) differs from
  the previous candidate's: trades/fills that do not change the book are not events.
  Records sharing a ts_event are collapsed onto the last one when the book is loaded
  (`preprocess_book`, same as ITCH).
* Time: ts_event (exchange timestamp = the ITCH message timestamp), UTC ns -> America/New_York
  wall clock (DST-aware) -> trading day + ns since local midnight (our `ts_ns`).
* Session 09:40-15:50 ET (12:50 on half days); trading days are the days present in the data.
* Prices: fixed 1e-9 -> ITCH units (x 10 000, int64), empty level (UNDEF_PRICE or size 0) = 0;
  sizes int32. Event fields: etype 1 add, 2 trade/fill, 3 cancel, 4 clear, 5 modify;
  eside 1 bid, -1 ask, 0 none.
* Halts: mbp-10 has no trading-status messages; a stock-day counts as halted if the session
  has a gap of >= `halt_gap_s` (default 300 s, an LULD pause) without a book event (DEVIATIONS #23).

One job per symbol-month file, streamed in chunks of records; complete days are written as
soon as a later day appears. Resumable: a month with a done marker is skipped.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Iterable, Iterator

import numpy as np
import pandas as pd

from ..build import hhmm_ns
from ..features.stats import book_stats
from ..itch.book import preprocess_book, snapshots_to_frame

F_LAST = 128
UNDEF_PRICE = np.iinfo(np.int64).max
PX_DIV = 100_000                     # 1e-9 fixed price -> 1e-4 (ITCH units)
DAY_NS = 86_400 * 10**9
L = 10
ETYPE = {b"A": 1, b"T": 2, b"F": 2, b"C": 3, b"R": 4, b"M": 5, b"N": 0}
ESIDE = {b"B": 1, b"A": -1, b"N": 0}


def utc_to_et(ts_utc_ns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """UTC ns -> (local day as datetime64[D], ns since local midnight), America/New_York."""
    loc = (pd.DatetimeIndex(np.asarray(ts_utc_ns, np.int64).view("datetime64[ns]"), tz="UTC")
           .tz_convert("America/New_York").tz_localize(None).asi8)
    day = loc // DAY_NS
    return day.astype("datetime64[D]"), loc - day * DAY_NS


def _code(a: np.ndarray, table: dict) -> np.ndarray:
    out = np.zeros(a.shape[0], np.int8)
    for k, v in table.items():
        out[a == k] = v
    return out


def book_matrix(rec: np.ndarray) -> np.ndarray:
    """(n, 40) int64 [ask_p 1..10, ask_q 1..10, bid_p 1..10, bid_q 1..10] in ITCH units."""
    out = np.empty((rec.shape[0], 4 * L), np.int64)
    for i in range(L):
        for side, po, qo in (("ask", 0, L), ("bid", 2 * L, 3 * L)):
            px = rec[f"{side}_px_{i:02d}"].astype(np.int64)
            sz = rec[f"{side}_sz_{i:02d}"].astype(np.int64)
            empty = (px == UNDEF_PRICE) | (sz == 0)
            out[:, po + i] = np.where(empty, 0, px // PX_DIV)
            out[:, qo + i] = np.where(empty, 0, sz)
    return out


def records_to_events(rec: np.ndarray, prev: np.ndarray | None) -> tuple[dict, np.ndarray | None, dict]:
    """One chunk of mbp-10 records -> events (all day) + the last candidate state (carried to
    the next chunk) + trades (ts, size) for volume."""
    last = (rec["flags"] & F_LAST) != 0
    c = rec[last]
    S = book_matrix(c)
    if S.shape[0]:
        before = np.vstack([prev[None] if prev is not None else np.full((1, 4 * L), -1, np.int64), S[:-1]])
        changed = (S != before).any(1)
        new_prev = S[-1]
    else:
        changed, new_prev = np.zeros(0, bool), prev
    e = c[changed]
    px = e["price"].astype(np.int64)
    ev = {"ts_utc": e["ts_event"].astype(np.int64), "etype": _code(e["action"], ETYPE),
          "eside": _code(e["side"], ESIDE), "eprice": np.where(px == UNDEF_PRICE, 0, px // PX_DIV),
          "eshares": e["size"].astype(np.int32), "book": S[changed]}
    t = rec["action"] == b"T"
    return ev, new_prev, {"ts_utc": rec["ts_event"][t].astype(np.int64), "size": rec["size"][t].astype(np.int64)}


def session_of(day: str, session: dict, half_days: list[str]) -> tuple[int, int]:
    end = session["half_day_end"] if day in half_days else session["end"]
    return hhmm_ns(session["start"]), hhmm_ns(end)


def day_snapshots(ev: dict, tod: np.ndarray, sess: tuple[int, int]) -> dict[str, np.ndarray]:
    keep = (tod >= sess[0]) & (tod < sess[1])
    B = ev["book"][keep]
    return {"ts_ns": tod[keep].astype(np.int64), "etype": ev["etype"][keep], "eside": ev["eside"][keep],
            "eprice": ev["eprice"][keep], "eshares": ev["eshares"][keep],
            "ask_p": B[:, 0:L], "ask_q": B[:, L:2 * L].astype(np.int32),
            "bid_p": B[:, 2 * L:3 * L], "bid_q": B[:, 3 * L:4 * L].astype(np.int32)}


def day_report(symbol: str, day: str, snap: dict, trade_tod: np.ndarray, trade_size: np.ndarray,
               sess: tuple[int, int], halt_gap_s: float) -> dict:
    ts = snap["ts_ns"]
    edges = np.concatenate([[sess[0]], ts, [sess[1]]])
    max_gap = float(np.diff(edges).max() / 1e9) if edges.size > 1 else float("inf")
    a1, b1 = snap["ask_p"][:, 0], snap["bid_p"][:, 0]
    two = (a1 > 0) & (b1 > 0)
    crossed, locked = int((two & (b1 > a1)).sum()), int((two & (b1 == a1)).sum())
    halted = bool(ts.size == 0 or max_gap >= halt_gap_s)
    in_s = (trade_tod >= sess[0]) & (trade_tod < sess[1])
    stats = {"symbol": symbol, "day": day, **book_stats(preprocess_book(snap, sess), sess),
             "volume": int(trade_size[in_s].sum()), "n_snapshots_raw": int(ts.size), "halted": halted}
    val = {"symbol": symbol, "day": day, "events_session": int(ts.size), "crossed": crossed,
           "locked": locked, "max_gap_s": max_gap, "halted": halted,
           "ok": bool(ts.size > 0 and crossed <= 0.01 * max(ts.size, 1)),
           "failed": "" if ts.size and crossed <= 0.01 * ts.size else ("empty" if not ts.size else "crossed")}
    return {"stats": stats, "validation": val}


def iter_dbn(path: Path, chunk: int = 2_000_000) -> Iterator[np.ndarray]:
    """Stream a .dbn.zst file as numpy record chunks (never the whole month in memory)."""
    import databento as db
    store = db.DBNStore.from_file(str(path))
    yield from store.to_ndarray(count=chunk)


def convert_month(job: dict, reader: Callable[[Path], Iterable[np.ndarray]] = iter_dbn) -> dict:
    """job: symbol, month, raw, books, meta, session, half_days, halt_gap_s, force."""
    sym, month = job["symbol"], job["month"]
    books, meta = Path(job["books"]), Path(job["meta"])
    done = meta / "done" / sym / f"{month}.json"
    if done.exists() and not job.get("force"):
        return json.loads(done.read_text(encoding="utf-8"))
    t0 = time.time()
    prev, n_rec = None, 0
    pending: dict[str, list] = {}            # day -> [(events, tod), ...], trades -> lists
    trades: dict[str, list] = {}
    days_written: list[str] = []

    def flush(day: str) -> None:
        parts = pending.pop(day)
        ev = {k: np.concatenate([p[0][k] for p in parts]) for k in parts[0][0]}
        tod = np.concatenate([p[1] for p in parts])
        tt = trades.pop(day, [(np.empty(0, np.int64), np.empty(0, np.int64))])
        ttod, tsz = np.concatenate([a for a, _ in tt]), np.concatenate([b for _, b in tt])
        sess = session_of(day, job["session"], job["half_days"])
        snap = day_snapshots(ev, tod, sess)
        if snap["ts_ns"].size:
            out = books / sym / f"{day}.parquet"
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(out.stem + ".tmp.parquet")
            snapshots_to_frame(snap).write_parquet(tmp, compression="zstd")
            tmp.replace(out)
        row = day_report(sym, day, snap, ttod, tsz, sess, job.get("halt_gap_s", 300))
        rp = meta / "rows" / sym / f"{day}.json"
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(row, default=float), encoding="utf-8")
        days_written.append(day)

    for rec in reader(Path(job["raw"])):
        n_rec += rec.shape[0]
        ev, prev, tr = records_to_events(rec, prev)
        dday, tod = utc_to_et(ev["ts_utc"])
        for d in np.unique(dday):
            m = dday == d
            pending.setdefault(str(d), []).append(({k: v[m] for k, v in ev.items()}, tod[m]))
        tday, ttod = utc_to_et(tr["ts_utc"])
        for d in np.unique(tday):
            m = tday == d
            trades.setdefault(str(d), []).append((ttod[m], tr["size"][m]))
        if dday.size:                         # every day before the chunk's last day is complete
            for d in sorted(k for k in pending if k < str(dday.max())):
                flush(d)
    for d in sorted(pending):
        flush(d)
    res = {"symbol": sym, "month": month, "days": days_written, "n_records": n_rec,
           "wall_s": round(time.time() - t0, 1), "records_per_s": n_rec / max(time.time() - t0, 1e-9)}
    done.parent.mkdir(parents=True, exist_ok=True)
    done.write_text(json.dumps(res), encoding="utf-8")
    return res


def aggregate(meta: Path) -> dict[str, pd.DataFrame]:
    """meta/rows/*/*.json -> stock_day_stats.parquet + validation.parquet (all converted days)."""
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(meta).glob("rows/*/*.json"))]
    st = pd.DataFrame([r["stats"] for r in rows])
    va = pd.DataFrame([r["validation"] for r in rows])
    st.to_parquet(Path(meta) / "stock_day_stats.parquet")
    va.to_parquet(Path(meta) / "validation.parquet")
    return {"stats": st, "validation": va}
