"""Data build (M2-M3): census, pass 1 per day file, rebuild per stock-day, aggregation.

Layout under one root (`data/` for the real build, `data/pilot/` for --pilot):
  msgs/{SYM}/{day}.npz          pass-1 messages (intermediate)
  msgs/_meta/{day}.json         pass-1 log + order bookkeeping per symbol
  books/{SYM}/{day}.parquet     SPEC §2.3 snapshots
  meta/rows/{SYM}_{day}.json    per stock-day stats + validation + log (resume unit)
  meta/census_{day}.parquet     census of every symbol (M2)
  meta/{stock_day_stats,validation,build_log,stocks}.parquet   aggregated

Every step skips outputs that already exist unless force=True. Workers are
module-level functions taking one picklable job dict so they run in a spawn pool
(one process per task -> per-task peak memory).
"""

from __future__ import annotations

import multiprocessing as mp
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Callable

import numpy as np
import polars as pl

from .features.stats import stock_day_stats
from .itch.book import preprocess_book, rebuild_book, snapshots_to_frame
from .itch.parser import load_msgs, run_pass1, save_msgs
from .itch.trades import ohlc, trades
from .itch.validate import plot_spot_check, validate
from .runlog import git_hash, peak_rss_mb, read_json, write_json


# ------------------------------------------------------------------ days & paths
def itch_filename(day: str) -> str:
    """'2025-12-08' -> 'S120825-v50.txt.gz' (Nasdaq naming; confirmed from the listing)."""
    return "S" + date.fromisoformat(day).strftime("%m%d%y") + "-v50.txt.gz"


def itch_archive_filename(day: str) -> str:
    """'2019-12-30' -> '12302019.NASDAQ_ITCH50.gz' (naming of the 2018-2020 sample files)."""
    return date.fromisoformat(day).strftime("%m%d%Y") + ".NASDAQ_ITCH50.gz"


def raw_path(raw_dir: Path, day: str) -> Path:
    """The day's raw file under raw_dir in either naming (current name if neither exists)."""
    for name in (itch_filename(day), itch_archive_filename(day)):
        if (Path(raw_dir) / name).exists():
            return Path(raw_dir) / name
    return Path(raw_dir) / itch_filename(day)


def hhmm_ns(s: str) -> int:
    h, m = map(int, s.split(":"))
    return (h * 3600 + m * 60) * 10**9


def _window(w: dict, day: str, half_days: list[str]) -> tuple[int, int]:
    end = w["half_day_end"] if day in half_days else w["end"]
    return hhmm_ns(w["start"]), hhmm_ns(end)


def session_window(cfg: dict, day: str) -> tuple[int, int]:
    """Model session (SPEC §1.3), ns since midnight ET; shorter on half days."""
    return _window(cfg["data"]["session"], day, cfg["data"]["half_days"])


def rth_window(cfg: dict, day: str) -> tuple[int, int]:
    """Regular trading hours for census trades / OHLC."""
    return _window(cfg["data"]["rth"], day, cfg["data"]["half_days"])


def all_days(cfg: dict) -> list[str]:
    return [d for split in ("train", "val", "test") for d in cfg["data"]["days"][split]]


@dataclass(frozen=True)
class BuildPaths:
    msgs: Path
    books: Path
    meta: Path
    figures: Path

    @classmethod
    def from_cfg(cls, cfg: dict, pilot: bool = False) -> "BuildPaths":
        p = cfg["paths"]
        if pilot:
            r = p["pilot"]
            return cls(r / "msgs", r / "books", r / "meta", r / "figures")
        return cls(p["msgs"], p["books"], p["meta"], p["figures"] / "validation")

    def msgs_file(self, sym: str, day: str) -> Path:
        return self.msgs / sym / f"{day}.npz"

    def day_meta(self, day: str) -> Path:
        return self.msgs / "_meta" / f"{day}.json"

    def book_file(self, sym: str, day: str) -> Path:
        return self.books / sym / f"{day}.parquet"

    def row_file(self, sym: str, day: str) -> Path:
        return self.meta / "rows" / f"{sym}_{day}.json"

    def census_file(self, day: str) -> Path:
        return self.meta / f"census_{day}.parquet"


# ------------------------------------------------------------------ pass 1
def pass1_day(job: dict) -> dict:
    """One day file -> per-symbol message arrays + census (job: see `pass1_jobs`)."""
    paths: BuildPaths = job["paths"]
    day, symbols = job["day"], list(job["symbols"])
    meta_path = paths.day_meta(day)
    census_path = paths.census_file(day)
    if not job.get("force"):
        if not symbols and census_path.exists():
            return {"day": day, "skipped": True}
        if symbols and meta_path.exists():
            done = read_json(meta_path)
            if set(symbols) <= set(done["symbols"]) and all(
                    paths.msgs_file(s, day).exists() for s in done["found"] if s in symbols):
                return {**done["log"], "skipped": True}
    t0 = time.perf_counter()
    res = run_pass1(job["raw"], symbols or None, limit_messages=job.get("limit_messages"),
                    rth=tuple(job["rth"]))
    census_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = census_path.with_name(census_path.name + ".tmp")
    res.census.with_columns(pl.lit(day).alias("day")).write_parquet(tmp, compression="zstd")
    tmp.replace(census_path)
    found = sorted(res.msgs)
    for sym in found:
        save_msgs(res.msgs[sym], paths.msgs_file(sym, day))
    info = (res.directory.filter(pl.col("symbol").is_in(found))
            .select("symbol", "locate", "market_category", "issue_classification", "etp_flag")
            .to_dicts())
    log = {"day": day, "raw": str(job["raw"]), "n_messages": res.n_messages,
           "seconds": round(time.perf_counter() - t0, 2),
           "msgs_per_s": res.n_messages / max(res.seconds, 1e-9),
           "truncated": res.truncated, "peak_rss_mb": round(peak_rss_mb(), 1),
           "n_symbols_directory": res.directory.height, "git": git_hash(),
           "limit_messages": job.get("limit_messages")}
    if symbols:
        write_json({"symbols": symbols, "found": found,
                    "missing": sorted(set(symbols) - set(found)),
                    "order_checks": res.order_checks, "symbols_info": info,
                    "type_counts": res.type_counts, "log": log}, meta_path)
    return log


def pass1_jobs(cfg: dict, paths: BuildPaths, days: list[str], symbols: list[str],
               raw_override: dict[str, Path] | None = None, limit_messages: int | None = None,
               force: bool = False) -> list[dict]:
    raw_override = raw_override or {}
    jobs = []
    for d in days:
        raw = Path(raw_override.get(d, raw_path(cfg["paths"]["raw"], d)))
        if not raw.exists():
            raise FileNotFoundError(f"{d}: raw file {raw} not found (download_itch.py first)")
        jobs.append({"day": d, "raw": raw, "symbols": symbols, "paths": paths,
                     "rth": rth_window(cfg, d), "limit_messages": limit_messages,
                     "force": force})
    return jobs


# ------------------------------------------------------------------ pass 2
def halt_info(msgs: dict[str, np.ndarray], session: tuple[int, int]) -> tuple[bool, int]:
    """Halted in the session: an H state other than 'T' in-session, or not 'T' at start."""
    h = msgs["type"] == ord("H")
    ts, st = msgs["ts_ns"][h], msgs["flag"][h]
    pre = st[ts < session[0]]
    n_in = int(((ts >= session[0]) & (ts < session[1]) & (st != ord("T"))).sum())
    pre_bad = pre.size > 0 and pre[-1] != ord("T")
    return bool(n_in > 0 or pre_bad), n_in


def build_stock_day(job: dict) -> dict:
    """Rebuild one stock-day, write its Parquet, return (and save) its report row."""
    paths: BuildPaths = job["paths"]
    sym, day = job["symbol"], job["day"]
    row_path, book_path = paths.row_file(sym, day), paths.book_file(sym, day)
    if not job.get("force") and row_path.exists() and book_path.exists():
        return read_json(row_path)
    t0 = time.perf_counter()
    msgs = load_msgs(paths.msgs_file(sym, day))
    session = tuple(job["session"])
    t_load = time.perf_counter() - t0
    t1 = time.perf_counter()   # numba start-up (~2 s per fresh process) is timed separately
    rebuild_book({c: v[:1] for c, v in msgs.items()}, session=session, levels=job["levels"])
    t_jit = time.perf_counter() - t1
    t1 = time.perf_counter()
    snap, cnt = rebuild_book(msgs, session=session, levels=job["levels"])
    t_rebuild = time.perf_counter() - t1
    book_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = book_path.with_name(book_path.stem + ".tmp.parquet")
    snapshots_to_frame(snap).write_parquet(tmp, compression="zstd")
    tmp.replace(book_path)

    halted, n_halt = halt_info(msgs, session)
    val = validate(sym, day, cnt, job["order_checks"])
    val.update(halted=halted, n_halt_msgs=n_halt)
    stats = {"symbol": sym, "day": day, "locate": job.get("locate"),
             **stock_day_stats(preprocess_book(snap, session), msgs, session),
             "n_snapshots_raw": int(snap["ts_ns"].size), "halted": halted}
    if job.get("plot"):
        t_ns, px, _, _ = trades(msgs)
        w0, w1 = job["plot"]["window"]
        plot_spot_check(snap, t_ns, px, f"{sym} {day}", w0, w1, job["plot"]["path"])
    n_msgs = int(msgs["ts_ns"].size)
    log = {"symbol": sym, "day": day, "n_msgs": n_msgs, "n_snapshots": int(snap["ts_ns"].size),
           "load_s": round(t_load, 3), "jit_s": round(t_jit, 3),
           "rebuild_s": round(t_rebuild, 3), "wall_s": round(time.perf_counter() - t0, 3),
           "msgs_per_s": n_msgs / max(t_rebuild, 1e-9), "peak_rss_mb": round(peak_rss_mb(), 1),
           "n_ticks": cnt["tick_range"]["n_ticks"], "book_bytes": book_path.stat().st_size}
    row = {"stats": stats, "validation": val, "log": log}
    write_json(row, row_path)
    return row


def stock_day_jobs(cfg: dict, paths: BuildPaths, days: list[str], symbols: list[str],
                   plot_symbols: list[str] = (), plot_days: list[str] = (),
                   force: bool = False) -> tuple[list[dict], list[dict]]:
    """Jobs for every (symbol, day) found by pass 1; also rows for missing ones."""
    jobs, missing = [], []
    w = cfg["build"]["plot_window"]
    for d in days:
        meta = read_json(paths.day_meta(d))
        info = {r["symbol"]: r for r in meta["symbols_info"]}
        for s in symbols:
            if s not in meta["found"]:
                missing.append({"symbol": s, "day": d, "ok": False, "failed": "missing",
                                "halted": False})
                continue
            plot = None
            if s in plot_symbols and d in plot_days:
                plot = {"window": (hhmm_ns(w[0]), hhmm_ns(w[1])),
                        "path": paths.figures / f"{s}_{d}.png"}
            jobs.append({"symbol": s, "day": d, "paths": paths, "session": session_window(cfg, d),
                         "levels": cfg["data"]["levels"], "order_checks": meta["order_checks"][s],
                         "locate": info[s]["locate"], "plot": plot, "force": force})
    return jobs, missing


# ------------------------------------------------------------------ pools & aggregation
def run_pool(fn: Callable[[dict], dict], jobs: list[dict], workers: int,
             on_result: Callable[[dict], None] | None = None) -> list[dict]:
    """Run jobs in a spawn pool, one fresh process per task (workers <= 1: in-process)."""
    out = []
    if workers <= 1 or len(jobs) <= 1:
        for j in jobs:
            out.append(fn(j))
            if on_result:
                on_result(out[-1])
        return out
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=min(workers, len(jobs)), maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(fn, jobs):
            out.append(r)
            if on_result:
                on_result(r)
    return out


def aggregate(paths: BuildPaths, extra_validation: list[dict] = ()) -> dict[str, pl.DataFrame]:
    """Collect every row JSON under meta/rows into the meta Parquet tables."""
    rows = [read_json(p) for p in sorted((paths.meta / "rows").glob("*.json"))]
    if not rows:
        return {}
    out = {
        "stock_day_stats": pl.DataFrame([r["stats"] for r in rows], infer_schema_length=None),
        "validation": pl.DataFrame([r["validation"] for r in rows] + list(extra_validation),
                                   infer_schema_length=None),
        "build_log": pl.DataFrame([r["log"] for r in rows], infer_schema_length=None),
    }
    st = out["stock_day_stats"]
    per_day = st.pivot(on="day", index="symbol", values="n_events").rename(
        lambda c: c if c == "symbol" else f"n_events_{c}")
    out["stocks"] = (st.group_by("symbol").agg(pl.col("mean_mid").mean().alias("mean_price"),
                                               pl.col("locate").first())
                     .join(per_day, on="symbol").sort("symbol"))
    paths.meta.mkdir(parents=True, exist_ok=True)
    for name, df in out.items():
        df.write_parquet(paths.meta / f"{name}.parquet")
    return out


def pilot_ohlc(cfg: dict, paths: BuildPaths, day: str, symbols: list[str]) -> pl.DataFrame:
    """Regular-hours OHLC from executions, with blank columns for public daily bars."""
    rs, re = rth_window(cfg, day)
    rows = []
    for s in symbols:
        f = paths.msgs_file(s, day)
        if f.exists():
            rows.append({"symbol": s, "day": day, **ohlc(load_msgs(f), rs, re)})
    df = pl.DataFrame(rows, infer_schema_length=None).with_columns(
        *[pl.lit(None, dtype=pl.Float64).alias(f"public_{c}")
          for c in ("open", "high", "low", "close")],
        pl.lit(None, dtype=pl.Int64).alias("public_volume"))
    paths.meta.mkdir(parents=True, exist_ok=True)
    df.write_csv(paths.meta / f"pilot_ohlc_{day}.csv")
    return df
