"""M3: build 10-level books for the selected stocks (SPEC §2).

Stage 1 (pass 1): one process per day file -> msgs/{SYM}/{day}.npz.
Stage 2 (books): a process pool over stock-days -> books/{SYM}/{day}.parquet, plus a
row (stats, validation, log) per stock-day; then the meta tables are aggregated and
the SPEC §2.5 checks enforced (exit 1 on failure; halted stock-days are logged
and excluded from the check). Re-running skips finished outputs (--force redoes).

    python scripts/build_books.py --runtime box                       # 20 stocks x 6 days
    python scripts/build_books.py --runtime box --pilot --stocks AAPL MSFT INTC   # 12-08
    python scripts/build_books.py --days 2025-12-08 --raw 2025-12-08=slice.gz --stocks X --limit-messages 1e6
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time

import polars as pl

from lobpred.build import (BuildPaths, aggregate, all_days, build_stock_day, pass1_day,
                           pass1_jobs, pilot_ohlc, run_pool, stock_day_jobs)
from lobpred.config import REPO_ROOT, add_config_args, config_from_args
from lobpred.itch.validate import BookValidationError, assert_ok
from lobpred.runlog import git_hash, write_json
from lobpred.selection import read_stock_list

TABLE = dict(tbl_formatting="ASCII_FULL_CONDENSED", tbl_rows=-1, tbl_cols=-1,
             tbl_width_chars=250)


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--days", nargs="+", help="default: all configured days (pilot: census day)")
    p.add_argument("--stocks", nargs="+", help="default: data.stocks_file of the config")
    p.add_argument("--pilot", action="store_true",
                   help="one day, the given --stocks, output under data/pilot, OHLC table + plots")
    p.add_argument("--raw", action="append", default=[], metavar="DAY=PATH",
                   help="override a day's raw file (e.g. a slice)")
    p.add_argument("--stage", choices=["all", "pass1", "books"], default="all")
    p.add_argument("--limit-messages", type=float, help="tiny mode: stop pass 1 after N messages")
    p.add_argument("--day-workers", type=int, help="pass-1 processes (default build.day_workers)")
    p.add_argument("--workers", type=int, help="pass-2 processes (default build.workers or all cores)")
    p.add_argument("--drop-msgs", action="store_true", help="delete pass-1 arrays after the books")
    p.add_argument("--allow-truncated", action="store_true",
                   help="accept truncated raw files (slices); never for the real build")
    p.add_argument("--no-check", action="store_true", help="report validation, do not fail")
    p.add_argument("--allow-missing", action="store_true",
                   help="symbols absent from a day's directory are logged, not failures "
                        "(out-of-period days: the stock may not have existed then)")
    p.add_argument("--force", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = config_from_args(args)
    t0 = time.time()
    import os
    paths = BuildPaths.from_cfg(cfg, pilot=args.pilot)
    if args.pilot:
        days = args.days or [cfg["selection"]["census_day"]]
        if len(days) != 1 or not args.stocks:
            raise SystemExit("--pilot needs exactly one day and --stocks")
    else:
        days = args.days or all_days(cfg)
    symbols = args.stocks or read_stock_list(REPO_ROOT / cfg["data"]["stocks_file"])
    if not symbols:
        raise SystemExit("no stocks: run select_stocks.py or pass --stocks")
    raw = dict(r.split("=", 1) for r in args.raw)
    limit = int(args.limit_messages) if args.limit_messages else None
    day_workers = args.day_workers or cfg["build"]["day_workers"]
    workers = args.workers or cfg["build"]["workers"] or os.cpu_count()
    print(f"build: {len(symbols)} stocks x {len(days)} days -> {paths.books}  "
          f"(pass-1 procs {min(day_workers, len(days))}, pass-2 procs {workers})", flush=True)

    p1 = []
    if args.stage in ("all", "pass1"):
        jobs = pass1_jobs(cfg, paths, days, symbols, raw, limit, args.force)

        def show1(r):
            if r.get("skipped"):
                print(f"[pass1] {r['day']}: done earlier, skipped", flush=True)
            else:
                print(f"[pass1] {r['day']}: {r['n_messages']:,} msgs in {r['seconds']:.0f}s "
                      f"({r['msgs_per_s'] / 1e6:.2f} M/s), peak {r['peak_rss_mb']:.0f} MB, "
                      f"truncated={r['truncated']}", flush=True)
        p1 = run_pool(pass1_day, jobs, day_workers, show1)
        bad = [r["day"] for r in p1 if r.get("truncated")]
        if bad and not args.allow_truncated:
            raise SystemExit(f"truncated raw files for {bad}: re-download (download_itch.py)")
        if args.stage == "pass1":
            return 0

    plot_syms = symbols if args.pilot else symbols[: cfg["build"]["plot_symbols"]]
    jobs, missing = stock_day_jobs(cfg, paths, days, symbols, plot_syms, days[:1], args.force)
    for m in missing:
        print(f"[books] {m['symbol']} {m['day']}: NOT FOUND in the day's directory", flush=True)

    def show2(r):
        lg, v = r["log"], r["validation"]
        print(f"[books] {lg['symbol']} {lg['day']}: {lg['n_msgs']:,} msgs -> "
              f"{lg['n_snapshots']:,} snapshots, {lg['wall_s']:.1f}s "
              f"({lg['msgs_per_s'] / 1e6:.2f} M msg/s), peak {lg['peak_rss_mb']:.0f} MB"
              f"{'' if v['ok'] else '  FAILED: ' + v['failed']}"
              f"{'  HALTED' if v['halted'] else ''}", flush=True)
    run_pool(build_stock_day, jobs, workers, show2)

    agg = aggregate(paths, missing)
    val = agg["validation"]
    with pl.Config(**TABLE):
        print(val.select("symbol", "day", "snapshots", "crossed", "locked", "neg_level",
                         "subpenny", "subpenny_lt1",
                         "exec_not_best", "unknown_ref", "bad_exec", "bad_cancel", "live_expected",
                         "live_actual", "halted", "ok", "failed").sort("symbol", "day"))
        print(agg["stock_day_stats"].select(
            "symbol", "day", "n_events", "n_mid_changes", "updates_per_price_change",
            "spread_mean_ticks", "share_time_spread_1tick", "relative_tick", "volume",
            "depth_l1").sort("symbol", "day"))
    halted = val.filter(pl.col("halted"))
    if halted.height:
        print(f"halted stock-days (excluded downstream): {halted.select('symbol', 'day').rows()}")
    if args.pilot:
        oh = pilot_ohlc(cfg, paths, days[0], symbols)
        with pl.Config(**TABLE):
            print(oh.drop([c for c in oh.columns if c.startswith("public_")]))
        print(f"pilot OHLC table: {paths.meta / f'pilot_ohlc_{days[0]}.csv'} "
              f"(fill public_* from daily bars); plots: {paths.figures}")

    if args.drop_msgs:
        for j in jobs:
            paths.msgs_file(j["symbol"], j["day"]).unlink(missing_ok=True)
        for s in symbols:
            d = paths.msgs / s
            if d.exists() and not any(d.iterdir()):
                shutil.rmtree(d)

    run_id = time.strftime("build_%Y%m%d_%H%M%S") + ("_pilot" if args.pilot else "")
    log = agg["build_log"]
    write_json({"args": vars(args), "git": git_hash(), "days": days, "symbols": symbols,
                "wall_s": round(time.time() - t0, 1), "pass1": p1,
                "n_stock_days": log.height,
                "rebuild_msgs_per_s_median": float(log["msgs_per_s"].median()),
                "peak_rss_mb_max": float(log["peak_rss_mb"].max()),
                "config": cfg}, cfg["paths"]["runs"] / run_id / "run.json")
    p1_rss = [r["peak_rss_mb"] for r in p1 if not r.get("skipped") and "peak_rss_mb" in r]
    built = log.filter(pl.col("symbol").is_in(symbols) & pl.col("day").is_in(days))
    print(f"peak RSS per process: pass 1 max {max(p1_rss, default=0):,.0f} MB "
          f"({len(p1_rss)} day processes), books max {built['peak_rss_mb'].max() or 0:,.0f} MB / "
          f"median {built['peak_rss_mb'].median() or 0:,.0f} MB ({built.height} stock-days)")
    print(f"meta tables in {paths.meta}; run log {cfg['paths']['runs'] / run_id}; "
          f"wall time {time.time() - t0:.1f}s")
    if missing:
        write_json(missing, paths.meta / f"missing_{'_'.join(days)}.json")
    if not args.no_check:
        # only the stock-days of this invocation (meta also holds other plans / periods)
        mine = val.filter(pl.col("symbol").is_in(symbols) & pl.col("day").is_in(days)
                          & ~pl.col("halted"))
        if args.allow_missing:
            mine = mine.filter(pl.col("failed").fill_null("") != "missing")
        try:
            assert_ok(mine.to_dicts())
        except BookValidationError as e:
            print(f"VALIDATION FAILED: {e}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
