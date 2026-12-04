"""M2 step 1: census of every symbol on one day (pass 1 with no kept stocks).

Counts book messages per symbol (whole day and regular hours), regular-hours
trades (count, volume, VWAP, OHLC), opening/closing cross prices and halts, plus
the R directory fields. Writes meta/census_{day}.parquet.

    python scripts/census.py --runtime box                       # 2025-12-08
    python scripts/census.py --raw data/raw/slice/S120825-v50.first30MB.gz --limit-messages 1e6
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import polars as pl

from lobpred.build import BuildPaths, pass1_day, pass1_jobs
from lobpred.config import add_config_args, config_from_args


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--day", help="YYYY-MM-DD (default: selection.census_day)")
    p.add_argument("--raw", help="override the raw .gz path (e.g. a slice)")
    p.add_argument("--limit-messages", type=float)
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    cfg = config_from_args(args)
    t0 = time.time()
    day = args.day or cfg["selection"]["census_day"]
    paths = BuildPaths.from_cfg(cfg)
    job = pass1_jobs(cfg, paths, [day], [], {day: Path(args.raw)} if args.raw else None,
                     int(args.limit_messages) if args.limit_messages else None, args.force)[0]
    log = pass1_day(job)
    if log.get("skipped"):
        print(f"census exists: {paths.census_file(day)} (use --force to redo)")
    else:
        print(f"{day}: {log['n_messages']:,} messages in {log['seconds']:.1f}s "
              f"({log['msgs_per_s'] / 1e6:.2f} M msg/s), peak {log['peak_rss_mb']:.0f} MB, "
              f"truncated={log['truncated']}")
    c = pl.read_parquet(paths.census_file(day))
    print(f"{c.height:,} symbols in the directory; "
          f"{c.filter(pl.col('n_trades_rth') > 0).height:,} traded in regular hours; "
          f"{c.filter(pl.col('halted')).height} halted")
    with pl.Config(tbl_formatting="ASCII_FULL_CONDENSED", tbl_rows=10, tbl_width_chars=200):
        print(c.sort("n_book_rth", descending=True).head(10).select(
            "symbol", "market_category", "issue_classification", "etp_flag", "n_book_day",
            "n_book_rth", "n_trades_rth", "vwap_rth"))
    print(f"wrote {paths.census_file(day)}; wall time {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
