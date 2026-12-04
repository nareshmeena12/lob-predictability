"""B1 (login node, needs DATABENTO_API_KEY): coverage check of the ITCH study's stocks in
Databento XNAS.ITCH for every month 2025-11 .. 2026-04, replacement of stocks without full
coverage (same decile and price side of the 2025-12-08 census), frozen list
configs/stocks_databento.yaml + data/databento/meta/coverage.csv.

    python scripts/databento_stocks.py --runtime perlmutter
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl
import yaml

from lobpred.build import BuildPaths
from lobpred.config import REPO_ROOT, add_config_args, config_from_args
from lobpred.databento.common import MONTHS, client
from lobpred.databento.stocks import build_list


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--source", default="configs/stocks_full.yaml", help="ITCH study stock list")
    p.add_argument("--out", default="configs/stocks_databento.yaml")
    p.add_argument("--force", action="store_true", help="overwrite a frozen list")
    args = p.parse_args(argv)
    cfg = config_from_args(args)              # the ITCH config (full.yaml): census + selection rules
    out = REPO_ROOT / args.out
    if out.exists() and (yaml.safe_load(out.read_text(encoding="utf-8")) or {}).get("stocks") and not args.force:
        print(f"{out} is frozen (use --force to rebuild)")
        return 0
    src = yaml.safe_load((REPO_ROOT / args.source).read_text(encoding="utf-8")) or {}
    entries = [s for s in src.get("stocks") or [] if isinstance(s, dict)]
    if not entries:
        raise SystemExit(f"{args.source} has no stocks (it is filled on Perlmutter by select_stocks.py)")
    day = cfg["selection"]["census_day"]
    census = pl.read_parquet(BuildPaths.from_cfg(cfg).census_file(day))
    stocks, cov = build_list(entries, census, cfg["selection"], cfg["data"]["min_price"], client(),
                             log=lambda m: print(m, flush=True))
    meta = Path(cfg["runtime"]["data_root"]) / "data" / "databento" / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(cov).write_csv(meta / "coverage.csv")
    reps = [s for s in stocks if s.get("replaces")]
    out.write_text("# Databento study (Part B): the ITCH study's stocks with full XNAS.ITCH coverage\n"
                   "# 2025-11 .. 2026-04 (scripts/databento_stocks.py). Frozen.\n"
                   + yaml.safe_dump({"months": list(MONTHS), "source": args.source,
                                     "replacements": [{"symbol": s["symbol"], "replaces": s["replaces"],
                                                       "reason": s["reason"]} for s in reps],
                                     "stocks": stocks}, sort_keys=False), encoding="utf-8")
    print(f"wrote {out} ({len(stocks)} stocks; replacements: {[(s['replaces'], s['symbol']) for s in reps]})")
    print(f"coverage table: {meta / 'coverage.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
