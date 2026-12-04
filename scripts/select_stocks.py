"""M2 step 2: pick data.n_stocks stocks from the census (SPEC §3) and write data.stocks_file
(configs/stocks_full.yaml or configs/stocks_mini.yaml, depending on --config).

Refuses to overwrite a non-empty stock list unless --force: the list is frozen
once training starts.

    python scripts/select_stocks.py --runtime box
    python scripts/select_stocks.py --out results/tables/stocks_slice.yaml --set selection.top_n=40
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import polars as pl
import yaml

from lobpred.build import BuildPaths
from lobpred.config import REPO_ROOT, add_config_args, config_from_args
from lobpred.runlog import git_hash
from lobpred.selection import eligible, select_stocks


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--census", help="census parquet (default: meta/census_{census_day})")
    p.add_argument("--out", help="output YAML (default: data.stocks_file)")
    p.add_argument("--exclude", nargs="*", default=[], help="symbols to leave out")
    p.add_argument("--force", action="store_true", help="overwrite a non-empty stock list")
    args = p.parse_args(argv)
    cfg = config_from_args(args)
    sel, day = cfg["selection"], cfg["selection"]["census_day"]
    census_path = Path(args.census) if args.census else BuildPaths.from_cfg(cfg).census_file(day)
    out = Path(args.out) if args.out else REPO_ROOT / cfg["data"]["stocks_file"]
    if out.exists() and not args.force:
        cur = yaml.safe_load(out.read_text(encoding="utf-8")) or {}
        if cur.get("stocks"):
            raise SystemExit(f"{out} already lists {len(cur['stocks'])} stocks; use --force")

    census = pl.read_parquet(census_path)
    el = eligible(census, sel, cfg["data"]["min_price"], args.exclude)
    print(f"census {census_path.name}: {census.height:,} symbols -> {el.height:,} eligible "
          f"(production, {sel['market_categories']} listed, class {sel['issue_classifications']},"
          f" non-ETP, not halted, VWAP >= ${cfg['data']['min_price']}, "
          f">= {sel['min_trades']} trades)")
    picks = select_stocks(census, sel, cfg["data"]["min_price"], args.exclude)
    with pl.Config(tbl_formatting="ASCII_FULL_CONDENSED", tbl_rows=-1, tbl_width_chars=200):
        print(picks.drop("reason"))
    doc = {
        "selection": {"census_day": day, "census_file": census_path.name, **sel,
                      "min_price": cfg["data"]["min_price"], "exclude": args.exclude,
                      "n_eligible": el.height, "git": git_hash(),
                      "created": time.strftime("%Y-%m-%d")},
        "stocks": picks.to_dicts(),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("# Written by scripts/select_stocks.py (SPEC §3). Frozen once training starts.\n"
                   + yaml.safe_dump(doc, sort_keys=False, width=120), encoding="utf-8")
    print(f"wrote {out} ({picks.height} stocks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
