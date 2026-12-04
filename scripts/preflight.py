"""Preflight: run every stage once on one stock with real books (1 epoch, 100 TSFM origins).

    python scripts/preflight.py --runtime perlmutter                 # smallest stock by default
    python scripts/preflight.py --stock AAPL --max-batches 200
Prints samples/s per representation, peak GPU memory per stage and a PASS/FAIL table;
exit code 1 if any stage failed. Output under results/<plan>/preflight/ (wiped with --clean).
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from lobpred.config import REPO_ROOT, add_config_args, config_from_args
from lobpred.preflight import format_table, run_preflight
from lobpred.selection import read_stock_list
from lobpred.train.launch import train_sizes


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--stock", help="default: the stock with the fewest training events")
    p.add_argument("--out", help="default <paths.runs>/../preflight")
    p.add_argument("--device")
    p.add_argument("--max-epochs", type=int, default=1)
    p.add_argument("--max-batches", type=int, help="cap batches per epoch (default: full epoch)")
    p.add_argument("--max-rows-per-day", type=int)
    p.add_argument("--origins", type=int, default=100)
    p.add_argument("--mcs-reps", type=int, default=100)
    p.add_argument("--skip", nargs="*", default=[], choices=["train", "pooled", "tsfm", "evaluate", "analyse"])
    p.add_argument("--clean", action="store_true", help="delete earlier preflight output first")
    args = p.parse_args(argv)
    cfg = config_from_args(args)
    stocks = read_stock_list(REPO_ROOT / cfg["data"]["stocks_file"])
    sizes = train_sizes(cfg)
    stock = args.stock or (min(stocks, key=lambda s: sizes.get(s, float("inf"))) if stocks else None)
    if not stock:
        raise SystemExit("no stock: pass --stock or run select_stocks.py")
    out = Path(args.out) if args.out else Path(cfg["paths"]["runs"]).parent / "preflight"
    if args.clean and out.exists():
        shutil.rmtree(out)
    print(f"preflight on {stock} ({sizes.get(stock, '?')} training-day events) -> {out}", flush=True)
    stages = tuple(s for s in ("train", "pooled", "tsfm", "evaluate", "analyse") if s not in args.skip)
    rows = run_preflight(cfg, stock, out, device=args.device, max_epochs=args.max_epochs,
                         max_batches=args.max_batches, n_origins=args.origins,
                         max_rows_per_day=args.max_rows_per_day, mcs_reps=args.mcs_reps,
                         stages=stages, log=lambda m: print(m, flush=True))
    print("\n" + format_table(rows), flush=True)
    return 1 if any(r["status"] == "FAIL" for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
