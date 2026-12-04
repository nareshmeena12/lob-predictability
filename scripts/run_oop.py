"""Phase 2: out-of-period check with the trained per-stock models (inference only).

    python scripts/build_books.py --days 2019-12-30 2020-01-30 --allow-missing   # books first
    python scripts/run_oop.py --runtime perlmutter --enable
Skipped unless oop.enabled (or --enable). Missing symbols / days are logged in
runs/oop/skipped.json.
"""

from __future__ import annotations

import argparse
import sys

from lobpred.config import REPO_ROOT, add_config_args, config_from_args
from lobpred.eval.oop import run_oop
from lobpred.selection import read_stock_list


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--stocks", nargs="+")
    p.add_argument("--reps", nargs="+")
    p.add_argument("--device")
    p.add_argument("--enable", action="store_true")
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    cfg = config_from_args(args)
    if not (cfg.get("oop", {}).get("enabled") or args.enable):
        print("oop.enabled is false: skipping (use --enable to force)")
        return 0
    stocks = args.stocks or read_stock_list(REPO_ROOT / cfg["data"]["stocks_file"])
    res = run_oop(cfg, stocks, args.reps, device=args.device, force=args.force,
                  log=lambda m: print(m, flush=True))
    print(f"out-of-period: {len(res['done'])} runs predicted, {len(res['skipped'])} with skipped days")
    return 0


if __name__ == "__main__":
    sys.exit(main())
