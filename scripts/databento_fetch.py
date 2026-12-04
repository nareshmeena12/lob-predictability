"""B2 (login node, needs DATABENTO_API_KEY): fetch the missing symbol-months of the Databento
study. Existing complete files are skipped; in practice only the ETHZ replacement is fetched.
Prints the cost and billable size first and asks for confirmation.

    python scripts/databento_fetch.py --runtime perlmutter            # asks before downloading
    python scripts/databento_fetch.py --runtime perlmutter --dry-run  # plan + cost only
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lobpred.config import REPO_ROOT, add_config_args, config_from_args
from lobpred.databento.common import MONTHS, client
from lobpred.databento.fetch import cost, fetch_all, plan_missing
from lobpred.selection import read_stock_list


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--symbols", nargs="+")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(config=str(REPO_ROOT / "configs" / "databento.yaml"))
    args = p.parse_args(argv)
    cfg = config_from_args(args)
    raw = Path(cfg["paths"]["raw"])
    symbols = args.symbols or read_stock_list(REPO_ROOT / cfg["data"]["stocks_file"])
    todo = plan_missing(raw, symbols, MONTHS)
    have = len(symbols) * len(MONTHS) - len(todo)
    print(f"{raw}: {have} of {len(symbols) * len(MONTHS)} symbol-month files complete; missing: {todo}")
    if not todo:
        return 0
    usd, size = cost(client(), todo)
    print(f"cost of the missing files: ${usd:,.2f}, billable size {size / 2**30:.2f} GiB")
    if args.dry_run:
        return 0
    if not args.yes and input("download? [y/N] ").strip().lower() != "y":
        print("aborted")
        return 1
    failed = fetch_all(raw, todo, client, args.workers, log=lambda m: print(m, flush=True))
    if failed:
        print(f"FAILED: {failed} (rerun to retry)")
        return 1
    print("all files complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
