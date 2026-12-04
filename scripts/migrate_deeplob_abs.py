"""Rename existing absolute-price deepLOB runs to deepLOB_abs (once, before training deepLOB v2).

    python scripts/migrate_deeplob_abs.py --runtime perlmutter --dry-run
    python scripts/migrate_deeplob_abs.py --runtime perlmutter
Safe to rerun: v2 runs (input_version in run.json) are never touched.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lobpred.config import add_config_args, config_from_args
from lobpred.train.migrate import migrate_deeplob_abs


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    cfg = config_from_args(args)
    moved = migrate_deeplob_abs(Path(cfg["paths"]["runs"]), args.dry_run, log=lambda m: print(m, flush=True))
    print(f"{len(moved)} deepLOB run directories {'would be ' if args.dry_run else ''}renamed to deepLOB_abs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
