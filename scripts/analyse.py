"""M8: predictability horizons, figures and tables from scripts/evaluate.py output (SPEC §9).

    python scripts/analyse.py --runtime perlmutter     # also copies results to $HOME/lob-results
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lobpred.config import add_config_args, config_from_args
from lobpred.eval.pipeline import analyse


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--tables-dir", help="default paths.tables")
    p.add_argument("--figures-dir", help="default paths.figures")
    p.add_argument("--stats", help="stock_day_stats.parquet (default <paths.meta>/...)")
    p.add_argument("--no-export", action="store_true", help="do not copy to runtime.export_root")
    args = p.parse_args(argv)
    cfg = config_from_args(args)
    analyse(cfg, args.tables_dir and Path(args.tables_dir), args.figures_dir and Path(args.figures_dir),
            args.stats and Path(args.stats), export=not args.no_export,
            log=lambda m: print(m, flush=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
