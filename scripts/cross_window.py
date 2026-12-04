"""Cross-window summary of the rolling windows (after evaluate.py/analyse.py per window).

    python scripts/cross_window.py --runtime perlmutter                  # all windows in the config
    python scripts/cross_window.py --windows W1 W2 W3 --no-export
"""

from __future__ import annotations

import argparse
import sys

from lobpred.config import add_config_args, config_from_args
from lobpred.eval.windows import cross_window


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--windows", nargs="+", help="default: every window in `windows:`")
    p.add_argument("--no-export", action="store_true")
    args = p.parse_args(argv)
    if args.window:
        p.error("--window selects one window; use --windows here")
    cfg = config_from_args(args)
    cross_window(cfg, args.windows, export=not args.no_export, log=lambda m: print(m, flush=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
