"""M7: test metrics + Model Confidence Sets for every finished run (SPEC §8).

    python scripts/evaluate.py --runtime perlmutter
    python scripts/evaluate.py --stocks AAPL --mcs-reps 200        # quick look
Per-stock results are cached in <tables>/eval/ and recomputed when predictions change
(or with --force).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lobpred.config import add_config_args, config_from_args
from lobpred.eval.pipeline import evaluate


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--stocks", nargs="+")
    p.add_argument("--runs-dir", help="default <paths.runs>/train")
    p.add_argument("--tables-dir", help="default paths.tables")
    p.add_argument("--mcs-reps", type=int, help="bootstrap replications (default eval.mcs_reps)")
    p.add_argument("--aggregate", type=int, help="events per loss block mean (default eval.mcs_aggregate)")
    p.add_argument("--block-size", type=int, help="fixed bootstrap block length (default: automatic)")
    p.add_argument("--kind", choices=["main", "tsfm", "oop", "all"], default="all",
                   help="main: per-stock + pooled models; tsfm: foundation models on their "
                        "origins; oop: out-of-period days; all: every kind with predictions")
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    cfg = config_from_args(args)
    for kind in (["main", "tsfm", "oop"] if args.kind == "all" else [args.kind]):
        evaluate(cfg, args.stocks, args.runs_dir and Path(args.runs_dir),
                 args.tables_dir and Path(args.tables_dir), args.mcs_reps,
                 args.aggregate if kind == "main" else None, args.block_size, args.force,
                 kind=kind, log=lambda m: print(m, flush=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
