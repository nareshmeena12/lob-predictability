"""M5/M6: train (or resume) one stock x representation; finished runs are skipped.

    python scripts/train.py --runtime colab --stock AAPL --rep deepLOB
    python scripts/train.py --stock CETX --rep deepVOL --max-epochs 1 --max-rows-per-day 20000
All runs at once: python -m lobpred.train.launch --runtime colab --jobs 6
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lobpred.config import add_config_args, config_from_args
from lobpred.train.loop import train_run


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--stock", required=True)
    p.add_argument("--rep", required=True, choices=["deepLOB", "deepOF", "deepVOL", "deepLOB_abs"])
    p.add_argument("--device", help="cuda / cpu (default: cuda if available)")
    p.add_argument("--max-epochs", type=int)
    p.add_argument("--max-rows-per-day", type=int, help="tiny mode: first N events of each day")
    p.add_argument("--max-batches", type=int, help="tiny mode: batches per epoch")
    p.add_argument("--books", help="books dir (default paths.books)")
    p.add_argument("--meta", help="meta dir with validation.parquet (default paths.meta)")
    p.add_argument("--run-dir", help="default <paths.runs>/train/<stock>__<rep>")
    args = p.parse_args(argv)
    cfg = config_from_args(args)
    s = train_run(cfg, args.stock, args.rep, books_dir=args.books and Path(args.books),
                  meta_dir=args.meta and Path(args.meta), run_dir=args.run_dir and Path(args.run_dir),
                  device=args.device, max_epochs=args.max_epochs,
                  max_rows_per_day=args.max_rows_per_day, max_batches_per_epoch=args.max_batches,
                  log=lambda m: print(m, flush=True))
    return 0 if s.get("epochs") else 1


if __name__ == "__main__":
    sys.exit(main())
