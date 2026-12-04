"""M4: download the processed books from the private HF dataset and verify every hash.

On Colab the data goes to local disk (/content/data), never Drive. Exits non-zero if
any file differs from manifest.json. HF_TOKEN comes from the environment.

    python scripts/pull_hf.py --runtime colab
    python scripts/pull_hf.py --runtime colab --stocks AAPL --days 2025-12-08   # subset
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from lobpred.config import add_config_args, config_from_args
from lobpred.hub import get_token, pull


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--root", help="local data dir (default: parent of paths.books)")
    p.add_argument("--stocks", nargs="+")
    p.add_argument("--days", nargs="+")
    args = p.parse_args(argv)
    cfg = config_from_args(args)
    t0 = time.time()
    root = Path(args.root) if args.root else cfg["paths"]["books"].parent
    pats = None
    if args.stocks or args.days:
        pats = [f"books/{s}/{d}.parquet" for s in (args.stocks or ["*"])
                for d in (args.days or ["*"])] + ["meta/*", "meta/rows/*"]
    man = pull(root, cfg["hf"]["repo_id"], get_token(), pats)
    print(f"{root}: verified against manifest ({man['n_files']} files listed, "
          f"created {man['created_utc']}, git {man.get('git')}); "
          f"wall time {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
