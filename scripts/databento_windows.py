"""B5: write configs/databento_windows.yaml (5 paper-style windows) and print the dates.

    python scripts/databento_windows.py --runtime perlmutter     # trading days from the converted data
    python scripts/databento_windows.py --calendar               # before conversion: exchange calendar
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

from lobpred.config import REPO_ROOT, add_config_args, config_from_args
from lobpred.databento.windows import calendar_days, data_days, paper_windows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--calendar", action="store_true", help="use the exchange calendar, not the data")
    p.set_defaults(config=str(REPO_ROOT / "configs" / "databento.yaml"))
    args = p.parse_args(argv)
    cfg = config_from_args(args)
    wc = cfg.get("databento_windows") or {}
    stats = Path(cfg["paths"]["meta"]) / "stock_day_stats.parquet"
    if args.calendar or not stats.exists():
        days, src = calendar_days(), "exchange calendar (rerun after conversion to use the data)"
    else:
        days, src = data_days(pd.read_parquet(stats)), f"trading days in {stats.name}"
    w = paper_windows(days, wc.get("n", 5), wc.get("block", 20), wc.get("n_val", 5), wc.get("n_test", 5),
                      wc.get("seed", 0))
    out = REPO_ROOT / cfg["windows_file"]
    out.write_text(f"# Written by scripts/databento_windows.py from {src}: {len(days)} trading days "
                   f"{days[0]} .. {days[-1]}.\n# Per window: 20 consecutive days (5 random -> val), then 5 test days.\n"
                   + yaml.safe_dump({"windows": w}, sort_keys=False, default_flow_style=None, width=140),
                   encoding="utf-8")
    print(f"{len(days)} trading days ({src}) -> {out}")
    for k, v in w.items():
        print(f"{k}{' (pooled + TSFM)' if v['phase2'] else ''}: train {v['train'][0]} .. {v['train'][-1]} "
              f"({len(v['train'])} days), val {v['val']}, test {v['test'][0]} .. {v['test'][-1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
