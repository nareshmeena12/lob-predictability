"""B4: cross-check the Databento books against our ITCH books (common stocks, 2025-12-08..12-12).

    python scripts/databento_crosscheck.py --runtime perlmutter
Writes results/databento/tables/crosscheck.csv and prints a summary. Exits with an error if
the best bid/ask agreement of any stock-day is below --min-best (0.99). Review the table
before any training.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from lobpred.build import session_window
from lobpred.config import REPO_ROOT, add_config_args, config_from_args, load_config
from lobpred.databento.crosscheck import compare_books
from lobpred.features.dataset import load_day
from lobpred.selection import read_stock_list

DAYS = ["2025-12-08", "2025-12-09", "2025-12-10", "2025-12-11", "2025-12-12"]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--itch-config", default=str(REPO_ROOT / "configs" / "full.yaml"))
    p.add_argument("--days", nargs="+", default=DAYS)
    p.add_argument("--min-best", type=float, default=0.99)
    p.set_defaults(config=str(REPO_ROOT / "configs" / "databento.yaml"))
    args = p.parse_args(argv)
    cfg = config_from_args(args)
    icfg = load_config(args.itch_config, runtime=args.runtime)
    common = [s for s in read_stock_list(REPO_ROOT / cfg["data"]["stocks_file"])
              if s in set(read_stock_list(REPO_ROOT / icfg["data"]["stocks_file"]))]
    L = cfg["data"]["levels"]
    rows = []
    for s in common:
        for d in args.days:
            fi, fd = (Path(c["paths"]["books"]) / s / f"{d}.parquet" for c in (icfg, cfg))
            if not fi.exists() or not fd.exists():
                rows.append({"symbol": s, "day": d, "note": f"missing {'ITCH' if not fi.exists() else 'Databento'} book"})
                continue
            sess = session_window(icfg, d)
            r = compare_books(load_day(icfg["paths"]["books"], s, d, sess, L), load_day(cfg["paths"]["books"], s, d, sess, L))
            rows.append({"symbol": s, "day": d, **r, "note": ""})
    df = pd.DataFrame(rows)
    out = Path(cfg["paths"]["tables"]) / "crosscheck.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    ok = df.dropna(subset=["best_agree"]) if "best_agree" in df else df.iloc[:0]
    print(f"{len(common)} common stocks x {len(args.days)} days -> {out}")
    if len(ok):
        print(ok.groupby("symbol")[["best_agree", "top10_agree", "event_ratio", "mid_change_ratio"]].median()
              .to_string(float_format=lambda x: f"{x:.4f}"))
        print(f"overall median: best {ok['best_agree'].median():.4f}, top-10 {ok['top10_agree'].median():.4f}, "
              f"events {ok['event_ratio'].median():.3f}, mid changes {ok['mid_change_ratio'].median():.3f}; "
              f"worst best-agreement {ok['best_agree'].min():.4f} ({ok.loc[ok['best_agree'].idxmin(), ['symbol', 'day']].tolist()})")
    miss = df[df["note"] != ""]
    if len(miss):
        print(f"missing books: {miss[['symbol', 'day', 'note']].values.tolist()}")
    bad = ok[ok["best_agree"] < args.min_best]
    if len(bad) or not len(ok):
        print(f"FAIL: best bid/ask agreement < {args.min_best:.0%} for {bad[['symbol', 'day', 'best_agree']].values.tolist()}"
              if len(bad) else "FAIL: nothing compared")
        return 1
    print(f"PASS: best bid/ask agreement >= {args.min_best:.0%} on every stock-day. Review {out} before training.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
