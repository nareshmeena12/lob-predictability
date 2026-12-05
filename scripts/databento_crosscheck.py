"""B4: cross-check the Databento books against our ITCH books (common stocks, 2025-12-08..12-12).

    python scripts/databento_crosscheck.py --runtime perlmutter
Writes results/databento/tables/crosscheck.csv and prints a summary. Exits with an error if
the time-weighted best bid/ask agreement of any stock-day is below --min-best-time (0.995). Review the table
before any training.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from lobpred.build import session_window
from lobpred.config import REPO_ROOT, add_config_args, config_from_args, load_config
from lobpred.databento.crosscheck import compare_books, time_weighted
from lobpred.features.dataset import load_day
from lobpred.selection import read_stock_list

DAYS = ["2025-12-08", "2025-12-09", "2025-12-10", "2025-12-11", "2025-12-12"]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--itch-config", default=str(REPO_ROOT / "configs" / "full.yaml"))
    p.add_argument("--days", nargs="+", default=DAYS)
    p.add_argument("--min-best-time", type=float, default=0.995,
                   help="pass rule: time-weighted best bid/ask agreement of every stock-day")
    p.set_defaults(config=str(REPO_ROOT / "configs" / "databento.yaml"))
    p.add_argument("--gate", action="store_true",
                   help="only re-apply the pass rule to the existing crosscheck.csv (exit 0 = train allowed)")
    args = p.parse_args(argv)
    cfg = config_from_args(args)
    if args.gate:
        f = Path(cfg["paths"]["tables"]) / "crosscheck.csv"
        if not f.exists():
            print(f"GATE FAIL: {f} missing; run STAGE=prep first")
            return 1
        g = pd.read_csv(f)
        if "best_agree_time" not in g:
            print(f"GATE FAIL: {f} has no best_agree_time column; rerun the cross-check")
            return 1
        g = g.dropna(subset=["best_agree_time"])
        bad = g[g["best_agree_time"] < args.min_best_time]
        if len(bad) or not len(g):
            print(f"GATE FAIL: {len(bad)} stock-days below {args.min_best_time:.1%} (time-weighted best bid/ask)")
            return 1
        print(f"GATE PASS: {len(g)} stock-days, min time-weighted best agreement {g['best_agree_time'].min():.4%}")
        return 0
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
            bi, bd = load_day(icfg["paths"]["books"], s, d, sess, L), load_day(cfg["paths"]["books"], s, d, sess, L)
            rows.append({"symbol": s, "day": d, **compare_books(bi, bd), **time_weighted(bi, bd, sess), "note": ""})
    df = pd.DataFrame(rows)
    out = Path(cfg["paths"]["tables"]) / "crosscheck.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    ok = df.dropna(subset=["best_agree"]) if "best_agree" in df else df.iloc[:0]
    print(f"{len(common)} common stocks x {len(args.days)} days -> {out}")
    if len(ok):
        print(ok.groupby("symbol")[["best_agree", "best_agree_time", "top10_agree", "top10_agree_time",
                                    "event_ratio", "mid_change_ratio"]].median()
              .to_string(float_format=lambda x: f"{x:.4f}"))
        print(f"time-weighted: best median {ok['best_agree_time'].median():.4f}, worst {ok['best_agree_time'].min():.4f} "
              f"({ok.loc[ok['best_agree_time'].idxmin(), ['symbol', 'day']].tolist()}); top-10 median "
              f"{ok['top10_agree_time'].median():.4f}")
        print(f"event-weighted: best {ok['best_agree'].median():.4f}, top-10 {ok['top10_agree'].median():.4f}, "
              f"events {ok['event_ratio'].median():.3f}, mid changes {ok['mid_change_ratio'].median():.3f}; "
              f"worst best-agreement {ok['best_agree'].min():.4f} ({ok.loc[ok['best_agree'].idxmin(), ['symbol', 'day']].tolist()})")
    miss = df[df["note"] != ""]
    if len(miss):
        print(f"missing books: {miss[['symbol', 'day', 'note']].values.tolist()}")
    bad = ok[ok["best_agree_time"] < args.min_best_time]
    if len(bad) or not len(ok):
        print(f"FAIL: time-weighted best bid/ask agreement < {args.min_best_time:.1%} for "
              f"{bad[['symbol', 'day', 'best_agree_time']].values.tolist()}" if len(bad) else "FAIL: nothing compared")
        return 1
    print(f"PASS: time-weighted best bid/ask agreement >= {args.min_best_time:.1%} on every stock-day "
          f"({out}); STAGE=train is unlocked.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
