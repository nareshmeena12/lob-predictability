"""Diagnose cross-check mismatches on single stock-days (default LRCX and ONB, 2025-12-08):
event- vs time-weighted agreement, mismatch-episode durations, bursts at the episode start,
main cause. Episode lists go to results/databento/tables/crosscheck_diag_<SYM>_<day>.csv.

    python scripts/databento_diagnose.py --runtime perlmutter
    python scripts/databento_diagnose.py --runtime perlmutter --symbols AAPL --days 2025-12-10
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

from lobpred.build import session_window
from lobpred.config import REPO_ROOT, add_config_args, config_from_args, load_config
from lobpred.databento.crosscheck import classify, compare_books, mismatch_episodes, time_weighted
from lobpred.features.dataset import load_day


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--itch-config", default=str(REPO_ROOT / "configs" / "full.yaml"))
    p.add_argument("--symbols", nargs="+", default=["LRCX", "ONB"])
    p.add_argument("--days", nargs="+", default=["2025-12-08"])
    p.set_defaults(config=str(REPO_ROOT / "configs" / "databento.yaml"))
    args = p.parse_args(argv)
    cfg = config_from_args(args)
    icfg = load_config(args.itch_config, runtime=args.runtime)
    L = cfg["data"]["levels"]
    out = Path(cfg["paths"]["tables"])
    out.mkdir(parents=True, exist_ok=True)
    for s in args.symbols:
        for d in args.days:
            sess = session_window(icfg, d)
            bi, bd = load_day(icfg["paths"]["books"], s, d, sess, L), load_day(cfg["paths"]["books"], s, d, sess, L)
            raw = {k: pl.read_parquet(Path(c["paths"]["books"]) / s / f"{d}.parquet", columns=["ts_ns"])["ts_ns"].to_numpy()
                   for k, c in (("itch", icfg), ("dbn", cfg))}
            ev, tw = compare_books(bi, bd), time_weighted(bi, bd, sess)
            print(f"\n=== {s} {d}: events ITCH {ev['n_events_itch']:,} / Databento {ev['n_events_dbn']:,}")
            print(f"best bid/ask agreement: event-weighted {ev['best_agree']:.4%}, time-weighted {tw['best_agree_time']:.4%}")
            print(f"top-10 agreement:       event-weighted {ev['top10_agree']:.4%}, time-weighted {tw['top10_agree_time']:.4%}")
            for what in ("best", "top"):
                ep = mismatch_episodes(bi, bd, sess, raw, what)
                ep.to_csv(out / f"crosscheck_diag_{s}_{d}_{what}.csv", index=False)
                c = classify(ep, sess[1] - sess[0])
                print(f"[{'best bid/ask' if what == 'best' else 'top-10'}] " + ", ".join(
                    f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in c.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
