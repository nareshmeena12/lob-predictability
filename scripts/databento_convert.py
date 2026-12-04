"""B3 (GPU node's CPUs or any CPU node): Databento mbp-10 -> books + stock_day_stats + validation.

    python scripts/databento_convert.py --runtime perlmutter                 # all stocks x months
    python scripts/databento_convert.py --runtime perlmutter --symbols AAPL --months 2025-12
One process per symbol-month file (workers: --workers, else SLURM_CPUS_PER_TASK / 2, else
cores / 2); resumable (finished months are skipped, --force redoes them).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from lobpred.config import REPO_ROOT, add_config_args, config_from_args
from lobpred.databento.common import MONTHS, raw_file, tmp_marker
from lobpred.databento.convert import aggregate, convert_month
from lobpred.selection import read_stock_list


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--symbols", nargs="+")
    p.add_argument("--months", nargs="+", default=list(MONTHS))
    p.add_argument("--workers", type=int)
    p.add_argument("--force", action="store_true")
    p.set_defaults(config=str(REPO_ROOT / "configs" / "databento.yaml"))
    args = p.parse_args(argv)
    cfg = config_from_args(args)
    pth = cfg["paths"]
    symbols = args.symbols or read_stock_list(REPO_ROOT / cfg["data"]["stocks_file"])
    jobs, missing = [], []
    for s in symbols:
        for m in args.months:
            f = raw_file(pth["raw"], s, m)
            if not f.exists() or tmp_marker(f).exists():
                missing.append(f"{s} {m}")
                continue
            jobs.append({"symbol": s, "month": m, "raw": f, "books": pth["books"], "meta": pth["meta"],
                         "session": cfg["data"]["session"], "half_days": cfg["data"]["half_days"],
                         "halt_gap_s": (cfg.get("databento") or {}).get("halt_gap_s", 300), "force": args.force})
    if missing:
        print(f"WARNING raw files missing or partial (run databento_fetch.py): {missing}")
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 2))
    workers = args.workers or max(1, min(len(jobs), cpus // 2))
    print(f"{len(jobs)} symbol-month files, {workers} workers", flush=True)
    t0, recs = time.time(), 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(convert_month, j): j for j in jobs}
        for i, fu in enumerate(as_completed(futs), 1):
            j = futs[fu]
            r = fu.result()
            recs += r["n_records"]
            print(f"[{i}/{len(jobs)}] {j['symbol']} {j['month']}: {len(r['days'])} days, "
                  f"{r['n_records']:,} records, {r['records_per_s']:,.0f} rec/s", flush=True)
    agg = aggregate(pth["meta"])
    st, va = agg["stats"], agg["validation"]
    print(f"done in {(time.time() - t0) / 60:.1f} min; {len(st)} stock-days, {st['day'].nunique()} trading days "
          f"({st['day'].min()} .. {st['day'].max()}); halted {int(va['halted'].sum())}, "
          f"validation failures {int((~va['ok']).sum())}")
    print(st.groupby("symbol")["n_events"].median().sort_values(ascending=False).rename("median events/day")
          .to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
