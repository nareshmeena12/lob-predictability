"""B8: GPU budget of the Databento study from the converted data's events/day and the ITCH
W1 throughput (results/full/runs/*/done.json).

    python scripts/databento_budget.py --runtime perlmutter
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from lobpred.config import REPO_ROOT, add_config_args, config_from_args, load_config
from lobpred.databento.budget import estimate, measured


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--itch-config", default=str(REPO_ROOT / "configs" / "full.yaml"))
    p.add_argument("--jobs-per-gpu", type=int, default=3)
    p.set_defaults(config=str(REPO_ROOT / "configs" / "databento.yaml"))
    args = p.parse_args(argv)
    cfg = config_from_args(args)
    stats = pd.read_parquet(Path(cfg["paths"]["meta"]) / "stock_day_stats.parquet")
    m = measured(load_config(args.itch_config, runtime=args.runtime)["paths"]["runs"])
    tc = cfg["train"]
    df = estimate(stats, cfg["windows"], len(cfg["inputs"]["representations"]), tc["train_downsample"],
                  tc["val_downsample"], m, args.jobs_per_gpu, len((cfg["tsfm"].get("chronos2") or {}).get("variants") or []),
                  cfg["tsfm"]["n_origins"])
    ev = stats.groupby("symbol")["n_events"].median().sort_values(ascending=False)
    print(f"events/day (median per stock): {ev.min():,.0f} .. {ev.max():,.0f}; total {stats['n_events'].sum():,.0f} "
          f"events in {stats['day'].nunique()} days")
    print(f"throughput ({m['source']}): {m['samples_per_s']:,.0f} samples/s per run, {m['epochs']:.0f} epochs, "
          f"{m['predict_events_per_s']:,.0f} test events/s, {m['forecasts_per_s']:.1f} TSFM forecasts/s")
    by = df.groupby("window")[["gpu_hours"]].sum()
    by["node_hours"] = by["gpu_hours"] / 4
    print(by.to_string(float_format=lambda x: f"{x:.1f}"))
    longest = df[df["symbol"].isin(stats["symbol"].unique())]["run_hours"].max()
    tot = df["gpu_hours"].sum()
    print(f"total ~{tot:.0f} GPU-h = ~{tot / 4:.0f} node-h (1 node = 4 A100); longest single run ~{longest:.1f} h "
          f"(wall-clock floor). Rough: +/- 50%.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
