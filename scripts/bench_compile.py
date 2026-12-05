"""Benchmark torch.compile against eager training (opt-in `train.compile`, DEVIATIONS #26).

Default stocks: LRCX (large) and the training stock with the smallest book file on the first training day.
For each stock and representation (deepLOB, deepOF, deepVOL), trains 2 epochs eagerly and 2 epochs
compiled, from the same seed into fresh run dirs under results/<plan>/bench_compile/. Reports
samples/s per mode, compile time (first train + eval call), speed-up, and max |difference| of
validation CE after epoch 1. Prints a recommendation and writes bench_compile.csv.

    python scripts/bench_compile.py --runtime perlmutter
    python scripts/bench_compile.py --stocks AAPL --reps deepOF --max-batches 50 --max-rows-per-day 20000   # tiny
"""

from __future__ import annotations

import argparse
import copy
import shutil
import sys
from pathlib import Path

import pandas as pd

from lobpred.config import add_config_args, config_from_args, read_stock_list, REPO_ROOT
from lobpred.train.loop import train_run


def small_stock(cfg: dict, stocks: list[str]) -> str:
    """Stock with the smallest book file on the first training day (fewest events)."""
    day = cfg["data"]["days"]["train"][0]
    sizes = {s: f.stat().st_size for s in stocks
             if (f := Path(cfg["paths"]["books"]) / s / f"{day}.parquet").exists()}
    return min(sizes, key=sizes.get)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--stocks", nargs="+", default=None, help="default: LRCX + the smallest stock")
    p.add_argument("--reps", nargs="+", default=["deepLOB", "deepOF", "deepVOL"])
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-batches", type=int, default=1500, help="training batches per epoch (same for both modes)")
    p.add_argument("--max-rows-per-day", type=int, default=None)
    p.add_argument("--min-speedup", type=float, default=1.15, help="recommend 'on' above this median speed-up")
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)
    cfg = config_from_args(args)
    stocks = args.stocks
    if stocks is None:
        listed = read_stock_list(REPO_ROOT / cfg["data"]["stocks_file"])
        stocks = ["LRCX"] + [s for s in [small_stock(cfg, listed)] if s != "LRCX"]
    root = Path(cfg["paths"]["runs"]).parent / "bench_compile"
    rows = []
    for s in stocks:
        for rep in args.reps:
            res = {}
            for mode in ("eager", "compiled"):
                c = copy.deepcopy(cfg)
                c["train"]["compile"] = mode == "compiled"
                d = root / mode / f"{s}_{rep}"
                shutil.rmtree(d, ignore_errors=True)
                print(f"--- {s} {rep} {mode}", flush=True)
                res[mode] = train_run(c, s, rep, run_dir=d, device=args.device, max_epochs=args.epochs,
                                      max_rows_per_day=args.max_rows_per_day,
                                      max_batches_per_epoch=args.max_batches, log=print)
            e, k = res["eager"], res["compiled"]
            # epoch 0 includes the compile time; steady state = the later epochs
            sps = lambda r: r["history"][-1]["samples_per_s"]  # noqa: E731
            rows.append({"stock": s, "rep": rep, "sps_eager": sps(e), "sps_compiled": sps(k),
                         "speedup": sps(k) / sps(e), "compile_s": k.get("compile_s"),
                         "compiled_ok": k.get("compiled"), "compile_error": k.get("compile_error"),
                         "val_ce_ep1_eager": e["history"][0]["val_ce"], "val_ce_ep1_compiled": k["history"][0]["val_ce"],
                         "val_ce_ep1_absdiff": abs(e["history"][0]["val_ce"] - k["history"][0]["val_ce"]),
                         "wall_s_eager": e["wall_s"], "wall_s_compiled": k["wall_s"]})
    df = pd.DataFrame(rows)
    root.mkdir(parents=True, exist_ok=True)
    df.to_csv(root / "bench_compile.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(df[["stock", "rep", "sps_eager", "sps_compiled", "speedup", "compile_s", "compiled_ok",
                  "val_ce_ep1_absdiff", "wall_s_eager", "wall_s_compiled"]].to_string(index=False))
    ok = bool(df["compiled_ok"].all())
    med = float(df["speedup"].median())
    print(f"\nmedian steady-state speed-up {med:.2f}x; max |val CE diff| after epoch 1 "
          f"{df['val_ce_ep1_absdiff'].max():.2e}; all compiled: {ok} -> {root / 'bench_compile.csv'}")
    if ok and med >= args.min_speedup:
        print(f"RECOMMEND: ON (COMPILE=1): {med:.2f}x >= {args.min_speedup}x. Check that the compile time "
              f"(up to {df['compile_s'].max():.0f}s per run) is small next to a run's wall time.")
    else:
        print(f"RECOMMEND: OFF: {'compile fell back to eager' if not ok else f'{med:.2f}x < {args.min_speedup}x'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
