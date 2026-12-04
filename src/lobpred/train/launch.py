"""Run all stock x representation trainings, N at a time on one GPU (SPEC §7).

Each run is a subprocess (`scripts/train.py`), so a crash or OOM kills only that run
and every process resumes from its own `last.pt`. Finished runs (`done.json`) are
skipped. stdout/stderr of each run is appended to `<run_dir>/stdout.log`.

    python -m lobpred.train.launch --runtime colab --jobs 6
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from ..config import REPO_ROOT, add_config_args, config_from_args
from ..selection import read_stock_list
from .loop import run_dir_for


def status(cfg: dict, stock: str, rep: str) -> str:
    d = run_dir_for(cfg, stock, rep)
    if (d / "done.json").exists():
        return "done"
    if (d / "last.pt").exists():
        return "partial"
    return "new"


def run_list(cfg: dict, stocks: list[str] | None = None, reps: list[str] | None = None) -> list[tuple[str, str]]:
    stocks = stocks or read_stock_list(REPO_ROOT / cfg["data"]["stocks_file"])
    reps = reps or cfg["inputs"]["representations"]
    return [(s, r) for s in stocks for r in reps]


def launch(cfg: dict, config_path: str, runtime: str, runs: list[tuple[str, str]], jobs: int,
           extra: list[str] = (), poll_s: float = 5.0, log=print) -> dict[tuple[str, str], int]:
    """Run pending runs with at most `jobs` concurrent subprocesses; returns exit codes."""
    pending = [r for r in runs if status(cfg, *r) != "done"]
    log(f"{len(runs)} runs: {len(runs) - len(pending)} done, "
        f"{sum(status(cfg, *r) == 'partial' for r in pending)} to resume, "
        f"{sum(status(cfg, *r) == 'new' for r in pending)} new; {jobs} at a time")
    running: dict[tuple[str, str], tuple[subprocess.Popen, object, float]] = {}
    codes: dict[tuple[str, str], int] = {}
    t0 = time.time()
    threads = max(1, (os.cpu_count() or 1) // max(jobs, 1))   # no CPU oversubscription
    while pending or running:
        while pending and len(running) < jobs:
            stock, rep = pending.pop(0)
            d = run_dir_for(cfg, stock, rep)
            d.mkdir(parents=True, exist_ok=True)
            fh = open(d / "stdout.log", "a", encoding="utf-8")
            cmd = [sys.executable, str(REPO_ROOT / "scripts" / "train.py"), "--config", config_path,
                   "--runtime", runtime, "--stock", stock, "--rep", rep, *extra]
            fh.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
            fh.flush()
            env = {**os.environ, "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads)}
            running[(stock, rep)] = (subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                                      cwd=REPO_ROOT, env=env), fh, time.time())
            log(f"[start] {stock} {rep}")
        time.sleep(poll_s)
        for key, (p, fh, ts) in list(running.items()):
            rc = p.poll()
            if rc is None:
                continue
            fh.close()
            codes[key] = rc
            del running[key]
            log(f"[{'done' if rc == 0 else f'FAILED rc={rc}'}] {key[0]} {key[1]} "
                f"in {(time.time() - ts) / 60:.1f} min  ({len(codes)}/{len(codes) + len(running) + len(pending)}; "
                f"elapsed {(time.time() - t0) / 60:.1f} min)")
    failed = [k for k, c in codes.items() if c != 0]
    if failed:
        log(f"{len(failed)} runs failed (see <run_dir>/stdout.log): {failed}")
    return codes


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--stocks", nargs="+")
    p.add_argument("--reps", nargs="+")
    p.add_argument("--jobs", type=int, help="concurrent runs (default train.concurrent_jobs)")
    p.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                   help="flags passed to every scripts/train.py call (e.g. --max-epochs 1)")
    args = p.parse_args(argv)
    cfg = config_from_args(args)
    if args.set:
        args.extra = [x for kv in args.set for x in ("--set", kv)] + list(args.extra)
    codes = launch(cfg, args.config, args.runtime, run_list(cfg, args.stocks, args.reps),
                   args.jobs or cfg["train"]["concurrent_jobs"], args.extra)
    return 1 if any(c != 0 for c in codes.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
