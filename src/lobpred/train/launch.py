"""Run all stock x representation trainings as concurrent subprocesses (SPEC §7).

Each run is a subprocess (`scripts/train.py`), so a crash or OOM kills only that run
and every process resumes from its own `last.pt`. Finished runs (`done.json`) are
skipped. stdout/stderr of each run is appended to `<run_dir>/stdout.log`.

GPUs: with `gpus` (e.g. 4 on a Perlmutter node) each run is pinned to one GPU through
CUDA_VISIBLE_DEVICES, at most `jobs_per_gpu` runs per GPU, new runs go to the least
busy GPU (round-robin when all are equal). Runs start largest training set first
(train-day events from meta/stock_day_stats.parquet) so the long runs do not end up
last. CPU threads per run = cpus / concurrent runs (no oversubscription).

    python -m lobpred.train.launch --runtime perlmutter --gpus auto --jobs-per-gpu 3 --cpus 64
    python -m lobpred.train.launch --runtime colab --jobs 6
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

from ..config import REPO_ROOT, add_config_args, config_from_args
from ..selection import read_stock_list
from .loop import run_dir_for


def status(cfg: dict, stock: str, rep: str, run_dir_fn: Callable = run_dir_for) -> str:
    d = run_dir_fn(cfg, stock, rep)
    if (d / "done.json").exists():
        return "done"
    if (d / "last.pt").exists():
        return "partial"
    return "new"


def run_list(cfg: dict, stocks: list[str] | None = None, reps: list[str] | None = None) -> list[tuple[str, str]]:
    stocks = stocks or read_stock_list(REPO_ROOT / cfg["data"]["stocks_file"])
    reps = reps or cfg["inputs"]["representations"]
    return [(s, r) for s in stocks for r in reps]


def train_sizes(cfg: dict) -> dict[str, int]:
    """Training-day events per stock from the build's stock_day_stats (empty if missing)."""
    import polars as pl

    f = Path(cfg["paths"]["meta"]) / "stock_day_stats.parquet"
    if not f.exists():
        return {}
    st = pl.read_parquet(f).filter(pl.col("day").is_in(cfg["data"]["days"]["train"]))
    return dict(st.group_by("symbol").agg(pl.col("n_events").sum()).iter_rows())


def order_runs(runs: list[tuple[str, str]], sizes: dict[str, int]) -> list[tuple[str, str]]:
    """Largest training set first (stable for equal sizes / unknown stocks)."""
    return sorted(runs, key=lambda r: -sizes.get(r[0], 0))


def detect_gpus(spec: str | int | None) -> list[str]:
    """'auto' -> CUDA_VISIBLE_DEVICES or torch's device count; N -> 0..N-1; 0/None -> []."""
    if spec in (None, 0, "0", "none"):
        return []
    if spec == "auto":
        vis = os.environ.get("CUDA_VISIBLE_DEVICES")
        if vis:
            return [g.strip() for g in vis.split(",") if g.strip()]
        import torch
        return [str(i) for i in range(torch.cuda.device_count())]
    return [str(i) for i in range(int(spec))]


def pick_gpu(gpus: list[str], load: dict[str, int], cap: int) -> str | None:
    """Least-loaded GPU below the cap (first one on ties -> round-robin)."""
    free = [g for g in gpus if load[g] < cap]
    return min(free, key=lambda g: (load[g], gpus.index(g))) if free else None


def available_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def train_cmd(config_path: str, runtime: str, stock: str, rep: str, extra: list[str]) -> list[str]:
    return [sys.executable, str(REPO_ROOT / "scripts" / "train.py"), "--config", config_path,
            "--runtime", runtime, "--stock", stock, "--rep", rep, *extra]


def launch(cfg: dict, config_path: str, runtime: str, runs: list[tuple[str, str]], jobs: int = 1,
           extra: list[str] = (), gpus: list[str] | None = None, jobs_per_gpu: int = 1,
           cpus: int | None = None, poll_s: float = 5.0, log=print,
           cmd_fn: Callable[..., list[str]] = train_cmd,
           run_dir_fn: Callable[[dict, str, str], Path] = run_dir_for) -> list[dict]:
    """Run pending runs; returns one record per started run (run, gpu, start, end, rc).

    cmd_fn / run_dir_fn make it reusable for other per-stock jobs (pooled fine-tuning)."""
    gpus = list(gpus or [])
    capacity = len(gpus) * jobs_per_gpu if gpus else jobs
    status_ = lambda c, st, rp: status(c, st, rp, run_dir_fn)  # noqa: E731
    pending = [r for r in runs if status_(cfg, *r) != "done"]
    threads = max(1, (cpus or available_cpus()) // max(capacity, 1))
    log(f"{len(runs)} runs: {len(runs) - len(pending)} done, "
        f"{sum(status_(cfg, *r) == 'partial' for r in pending)} to resume, "
        f"{sum(status_(cfg, *r) == 'new' for r in pending)} new; {capacity} at a time"
        + (f" on GPUs {gpus} ({jobs_per_gpu} per GPU)" if gpus else "")
        + f", {threads} CPU threads each")
    load = {g: 0 for g in gpus}
    running: dict[tuple[str, str], dict] = {}
    records: list[dict] = []
    t0 = time.time()
    while pending or running:
        while pending and len(running) < capacity:
            gpu = pick_gpu(gpus, load, jobs_per_gpu) if gpus else None
            if gpus and gpu is None:
                break
            stock, rep = pending.pop(0)
            d = run_dir_fn(cfg, stock, rep)
            d.mkdir(parents=True, exist_ok=True)
            fh = open(d / "stdout.log", "a", encoding="utf-8")
            cmd = cmd_fn(config_path, runtime, stock, rep, list(extra))
            env = {**os.environ, "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads)}
            if gpu is not None:
                env["CUDA_VISIBLE_DEVICES"] = gpu
                load[gpu] += 1
            fh.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} gpu={gpu} {' '.join(cmd)}\n")
            fh.flush()
            proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=REPO_ROOT, env=env)
            running[(stock, rep)] = {"run": (stock, rep), "gpu": gpu, "start": time.time(),
                                     "proc": proc, "fh": fh}
            log(f"[start] {stock} {rep}" + (f" on GPU {gpu}" if gpu is not None else ""))
        time.sleep(poll_s)
        for key, r in list(running.items()):
            rc = r["proc"].poll()
            if rc is None:
                continue
            r["fh"].close()
            if r["gpu"] is not None:
                load[r["gpu"]] -= 1
            del running[key]
            rec = {"run": key, "gpu": r["gpu"], "start": r["start"], "end": time.time(), "rc": rc}
            records.append(rec)
            log(f"[{'done' if rc == 0 else f'FAILED rc={rc}'}] {key[0]} {key[1]} "
                f"in {(rec['end'] - rec['start']) / 60:.1f} min  "
                f"({len(records)}/{len(records) + len(running) + len(pending)}; "
                f"elapsed {(time.time() - t0) / 60:.1f} min)")
    failed = [r["run"] for r in records if r["rc"] != 0]
    if failed:
        log(f"{len(failed)} runs failed (see <run_dir>/stdout.log): {failed}")
    return records


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--stocks", nargs="+")
    p.add_argument("--reps", nargs="+")
    p.add_argument("--jobs", type=int, help="concurrent runs without --gpus (default train.concurrent_jobs)")
    p.add_argument("--gpus", default=None, help="'auto' or a GPU count: pin runs to GPUs")
    p.add_argument("--jobs-per-gpu", type=int, default=3)
    p.add_argument("--cpus", type=int, help="CPU cores to share between runs (default: all visible)")
    p.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                   help="flags passed to every scripts/train.py call (e.g. --max-epochs 1)")
    args = p.parse_args(argv)
    cfg = config_from_args(args)
    if args.set:
        args.extra = [x for kv in args.set for x in ("--set", kv)] + list(args.extra)
    runs = order_runs(run_list(cfg, args.stocks, args.reps), train_sizes(cfg))
    recs = launch(cfg, args.config, args.runtime, runs, args.jobs or cfg["train"]["concurrent_jobs"],
                  args.extra, gpus=detect_gpus(args.gpus), jobs_per_gpu=args.jobs_per_gpu,
                  cpus=args.cpus)
    return 1 if any(r["rc"] != 0 for r in recs) else 0


if __name__ == "__main__":
    sys.exit(main())
