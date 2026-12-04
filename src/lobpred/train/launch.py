"""Run all stock x representation trainings as concurrent subprocesses (SPEC §7).

Each run is a subprocess (`scripts/train.py`), so a crash or OOM kills only that run
and every process resumes from its own `last.pt`. Finished runs (`done.json`) are
skipped. stdout/stderr of each run is appended to `<run_dir>/stdout.log`.

GPUs: with `gpus` (e.g. 4 on a Perlmutter node) each run is pinned to one GPU through
CUDA_VISIBLE_DEVICES, at most `jobs_per_gpu` runs per GPU, new runs go to the least
busy GPU (round-robin when all are equal). Runs start largest training set first
(train-day events from meta/stock_day_stats.parquet) so the long runs do not end up
last. CPU threads per run = cpus / concurrent runs (no oversubscription).

Sharding (several Slurm jobs on the shared QOS): `--shard i/N` keeps a deterministic,
size-balanced subset of the run list (largest-first greedy assignment to the lightest
shard), so N jobs started with i = 0..N-1 cover every run exactly once. As a second guard
each started run holds `<run_dir>/run.lock` (created atomically, refreshed every poll); a
run whose lock is fresh is skipped, a lock older than `lock_stale_s` (dead job) is taken over.

    python -m lobpred.train.launch --runtime perlmutter --gpus auto --jobs-per-gpu 3 --cpus 64
    python -m lobpred.train.launch --runtime perlmutter --gpus auto --shard 0/2 --cpus 32
    python -m lobpred.train.launch --runtime colab --jobs 6
    python -m lobpred.train.launch --runtime perlmutter --gpus auto --window W2   # rolling window
"""

from __future__ import annotations

import argparse
import json
import os
import socket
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


def parse_shard(spec: str | None) -> tuple[int, int] | None:
    """'1/2' -> (1, 2); None -> None."""
    if not spec:
        return None
    i, _, n = str(spec).partition("/")
    i, n = int(i), int(n)
    if not (n >= 1 and 0 <= i < n):
        raise ValueError(f"--shard must be i/N with 0 <= i < N, got {spec!r}")
    return i, n


def shard_runs(runs: list[tuple[str, str]], sizes: dict[str, int], i: int, n: int) -> list[tuple[str, str]]:
    """Runs of shard i of n: largest training set first, each run to the shard with the smallest
    total so far (ties: fewer runs, then lower index). Depends only on (runs, sizes), so every
    job computes the same partition. Unknown sizes count as 1 (balance by number of runs)."""
    order = sorted(runs, key=lambda r: (-sizes.get(r[0], 0), r[0], r[1]))
    load, count = [0] * n, [0] * n
    mine = []
    for r in order:
        k = min(range(n), key=lambda j: (load[j], count[j], j))
        load[k] += max(sizes.get(r[0], 0), 1)
        count[k] += 1
        if k == i:
            mine.append(r)
    return mine


class RunLock:
    """`<run_dir>/run.lock`: atomic create, heartbeat by mtime, stale locks taken over."""

    def __init__(self, run_dir: Path, stale_s: float = 600.0):
        self.path = Path(run_dir) / "run.lock"
        self.stale_s = stale_s
        self.held = False

    def owner(self) -> str:
        try:
            return self.path.read_text(encoding="utf-8").strip()
        except OSError:
            return "?"

    def acquire(self) -> bool:
        if self.path.exists():
            try:
                age = time.time() - self.path.stat().st_mtime
            except FileNotFoundError:
                age = None
            if age is not None and age < self.stale_s:
                return False
            if age is not None:                 # stale: move it aside atomically (one winner)
                try:
                    os.replace(self.path, self.path.with_name(f"run.lock.stale.{os.getpid()}"))
                except OSError:
                    return False
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps({"host": socket.gethostname(), "pid": os.getpid(),
                                "slurm_job": os.environ.get("SLURM_JOB_ID"),
                                "time": time.strftime("%Y-%m-%d %H:%M:%S")}))
        self.held = True
        return True

    def heartbeat(self) -> None:
        if self.held:
            try:
                os.utime(self.path)
            except OSError:
                pass

    def release(self) -> None:
        if self.held:
            self.path.unlink(missing_ok=True)
            self.held = False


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
           run_dir_fn: Callable[[dict, str, str], Path] = run_dir_for,
           lock_stale_s: float = 600.0) -> list[dict]:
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
    try:
        _loop(cfg, config_path, runtime, pending, running, records, capacity, gpus, load,
              jobs_per_gpu, threads, extra, poll_s, log, cmd_fn, run_dir_fn, lock_stale_s, t0)
    finally:
        for r in running.values():               # interrupted: free the locks, children die with us
            r["lock"].release()
    failed = [r["run"] for r in records if r["rc"] != 0]
    if failed:
        log(f"{len(failed)} runs failed (see <run_dir>/stdout.log): {failed}")
    return records


def _loop(cfg, config_path, runtime, pending, running, records, capacity, gpus, load, jobs_per_gpu,
          threads, extra, poll_s, log, cmd_fn, run_dir_fn, lock_stale_s, t0) -> None:
    while pending or running:
        while pending and len(running) < capacity:
            gpu = pick_gpu(gpus, load, jobs_per_gpu) if gpus else None
            if gpus and gpu is None:
                break
            stock, rep = pending.pop(0)
            d = run_dir_fn(cfg, stock, rep)
            d.mkdir(parents=True, exist_ok=True)
            lock = RunLock(d, lock_stale_s)
            if (d / "done.json").exists():
                continue
            if not lock.acquire():
                log(f"[skip] {stock} {rep}: locked by another job ({lock.owner()})")
                continue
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
                                     "proc": proc, "fh": fh, "lock": lock}
            log(f"[start] {stock} {rep}" + (f" on GPU {gpu}" if gpu is not None else ""))
        if not running and not pending:
            break
        time.sleep(poll_s)
        for key, r in list(running.items()):
            rc = r["proc"].poll()
            if rc is None:
                r["lock"].heartbeat()
                continue
            r["fh"].close()
            r["lock"].release()
            if r["gpu"] is not None:
                load[r["gpu"]] -= 1
            del running[key]
            rec = {"run": key, "gpu": r["gpu"], "start": r["start"], "end": time.time(), "rc": rc}
            records.append(rec)
            log(f"[{'done' if rc == 0 else f'FAILED rc={rc}'}] {key[0]} {key[1]} "
                f"in {(rec['end'] - rec['start']) / 60:.1f} min  "
                f"({len(records)}/{len(records) + len(running) + len(pending)}; "
                f"elapsed {(time.time() - t0) / 60:.1f} min)")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--stocks", nargs="+")
    p.add_argument("--reps", nargs="+")
    p.add_argument("--jobs", type=int, help="concurrent runs without --gpus (default train.concurrent_jobs)")
    p.add_argument("--gpus", default=None, help="'auto' or a GPU count: pin runs to GPUs")
    p.add_argument("--jobs-per-gpu", type=int, default=3)
    p.add_argument("--cpus", type=int, help="CPU cores to share between runs (default: all visible)")
    p.add_argument("--shard", help="i/N: run only shard i of N (deterministic, size-balanced)")
    p.add_argument("--lock-stale-min", type=float, default=10.0,
                   help="a run lock not refreshed for this long belongs to a dead job")
    p.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                   help="flags passed to every scripts/train.py call (e.g. --max-epochs 1)")
    args = p.parse_args(argv)
    cfg = config_from_args(args)
    if args.set:
        args.extra = [x for kv in args.set for x in ("--set", kv)] + list(args.extra)
    if args.window:                              # every run trains on the window's days
        args.extra = ["--window", args.window] + list(args.extra)
        print(f"window {args.window}: days {cfg['data']['days']}, runs in {cfg['paths']['runs']}", flush=True)
    sizes = train_sizes(cfg)
    runs = order_runs(run_list(cfg, args.stocks, args.reps), sizes)
    shard = parse_shard(args.shard)
    if shard:
        runs = shard_runs(runs, sizes, *shard)
        print(f"shard {shard[0]}/{shard[1]}: {len(runs)} runs, {sum(sizes.get(s, 0) for s, _ in runs):,} "
              f"training-day events: {runs}", flush=True)
    recs = launch(cfg, args.config, args.runtime, runs, args.jobs or cfg["train"]["concurrent_jobs"],
                  args.extra, gpus=detect_gpus(args.gpus), jobs_per_gpu=args.jobs_per_gpu,
                  cpus=args.cpus, lock_stale_s=args.lock_stale_min * 60)
    return 1 if any(r["rc"] != 0 for r in recs) else 0


if __name__ == "__main__":
    sys.exit(main())
