"""B2: download missing symbol-months of XNAS.ITCH mbp-10 (one file per symbol-month).

Layout: data/databento/raw/{SYMBOL}/{YYYY-MM}.dbn.zst (timeseries.get_range(path=...)).
A file is complete when it exists without a `.tmp` marker. The marker is written before a
download and removed after it; a leftover marker (interrupted download) means the file is
deleted and fetched again, because get_range refuses to overwrite. Downloads run in a thread
pool, one client per thread, with retries.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

from .common import DATASET, SCHEMA, month_range, raw_file, tmp_marker


def plan_missing(raw_dir: Path, symbols: list[str], months, log: Callable[[str], None] = print
                 ) -> list[tuple[str, str]]:
    """Symbol-months still to fetch; cleans up partial downloads (file + marker)."""
    todo = []
    for s in symbols:
        for m in months:
            f = raw_file(raw_dir, s, m)
            mk = tmp_marker(f)
            if mk.exists():
                log(f"{s} {m}: leftover {mk.name}: deleting the partial file, refetching")
                f.unlink(missing_ok=True)
                mk.unlink()
            if not f.exists():
                todo.append((s, m))
    return todo


def cost(cl, todo: list[tuple[str, str]]) -> tuple[float, int]:
    """(USD, billable bytes) of the missing symbol-months."""
    usd, size = 0.0, 0
    for s, m in todo:
        start, end = month_range(m)
        kw = dict(dataset=DATASET, symbols=[s], schema=SCHEMA, start=start, end=end)
        usd += float(cl.metadata.get_cost(**kw))
        size += int(cl.metadata.get_billable_size(**kw))
    return usd, size


def fetch_all(raw_dir: Path, todo: list[tuple[str, str]], make_client: Callable, workers: int = 6,
              retries: int = 3, log: Callable[[str], None] = print) -> list[tuple[str, str, str]]:
    """Download every (symbol, month); returns failures (symbol, month, error)."""
    local = threading.local()

    def one(s: str, m: str) -> None:
        if not hasattr(local, "cl"):
            local.cl = make_client()
        f = raw_file(raw_dir, s, m)
        f.parent.mkdir(parents=True, exist_ok=True)
        start, end = month_range(m)
        for attempt in range(1, retries + 1):
            mk = tmp_marker(f)
            mk.write_text("downloading", encoding="utf-8")
            f.unlink(missing_ok=True)
            try:
                t0 = time.time()
                local.cl.timeseries.get_range(dataset=DATASET, symbols=[s], schema=SCHEMA, start=start,
                                              end=end, path=str(f))
                mk.unlink()
                log(f"{s} {m}: {f.stat().st_size / 2**20:.1f} MB in {time.time() - t0:.0f}s")
                return
            except Exception as e:                       # noqa: BLE001
                log(f"{s} {m}: attempt {attempt} failed ({e})")
                if attempt == retries:
                    raise
                time.sleep(10 * attempt)

    failed = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(one, s, m): (s, m) for s, m in todo}
        for fu in as_completed(futs):
            if fu.exception():
                failed.append((*futs[fu], str(fu.exception())))
    return failed
