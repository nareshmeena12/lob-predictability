"""M1 real-data smoke test on the first N MB of one ITCH day (HTTP Range download).

Parses the truncated slice, prints messages/s, R directory size and the type mix,
then rebuilds the book for the 3 most active symbols and runs the §2.5 checks.
The session filter is off (a 30 MB slice is early pre-market), so the checks are
reported, not enforced.

    python scripts/smoke_itch_slice.py --mb 30
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.request
from urllib.parse import quote, urljoin

import numpy as np
import polars as pl

from lobpred.config import add_config_args, config_from_args
from lobpred.itch.book import rebuild_book
from lobpred.itch.parser import run_pass1
from lobpred.itch.validate import validate


def fetch_slice(url: str, dest, n_bytes: int) -> None:
    if dest.exists() and dest.stat().st_size == n_bytes:
        print(f"slice exists: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "lobpred-downloader/0.1",
                                               "Range": f"bytes=0-{n_bytes - 1}"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        assert r.status == 206, f"Range not honoured (status {r.status})"
        while chunk := r.read(1 << 20):
            f.write(chunk)
    print(f"downloaded {dest.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.0f}s")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    add_config_args(p)
    p.add_argument("--file", default="S120825-v50.txt.gz")
    p.add_argument("--mb", type=float, default=30)
    p.add_argument("--n-symbols", type=int, default=3)
    args = p.parse_args(argv)
    cfg = config_from_args(args)
    t_start = time.time()

    n_bytes = int(args.mb * 2**20)
    dest = cfg["paths"]["raw"] / "slice" / f"{args.file.split('.')[0]}.first{int(args.mb)}MB.gz"
    fetch_slice(urljoin(cfg["data"]["itch_base_url"], quote(args.file)), dest, n_bytes)

    run_pass1(dest, None, limit_messages=1000)          # JIT warm-up
    res = run_pass1(dest, None)
    print(f"\npass 1 (count only): {res.n_messages:,} messages in {res.seconds:.2f}s "
          f"= {res.n_messages / res.seconds / 1e6:.2f} M msg/s; truncated={res.truncated}")
    print(f"R directory entries: {res.directory.height:,}")
    print("message types:", dict(sorted(res.type_counts.items(), key=lambda kv: -kv[1])))
    ts_last = None

    sym_of = dict(zip(res.directory["locate"].to_list(), res.directory["symbol"].to_list()))
    top_locs = np.argsort(res.locate_counts)[::-1][: args.n_symbols]
    symbols = [sym_of[int(loc)] for loc in top_locs]
    print("most active:", {s: int(res.locate_counts[loc]) for s, loc in zip(symbols, top_locs)})

    res2 = run_pass1(dest, symbols)
    print(f"pass 1 (keep {len(symbols)}): {res2.seconds:.2f}s, "
          f"live orders in map {res2.extra['live_orders_total']:,}")
    rows = []
    for s in symbols:
        m = res2.msgs[s]
        t0 = time.time()
        snap, cnt = rebuild_book(m)
        dt = time.time() - t0
        ts_last = int(m["ts_ns"].max()) if len(m["ts_ns"]) else ts_last
        print(f"  {s}: {len(m['ts_ns']):,} msgs -> {len(snap['ts_ns']):,} snapshots "
              f"in {dt:.3f}s; tick range {cnt['tick_range']['n_ticks']:,}")
        if len(snap["ts_ns"]):
            i = -1
            print(f"     last top: bid {snap['bid_p'][i, 0] / 1e4:.2f} x {snap['bid_q'][i, 0]}"
                  f" | ask {snap['ask_p'][i, 0] / 1e4:.2f} x {snap['ask_q'][i, 0]}")
        rows.append(validate(s, "2025-12-08 (slice)", cnt, res2.order_checks[s]))
    if ts_last is not None:
        h = ts_last / 3.6e12
        print(f"slice ends at {int(h):02d}:{int(h % 1 * 60):02d} ET")
    with pl.Config(tbl_cols=-1, tbl_width_chars=250, tbl_formatting="ASCII_FULL_CONDENSED"):
        print(pl.DataFrame(rows))
    print(f"wall time {time.time() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
