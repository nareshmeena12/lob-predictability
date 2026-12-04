"""Synthetic stock-day snapshot files in the SPEC §2.3 schema, for feature/training tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from lobpred.build import hhmm_ns


def synth_day(n: int, seed: int, price_scale: float = 1.0, size_scale: float = 1.0,
              start: str = "10:00", dt_ns: int = 50_000_000) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    bid1 = 2000 + np.cumsum(rng.choice([-1, 0, 0, 0, 1], n))                  # cents
    spread = rng.choice([1, 1, 1, 2, 3], n)
    cols = {}
    for side, sign, best in (("bid", -1, bid1), ("ask", 1, bid1 + spread)):
        gaps = rng.choice([1, 1, 1, 2, 4], (n, 10))
        gaps[:, 0] = 0
        px = best[:, None] + sign * np.cumsum(gaps, axis=1)
        q = rng.integers(1, 1000, (n, 10))
        cols[f"{side}_p"] = (px * 100 * price_scale).astype(np.int64)
        cols[f"{side}_q"] = (q * size_scale).astype(np.int32)
    ts = hhmm_ns(start) + np.arange(n, dtype=np.int64) * dt_ns
    ts[5::97] = ts[4::97][: ts[5::97].size]                                   # duplicate timestamps
    data = {"ts_ns": ts, "etype": np.ones(n, np.int8), "eside": np.ones(n, np.int8),
            "eprice": cols["bid_p"][:, 0], "eshares": np.ones(n, np.int32)}
    for c in ("ask_p", "ask_q", "bid_p", "bid_q"):
        for lv in range(10):
            data[f"{c}_{lv + 1}"] = cols[c][:, lv]
    df = pl.DataFrame(data)
    # one crossed and one one-sided state (dropped by preprocessing)
    df = df.with_columns(
        pl.when(pl.int_range(pl.len()) == 7).then(pl.col("ask_p_1") - 10_000)
        .otherwise(pl.col("bid_p_1")).alias("bid_p_1"),
        pl.when(pl.int_range(pl.len()) == 11).then(0).otherwise(pl.col("ask_p_1")).alias("ask_p_1"))
    return df


def write_books(books_dir: Path, stock: str, days: list[str], n: int = 800, seed: int = 0,
                overrides: dict[str, dict] | None = None) -> None:
    for i, d in enumerate(days):
        kw = (overrides or {}).get(d, {})
        f = Path(books_dir) / stock / f"{d}.parquet"
        f.parent.mkdir(parents=True, exist_ok=True)
        synth_day(n, seed + i, **kw).write_parquet(f)
