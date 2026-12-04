"""Book validation checks (SPEC §2.5): build a report row per stock-day, raise on failure.

1 best bid < best ask in the session (crossed must be 0; locked is logged)
2 executions never exceed resting shares; no level ever goes negative; no sub-penny
  price >= $1 (sub-penny stubs below $1 are legal, floored to the cent, and logged)
3 X/D/U/E/C refer to live orders (unknown refs) and cancels never exceed resting shares
4 executed resting orders sit at their own side's best price (pre-event)
5 live orders at end of day == adds - removed (bookkeeping identity)
6 visual spot check: `plot_spot_check`
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl


class BookValidationError(RuntimeError):
    pass


def validate(symbol: str, day: str, counters: dict, order_checks: dict) -> dict:
    s = counters["session"]
    oc = order_checks
    row = {
        "symbol": symbol, "day": day,
        "events_session": s["events"], "snapshots": s["snapshots"],
        "crossed": s["crossed"], "locked": s["locked"],
        "neg_level": counters["all_day"]["neg_level"],
        "subpenny": counters["all_day"]["subpenny"],
        "subpenny_lt1": counters["all_day"].get("subpenny_lt1", 0),   # info only
        "exec_not_best": s["exec_not_best"],
        "unknown_ref": oc["unknown_ref"], "bad_exec": oc["bad_exec"],
        "bad_cancel": oc["bad_cancel"],
        "live_expected": oc["adds"] - oc["removed"], "live_actual": oc["live_actual"],
    }
    fails = [k for k in ("crossed", "neg_level", "subpenny", "exec_not_best", "unknown_ref",
                         "bad_exec", "bad_cancel") if row[k] != 0]
    if row["live_expected"] != row["live_actual"]:
        fails.append("live_orders")
    row["failed"] = ",".join(fails)
    row["ok"] = not fails
    return row


def assert_ok(rows: list[dict]) -> None:
    bad = [r for r in rows if not r["ok"]]
    if bad:
        msg = "; ".join(f"{r['symbol']} {r['day']}: {r['failed']}" for r in bad)
        raise BookValidationError(f"book validation failed for {len(bad)} stock-days: {msg}")


def write_report(rows: list[dict], path: str | Path) -> pl.DataFrame:
    df = pl.DataFrame(rows)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path)
    return df


def plot_spot_check(snap: dict, trades_ts: np.ndarray, trades_px: np.ndarray, symbol: str,
                    t0_ns: int, t1_ns: int, out_png: str | Path) -> None:
    """Check 6: best bid/ask step lines and trade prices over [t0, t1)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = (snap["ts_ns"] >= t0_ns) & (snap["ts_ns"] < t1_ns)
    tm = (trades_ts >= t0_ns) & (trades_ts < t1_ns)
    h = lambda x: x / 3.6e12  # noqa: E731  ns -> hours
    fig, ax = plt.subplots(figsize=(12, 4))
    px = lambda a: np.where(a > 0, a / 1e4, np.nan)  # noqa: E731  empty side -> gap
    ax.step(h(snap["ts_ns"][m]), px(snap["bid_p"][m, 0]), where="post", lw=0.6, label="bid")
    ax.step(h(snap["ts_ns"][m]), px(snap["ask_p"][m, 0]), where="post", lw=0.6, label="ask")
    ax.scatter(h(trades_ts[tm]), trades_px[tm] / 1e4, s=2, c="k", label="trades")
    ax.set(title=symbol, xlabel="hour (ET)", ylabel="price")
    ax.legend()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=120, bbox_inches="tight")
    plt.close(fig)
