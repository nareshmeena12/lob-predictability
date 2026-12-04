"""Stock selection from one day's census (SPEC §3).

Filters: production symbols (authenticity 'P'), listing market in `market_categories`,
issue classification in `issue_classifications` (common stock), not an ETP, not
halted, regular-hours VWAP >= min_price, at least `min_trades` regular-hours trades.
Then: top `top_n` by regular-hours book messages, deciles of that ranking
(decile 1 = most active), and within each decile the name(s) nearest given
quantiles of log price. Decile d uses quantiles price_quantiles[(d - 1 + i) % len]
for i < per_decile: with one stock per decile, low- and high-priced picks alternate
across deciles (-> spread in relative tick size).
"""

from __future__ import annotations

import numpy as np
import polars as pl


def eligible(census: pl.DataFrame, sel: dict, min_price: float,
             exclude: list[str] = ()) -> pl.DataFrame:
    return census.filter(
        (pl.col("authenticity") == "P")
        & pl.col("market_category").is_in(sel["market_categories"])
        & pl.col("issue_classification").is_in(sel["issue_classifications"])
        & (pl.col("etp_flag") != "Y")
        & ~pl.col("halted")
        & (pl.col("vwap_rth") >= min_price)
        & (pl.col("n_trades_rth") >= sel["min_trades"])
        & ~pl.col("symbol").is_in(list(exclude))
    )


def select_stocks(census: pl.DataFrame, sel: dict, min_price: float,
                  exclude: list[str] = ()) -> pl.DataFrame:
    """Return the selected stocks with decile, quantile target and a reason string."""
    el = eligible(census, sel, min_price, exclude)
    top = el.sort(["n_book_rth", "symbol"], descending=[True, False]).head(sel["top_n"])
    n = top.height
    if n < 10 * sel["per_decile"]:
        raise ValueError(f"only {n} eligible stocks, need {10 * sel['per_decile']}")
    top = top.with_columns(rank=pl.int_range(0, n),
                           decile=(pl.int_range(0, n) * 10 // n + 1).cast(pl.Int32),
                           log_price=pl.col("vwap_rth").log())
    qs = sel["price_quantiles"]
    picks = []
    for d in range(1, 11):
        dq = [qs[(d - 1 + i) % len(qs)] for i in range(sel["per_decile"])]
        g = top.filter(pl.col("decile") == d)
        lp = g["log_price"].to_numpy()
        lo, hi = int(g["n_book_rth"].min()), int(g["n_book_rth"].max())
        taken: set[str] = set()
        for q in dq:
            target = float(np.quantile(lp, q))
            order = np.argsort(np.abs(lp - target), kind="stable")
            for i in order:
                sym = g["symbol"][int(i)]
                if sym not in taken:
                    taken.add(sym)
                    r = g.row(int(i), named=True)
                    picks.append({
                        "symbol": sym, "decile": d, "rank": int(r["rank"]) + 1,
                        "events_per_day": int(r["n_book_rth"]),
                        "events_per_day_all": int(r["n_book_day"]),
                        "price": round(float(r["vwap_rth"]), 4),
                        "relative_tick": round(0.01 / float(r["vwap_rth"]), 6),
                        "price_quantile": q,
                        "reason": (f"decile {d} of top {n} by regular-hours book messages "
                                   f"({lo:,}-{hi:,}); nearest the {q:.2f} log-price quantile "
                                   f"of its decile (${np.exp(target):.2f})"),
                    })
                    break
    return pl.DataFrame(picks)


def decile_candidates(census: pl.DataFrame, sel: dict, min_price: float, decile: int, quantile: float,
                      exclude: list[str] = ()) -> list[dict]:
    """Eligible stocks of one decile (same ranking as select_stocks, computed before
    `exclude` is applied so the deciles do not shift), nearest the `quantile` log-price
    target first, excluding `exclude`."""
    el = eligible(census, sel, min_price)
    top = el.sort(["n_book_rth", "symbol"], descending=[True, False]).head(sel["top_n"])
    n = top.height
    top = top.with_columns(rank=pl.int_range(0, n), decile=(pl.int_range(0, n) * 10 // n + 1).cast(pl.Int32),
                           log_price=pl.col("vwap_rth").log())
    g = top.filter(pl.col("decile") == decile)
    lp = g["log_price"].to_numpy()
    target = float(np.quantile(lp, quantile))
    out = []
    for i in np.argsort(np.abs(lp - target), kind="stable"):
        r = g.row(int(i), named=True)
        if r["symbol"] in exclude:
            continue
        out.append({"symbol": r["symbol"], "decile": decile, "rank": int(r["rank"]) + 1,
                    "events_per_day": int(r["n_book_rth"]), "events_per_day_all": int(r["n_book_day"]),
                    "price": round(float(r["vwap_rth"]), 4),
                    "relative_tick": round(0.01 / float(r["vwap_rth"]), 6), "price_quantile": quantile})
    return out


def read_stock_list(path) -> list[str]:
    """Symbols of a stock-list YAML (data.stocks_file), in file order."""
    import yaml
    from pathlib import Path

    doc = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return [s["symbol"] if isinstance(s, dict) else str(s) for s in doc.get("stocks") or []]
