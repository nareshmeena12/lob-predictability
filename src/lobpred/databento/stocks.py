"""B1: Databento stock list = the ITCH study's 20 stocks, each checked for data in every month.

Coverage per stock and month: metadata.get_record_count(schema="trades"); any API error
(e.g. 422 symbology_invalid_request) counts as no data. A stock without data in some month is
replaced by the next eligible stock of the 2025-12-08 census in the same decile and on the
same price side (the stock's price quantile), ordered by distance to that quantile's
log-price target, that has data in all months (selection.decile_candidates).
"""

from __future__ import annotations

from typing import Callable

import polars as pl

from ..selection import decile_candidates
from .common import DATASET, MONTHS, month_range


def record_count(cl, symbol: str, month: str, schema: str = "trades") -> int:
    start, end = month_range(month)
    try:
        return int(cl.metadata.get_record_count(dataset=DATASET, symbols=[symbol], schema=schema,
                                                start=start, end=end))
    except Exception:                       # noqa: BLE001  (422 symbology_invalid_request etc.)
        return 0


def coverage(cl, symbol: str, months=MONTHS) -> dict[str, int]:
    return {m: record_count(cl, symbol, m) for m in months}


def build_list(entries: list[dict], census: pl.DataFrame, sel: dict, min_price: float, cl,
               months=MONTHS, log: Callable[[str], None] = print) -> tuple[list[dict], list[dict]]:
    """(new stock entries, coverage rows). Entries are stocks_full.yaml dicts (symbol, decile,
    price_quantile, ...); replacements keep the slot (decile, quantile) and get a reason."""
    out, rows = [], []
    taken = {e["symbol"] for e in entries}
    for e in entries:
        cov = coverage(cl, e["symbol"], months)
        rows.append({"symbol": e["symbol"], **cov, "complete": all(cov.values())})
        if all(cov.values()):
            out.append(dict(e))
            continue
        missing = [m for m, n in cov.items() if not n]
        log(f"{e['symbol']}: no trades in {missing}; looking for a replacement "
            f"(decile {e['decile']}, quantile {e['price_quantile']})")
        for cand in decile_candidates(census, sel, min_price, int(e["decile"]), float(e["price_quantile"]),
                                      exclude=sorted(taken)):
            c = coverage(cl, cand["symbol"], months)
            rows.append({"symbol": cand["symbol"], **c, "complete": all(c.values())})
            if all(c.values()):
                taken.add(cand["symbol"])
                cand["reason"] = (f"replaces {e['symbol']} (no Databento {DATASET} trades in {', '.join(missing)}); "
                                  f"next eligible stock of decile {e['decile']} nearest the "
                                  f"{float(e['price_quantile']):.2f} log-price quantile with data in all "
                                  f"{len(months)} months")
                cand["replaces"] = e["symbol"]
                log(f"  -> {cand['symbol']} ({cand['reason']})")
                out.append(cand)
                break
            log(f"  candidate {cand['symbol']}: incomplete {[m for m, n in c.items() if not n]}")
        else:
            raise RuntimeError(f"no replacement with full coverage for {e['symbol']}")
    return out, rows
