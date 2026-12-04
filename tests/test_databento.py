"""Part B (Databento): stock list, fetch planning, mbp-10 conversion, windows, cross-check."""

import numpy as np
import polars as pl
import pytest

from lobpred.databento.common import month_range
from lobpred.databento.stocks import build_list

SEL = {"market_categories": ["Q"], "issue_classifications": ["C"], "min_trades": 1, "top_n": 40,
       "price_quantiles": [0.25, 0.75]}


def census():
    n = 40
    return pl.DataFrame({"symbol": [f"S{i:02d}" for i in range(n)], "authenticity": ["P"] * n,
                         "market_category": ["Q"] * n, "issue_classification": ["C"] * n,
                         "etp_flag": ["N"] * n, "halted": [False] * n, "vwap_rth": np.linspace(10, 400, n),
                         "n_trades_rth": [1000] * n, "n_book_rth": np.arange(n, 0, -1) * 1000,
                         "n_book_day": np.arange(n, 0, -1) * 1200})


class FakeMeta:
    def __init__(self, missing):
        self.missing = missing           # {symbol: months without data or "error"}

    def get_record_count(self, dataset, symbols, schema, start, end):
        s, m = symbols[0], start[:7]
        if self.missing.get(s) == "error":
            raise RuntimeError("422 symbology_invalid_request")
        return 0 if m in self.missing.get(s, ()) else 100


class FakeClient:
    def __init__(self, missing):
        self.metadata = FakeMeta(missing)


def test_month_range():
    assert month_range("2025-11") == ("2025-11-03", "2025-12-01")
    assert month_range("2025-12") == ("2025-12-01", "2026-01-01")
    assert month_range("2026-04") == ("2026-04-01", "2026-05-01")


def test_replacement_same_decile_and_side():
    c = census()                                             # decile 8 = ranks 28..31 (S28..S31)
    entries = [{"symbol": "S29", "decile": 8, "price_quantile": 0.25},
               {"symbol": "S02", "decile": 1, "price_quantile": 0.75}]
    stocks, cov = build_list(entries, c, SEL, 5.0, FakeClient({"S29": ["2026-03", "2026-04"], "S28": "error"}),
                             log=lambda m: None)
    assert stocks[1]["symbol"] == "S02"
    new = stocks[0]
    assert new["decile"] == 8 and new["price_quantile"] == 0.25 and new["replaces"] == "S29"
    assert new["symbol"] not in ("S28", "S29") and new["symbol"] in ("S30", "S31")
    assert "2026-03" in new["reason"]
    assert {r["symbol"]: r["complete"] for r in cov}["S28"] is False     # API error = no data


def test_fetch_plan_and_partial_refetch(tmp_path, monkeypatch):
    from lobpred.databento.common import raw_file, tmp_marker
    from lobpred.databento.fetch import fetch_all, plan_missing
    done = raw_file(tmp_path, "AAA", "2025-11")
    done.parent.mkdir(parents=True)
    done.write_bytes(b"ok")
    part = raw_file(tmp_path, "AAA", "2025-12")
    part.write_bytes(b"half")
    tmp_marker(part).write_text("downloading")
    todo = plan_missing(tmp_path, ["AAA"], ["2025-11", "2025-12"], log=lambda m: None)
    assert todo == [("AAA", "2025-12")] and not part.exists() and not tmp_marker(part).exists()

    calls = []

    class TS:
        def get_range(self, dataset, symbols, schema, start, end, path):
            calls.append((symbols[0], start, end))
            if len(calls) == 1:
                raise RuntimeError("timeout")             # first attempt fails, retried
            assert not __import__("pathlib").Path(path).exists()
            __import__("pathlib").Path(path).write_bytes(b"data")

    class C:
        timeseries = TS()

    import lobpred.databento.fetch as F
    monkeypatch.setattr(F.time, "sleep", lambda s: None)
    failed = fetch_all(tmp_path, todo, C, workers=2, log=lambda m: None)
    assert failed == [] and part.read_bytes() == b"data" and not tmp_marker(part).exists()
    assert calls[-1] == ("AAA", "2025-12-01", "2026-01-01")
