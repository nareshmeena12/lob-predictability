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


# ------------------------------------------------------------------ B3 conversion
def utc(s):
    return np.datetime64(s, "ns").astype(np.int64)


def test_utc_to_et_across_dst():
    from lobpred.databento.convert import utc_to_et
    H = 3600 * 10**9
    ts = np.array([utc("2025-10-31T13:30"), utc("2025-11-03T14:30"),        # EDT, then EST after 11-02
                   utc("2026-03-06T14:30"), utc("2026-03-09T13:30"),        # EST, then EDT after 03-08
                   utc("2026-03-08T06:59:59"), utc("2026-03-08T07:00"),    # 01:59:59 EST -> 03:00 EDT
                   utc("2025-11-02T05:30"), utc("2025-11-02T06:30"),       # 01:30 EDT, 01:30 EST
                   utc("2025-12-09T04:30")])                               # 23:30 ET on the previous day
    day, tod = utc_to_et(ts)
    assert [str(d) for d in day[:4]] == ["2025-10-31", "2025-11-03", "2026-03-06", "2026-03-09"]
    assert np.all(tod[:4] == int(9.5 * H))
    assert tod[4] == 2 * H - 10**9 and tod[5] == 3 * H
    assert tod[6] == tod[7] == int(1.5 * H)
    assert str(day[8]) == "2025-12-08" and tod[8] == int(23.5 * H)


def mbp(rows):
    """rows: dicts with ts (UTC str), action, side, flags, price, size, bid/ask levels as lists of (px $, sz)."""
    import databento_dbn as d
    dt = np.dtype([(n, t) for n, t in d.MBP10Msg._dtypes])
    a = np.zeros(len(rows), dt)
    for i, r in enumerate(rows):
        a["ts_event"][i] = utc(r["ts"])
        a["action"][i], a["side"][i] = r.get("action", b"A"), r.get("side", b"B")
        a["flags"][i] = r.get("flags", 128)
        a["price"][i] = int(round(r.get("price", 100.0) * 1e9))
        a["size"][i] = r.get("size", 1)
        for side in ("bid", "ask"):
            lv = r.get(side, [])
            for j in range(10):
                px, sz = lv[j] if j < len(lv) else (None, 0)
                a[f"{side}_px_{j:02d}"][i] = np.iinfo(np.int64).max if px is None else int(round(px * 1e9))
                a[f"{side}_sz_{j:02d}"][i] = sz
    return a


BOOK = {"bid": [(99.99, 100), (99.98, 50)], "ask": [(100.01, 80)]}


def test_records_to_events_packets_and_trades():
    from lobpred.databento.convert import records_to_events
    t = "2025-12-08T15:00:00"
    rec = mbp([
        {"ts": t, **BOOK},                                                       # first state: event
        {"ts": "2025-12-08T15:00:01", "action": b"T", "side": b"A", **BOOK},     # trade, book unchanged
        {"ts": "2025-12-08T15:00:02", "flags": 0, "bid": [(99.99, 40)], "ask": BOOK["ask"]},  # mid-packet
        {"ts": "2025-12-08T15:00:02", "action": b"C", "bid": [(99.99, 40), (99.98, 50)], "ask": BOOK["ask"]},
        {"ts": "2025-12-08T15:00:03", "action": b"M", "side": b"A", "bid": [(99.99, 40), (99.98, 50)],
         "ask": [(100.02, 80)], "price": 100.02},
    ])
    ev, prev, tr = records_to_events(rec, None)
    assert ev["book"].shape == (3, 40) and list(ev["etype"]) == [1, 3, 5] and list(ev["eside"]) == [1, 1, -1]
    assert ev["book"][0, 0] == 1_000_100 and ev["book"][0, 20] == 999_900 and ev["book"][0, 21] == 999_800
    assert ev["book"][0, 1] == 0 and ev["book"][0, 10] == 80             # empty ask level 2 -> 0
    assert ev["book"][1, 30] == 40 and ev["eprice"][2] == 1_000_200
    assert tr["size"].tolist() == [1]
    # chunk boundary: the next chunk starting with an unchanged state emits nothing
    ev2, _, _ = records_to_events(rec[-1:], prev)
    assert ev2["book"].shape[0] == 0


def test_convert_month_end_to_end(tmp_path):
    from lobpred.databento.convert import aggregate, convert_month
    from lobpred.features.dataset import load_day
    rows = []
    for day, n in (("2025-12-08", 400), ("2025-12-09", 300)):        # 15:00 UTC = 10:00 EST
        for k in range(n):
            ts = np.datetime64(f"{day}T15:00:00") + np.timedelta64(k * 10, "s")
            rows.append({"ts": str(ts), "bid": [(99.99, 100 + k % 7)], "ask": [(100.01, 80 + k % 5)]})
        rows.append({"ts": f"{day}T13:00:00", "bid": [(99.0, 1)], "ask": [(99.5, 1)]})   # 08:00: pre-session
    rows.sort(key=lambda r: r["ts"])
    rec = mbp(rows)
    chunks = [rec[:250], rec[250:500], rec[500:]]                         # days straddle chunks
    job = {"symbol": "AAA", "month": "2025-12", "raw": tmp_path / "x.dbn.zst", "books": tmp_path / "books",
           "meta": tmp_path / "meta", "session": {"start": "09:40", "end": "15:50", "half_day_end": "12:50"},
           "half_days": [], "halt_gap_s": 300}
    res = convert_month(job, reader=lambda p: iter(chunks))
    assert res["days"] == ["2025-12-08", "2025-12-09"] and res["n_records"] == len(rows)
    b = load_day(tmp_path / "books", "AAA", "2025-12-08", (9 * 3600 * 10**9 + 40 * 60 * 10**9, 15 * 3600 * 10**9 + 50 * 60 * 10**9), 10)
    assert b["ts_ns"].size > 300 and b["ts_ns"][0] >= 10 * 3600 * 10**9 and b["bid_p"][0, 0] == 999_900
    agg = aggregate(tmp_path / "meta")
    st = agg["stats"].set_index("day")
    assert {"updates_per_price_change", "spread_mean_ticks", "share_time_spread_1tick", "relative_tick",
            "n_events"} <= set(st.columns)
    assert st.loc["2025-12-08", "spread_mean_ticks"] == pytest.approx(2.0)
    v = agg["validation"].set_index("day")
    # events only 10:00-11:07 / 10:00-10:50 then nothing until 15:50: a long gap -> halted
    assert v["halted"].all() and v["max_gap_s"].min() > 300
    assert convert_month(job, reader=lambda p: (_ for _ in ()).throw(AssertionError("reread"))) == res


def test_crosscheck_alignment():
    from lobpred.databento.crosscheck import compare_books

    def book(ts, bid, ask):
        n = len(ts)
        b = {"ts_ns": np.array(ts, np.int64), "ask_q": np.ones((n, 10), np.int32), "bid_q": np.ones((n, 10), np.int32)}
        b["bid_p"] = np.repeat(np.array(bid, np.int64)[:, None], 10, 1) - np.arange(10) * 100
        b["ask_p"] = np.repeat(np.array(ask, np.int64)[:, None], 10, 1) + np.arange(10) * 100
        return b
    itch = book([10, 20, 30, 40], [100, 100, 200, 200], [300, 400, 400, 500])
    dbn = book([10, 20, 35, 40], [100, 100, 200, 200], [300, 400, 400, 500])   # 30 lags to 35
    r = compare_books(itch, dbn)
    assert r["best_agree"] == pytest.approx(0.75) and r["top10_agree"] == pytest.approx(0.75)
    assert r["event_ratio"] == 1 and r["mid_change_ratio"] == 1 and r["n_compared"] == 4


# ------------------------------------------------------------------ B5 windows
def test_paper_windows():
    from lobpred.databento.windows import calendar_days, paper_windows
    days = calendar_days()
    assert len(days) == 123 and "2025-11-27" not in days and days[0] == "2025-11-03" and days[-1] == "2026-04-30"
    w = paper_windows(days)
    assert list(w) == ["W1", "W2", "W3", "W4", "W5"] and [v["phase2"] for v in w.values()] == [False] * 4 + [True]
    for v in w.values():
        assert len(v["train"]) == 15 and len(v["val"]) == 5 and len(v["test"]) == 5
        blk = sorted(v["train"] + v["val"])
        assert days.index(blk[-1]) - days.index(blk[0]) == 19                # 20 consecutive trading days
        assert days.index(v["test"][0]) == days.index(blk[-1]) + 1            # test = the next 5 days
        assert not set(v["test"]) & set(blk)
    assert w["W1"]["train"][0] == "2025-11-03" or w["W1"]["val"][0] == "2025-11-03"
    assert w["W5"]["test"][-1] == "2026-04-30"
    assert paper_windows(days) == w                                           # seeded


def test_databento_config():
    from lobpred.config import load_config
    c = load_config("configs/databento.yaml")
    assert c["plan"] == "databento" and c["train"]["train_downsample"] == 10
    assert c["data"]["days"] == {k: c["windows"]["W5"][k] for k in ("train", "val", "test")}
    assert str(c["paths"]["books"]).replace("\\", "/").endswith("data/databento/books")
    w2, w5 = load_config("configs/databento.yaml", window="W2"), load_config("configs/databento.yaml", window="W5")
    assert not w2["pooled"]["enabled"] and not w2["tsfm"]["enabled"]
    assert w5["pooled"]["enabled"] and w5["tsfm"]["enabled"] and w5["paths"]["runs"].parent.name == "W5"


# ------------------------------------------------------------------ B6 comparison
def test_compare_studies(tmp_path):
    import pandas as pd
    from lobpred.eval.compare import fig_compare, merge_studies
    H = [10, 20, 30, 50, 100, 200, 300, 500, 1000]
    s = ["AAA", "BBB", "CCC", "DDD"]
    itch = pd.DataFrame({"stock": s, "horizon_median": [0, 20, 100, 300], "horizon_min": [0, 10, 50, 200],
                         "horizon_max": [10, 30, 200, 500], **{f"dCE%_{r}_h10": [0.1, 1, 3, 8] for r in
                                                             ("deepLOB", "deepOF", "deepVOL")}})
    dbn = itch.assign(horizon_median=[10, 30, 50, 500]).iloc[1:].copy()
    dbn.loc[:, "stock"] = ["BBB", "CCC", "EEE"]
    m = merge_studies(itch, dbn)
    assert m["stock"].tolist() == ["BBB", "CCC"] and "itch_horizon_median" in m and "dbn_dCE%_deepOF_h10" in m
    out, rho = fig_compare(merge_studies(itch, itch.assign(horizon_median=[10, 30, 50, 500])), H,
                           tmp_path / "f.png")
    assert out.stat().st_size > 10_000 and rho["horizon"][0] == pytest.approx(1.0)


def test_budget_estimate():
    import pandas as pd
    from lobpred.databento.budget import DEFAULTS, estimate
    st = pd.DataFrame({"symbol": ["A"] * 3 + ["B"] * 3, "day": ["d1", "d2", "d3"] * 2,
                       "n_events": [1_000_000] * 3 + [100_000] * 3})
    w = {"W1": {"train": ["d1"], "val": ["d2"], "test": ["d3"]}}
    m = {**DEFAULTS, "samples_per_s": 1000.0, "epochs": 10.0, "predict_events_per_s": 1e5, "forecasts_per_s": 10.0}
    df = estimate(st, w, 3, 10, 10, m, jobs_per_gpu=3, n_tsfm_variants=2, n_origins=2000).set_index("symbol")
    # A: (1e6/10 + 1e6/10) * 10 epochs / 1000 + 1e6 / 1e5 = 2010 s
    assert df.loc["A", "run_hours"] == pytest.approx(2010 / 3600)
    assert df.loc["A", "gpu_hours"] == pytest.approx(2010 / 3600)            # 3 reps / 3 per GPU
    assert df.loc["tsfm", "gpu_hours"] == pytest.approx(2 * 2 * 2 * 2000 / 10 / 3600)


def test_time_weighted_and_episodes():
    import pandas as pd
    from lobpred.databento.crosscheck import classify, mismatch_episodes, time_weighted

    def book(ts, bid):
        n = len(ts)
        b = {"ts_ns": np.array(ts, np.int64), "ask_q": np.ones((n, 10), np.int32), "bid_q": np.ones((n, 10), np.int32),
             "ask_p": np.full((n, 10), 1000, np.int64)}
        b["bid_p"] = np.repeat(np.array(bid, np.int64)[:, None], 10, 1)
        return b
    # session [0, 1000): ITCH changes at 100, Databento 5 ns later (short); 500-900 really differs
    itch = book([0, 100, 500, 900], [10, 20, 30, 40])
    dbn = book([0, 105, 900], [10, 20, 40])
    tw = time_weighted(itch, dbn, (0, 1000))
    assert tw["best_agree_time"] == pytest.approx(1 - (5 + 400) / 1000)
    ep = mismatch_episodes(itch, dbn, (0, 1000), raw_ts={"itch": np.array([0, 100, 100, 500, 900])})
    assert ep["duration_ns"].tolist() == [5, 400] and ep["burst_start"].tolist() == [True, False]
    c = classify(ep, 1000, short_ns=10)
    assert c["n_episodes"] == 2 and c["share_episodes_short"] == 0.5 and c["cause"].startswith("real")
    c2 = classify(pd.DataFrame({"start_ns": [1], "duration_ns": [3], "n_segments": [1], "burst_start": [True]}), 1000, 10)
    assert c2["cause"] == "event grouping / alignment"
