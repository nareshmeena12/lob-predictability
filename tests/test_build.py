"""Census, stock selection, the stock-day build pipeline and the HF manifest (no network)."""

import json

import numpy as np
import polars as pl
import pytest

from lobpred.build import (BuildPaths, aggregate, build_stock_day, halt_info, hhmm_ns,
                           itch_filename, pass1_day, pass1_jobs, pilot_ohlc, session_window,
                           stock_day_jobs)
from lobpred.config import load_config
from lobpred.hub import build_manifest, list_files, verify_manifest
from lobpred.itch.parser import run_pass1
from lobpred.selection import eligible, read_stock_list, select_stocks
from tests.itch_builder import A, C, D, E, H, P, Q, R, S, X, write_gz

D10 = 100_000
H_ = 3600 * 10**9


def t(hhmm: str, s: float = 0) -> int:
    return hhmm_ns(hhmm) + int(s * 1e9)


# ------------------------------------------------------------------ census
def test_census_trades_crosses_halts(tmp_path):
    p = write_gz(
        tmp_path,
        S("O", ts=t("03:00")),
        R(1, "AAA", ts=t("03:01")), R(2, "BBB", ts=t("03:01")),
        R(3, "ETF", cls="Q", etp="Y", ts=t("03:01")), R(4, "ZTST", auth="T", ts=t("03:01")),
        H(1, "AAA", "T", ts=t("03:02")), H(2, "BBB", "T", ts=t("03:02")),
        A(1, 1, "S", 500, D10, ts=t("09:00")),
        E(1, 1, 100, ts=t("09:10")),                         # pre-market: not in RTH stats
        Q(1, 1000, D10 + 100, "O", sym="AAA", ts=t("09:30")),
        E(1, 1, 100, ts=t("09:31")),                         # 10.00 x 100
        A(1, 2, "S", 300, D10 + 300, ts=t("09:32")),
        C(1, 2, 50, D10 + 500, "Y", ts=t("09:33")),          # 10.05 x 50
        C(1, 2, 50, D10 + 900, "N", ts=t("09:34")),          # non-printable: ignored
        P(1, 9, "B", 25, D10 - 200, ts=t("09:35")),          # hidden 9.98 x 25
        Q(1, 2000, D10 + 200, "C", sym="AAA", ts=t("16:00")),
        A(2, 3, "B", 100, 6 * D10, ts=t("09:40")),
        H(2, "BBB", "H", ts=t("11:00")), H(2, "BBB", "T", ts=t("11:05")),
    )
    res = run_pass1(p, None, rth=(t("09:30"), t("16:00")))
    c = {r["symbol"]: r for r in res.census.to_dicts()}
    a = c["AAA"]
    assert a["n_trades_rth"] == 3 and a["volume_rth"] == 175
    assert a["open_rth"] == 10.00 and a["close_rth"] == 9.98
    assert a["high_rth"] == 10.05 and a["low_rth"] == 9.98
    assert a["vwap_rth"] == pytest.approx((10 * 100 + 10.05 * 50 + 9.98 * 25) / 175)
    assert a["open_cross"] == 10.01 and a["close_cross"] == 10.02
    assert a["n_book_day"] == 6 and a["n_book_rth"] == 4 and not a["halted"]
    assert c["BBB"]["halted"] and c["BBB"]["n_halt_rth"] == 1
    assert c["ETF"]["etp_flag"] == "Y" and c["ZTST"]["authenticity"] == "T"
    assert np.isnan(c["ETF"]["vwap_rth"])


# ------------------------------------------------------------------ selection
def _fake_census(n=400, seed=0):
    rng = np.random.default_rng(seed)
    syms = [f"S{i:03d}" for i in range(n)]
    df = pl.DataFrame({
        "symbol": syms, "locate": np.arange(n),
        "authenticity": ["P"] * n, "market_category": ["Q"] * n,
        "issue_classification": ["C"] * n, "etp_flag": ["N"] * n,
        "halted": [False] * n,
        "vwap_rth": np.exp(rng.uniform(np.log(2), np.log(500), n)),
        "n_trades_rth": rng.integers(50, 10**5, n),
        "n_book_rth": rng.permutation(np.arange(1000, 1000 + n) * 37),
    }).with_columns(n_book_day=pl.col("n_book_rth") * 2)
    # a few names that must never be picked, made very active
    bad = {"S000": {"etp_flag": "Y"}, "S001": {"authenticity": "T"},
           "S002": {"issue_classification": "A"}, "S003": {"halted": True},
           "S004": {"market_category": "N"}}
    for s, kv in bad.items():
        for col, v in kv.items():
            df = df.with_columns(pl.when(pl.col("symbol") == s).then(pl.lit(v))
                                 .otherwise(pl.col(col)).alias(col))
        df = df.with_columns(pl.when(pl.col("symbol") == s).then(10**9)
                             .otherwise(pl.col("n_book_rth")).alias("n_book_rth"))
    return df


SEL = {"market_categories": ["Q", "G", "S"], "issue_classifications": ["C"], "top_n": 200,
       "per_decile": 2, "price_quantiles": [0.25, 0.75], "min_trades": 100}


def test_selection_two_per_decile_spread_by_price():
    census = _fake_census()
    picks = select_stocks(census, SEL, 5.0)
    assert picks.height == 20 and picks["symbol"].n_unique() == 20
    assert picks.group_by("decile").len()["len"].to_list() == [2] * 10
    assert not set(picks["symbol"]) & {"S000", "S001", "S002", "S003", "S004"}
    assert (picks["price"] >= 5).all()
    for d in range(1, 11):
        g = picks.filter(pl.col("decile") == d).sort("price_quantile")
        assert g["price"][0] < g["price"][1]
    el = eligible(census, SEL, 5.0)
    top = el.sort("n_book_rth", descending=True).head(200)
    first = picks.filter(pl.col("decile") == 1)["events_per_day"].min()
    assert first >= top["n_book_rth"][19]           # decile 1 = the 20 most active
    picks2 = select_stocks(census, SEL, 5.0, exclude=picks["symbol"][:1].to_list())
    assert picks["symbol"][0] not in picks2["symbol"].to_list()


def test_selection_one_per_decile_alternates_price():
    picks = select_stocks(_fake_census(), {**SEL, "per_decile": 1}, 5.0)
    assert picks.height == 10 and picks["decile"].to_list() == list(range(1, 11))
    assert picks["price_quantile"].to_list() == [0.25, 0.75] * 5


def test_selection_too_few_and_stock_list(tmp_path):
    with pytest.raises(ValueError):
        select_stocks(_fake_census(15), SEL, 5.0)
    y = tmp_path / "s.yaml"
    y.write_text("stocks:\n- symbol: AAA\n  decile: 1\n- symbol: BBB\n", encoding="utf-8")
    assert read_stock_list(y) == ["AAA", "BBB"]


# ------------------------------------------------------------------ build pipeline
def _day_file(tmp_path):
    msgs = [S("O", ts=t("03:00")), R(1, "AAA", ts=t("03:01")), R(2, "BBB", ts=t("03:01")),
            R(3, "CCC", ts=t("03:01")), H(1, "AAA", "T", ts=t("03:02")),
            H(2, "BBB", "T", ts=t("03:02"))]
    ref = 0
    for loc in (1, 2, 3):
        for k in range(5):                      # 5 bid and 5 ask levels before the session
            ref += 1
            msgs.append(A(loc, ref, "B", 100, D10 - k * 100, ts=t("09:00", ref)))
            ref += 1
            msgs.append(A(loc, ref, "S", 100, D10 + 100 + k * 100, ts=t("09:00", ref)))
    msgs += [E(1, 1, 40, ts=t("10:30")), X(1, 2, 10, ts=t("10:31")),
             A(1, 100, "B", 30, D10, ts=t("10:32")),
             D(1, 100, ts=t("10:33")), E(1, 1, 60, ts=t("11:30")),   # best bid level empties
             P(1, 0, "B", 7, D10 + 50, ts=t("11:31")),
             A(1, 101, "B", 5, D10 - 1000, ts=t("16:30")),          # after session: no snapshot
             H(2, "BBB", "H", ts=t("12:00")),                       # BBB halted in session
             E(2, 21, 10, ts=t("10:30")),
             E(3, 41, 10, ts=t("10:40"))]
    return write_gz(tmp_path, *msgs)


@pytest.fixture
def built(tmp_path):
    cfg = load_config(overrides={"build.plot_window": ["10:00", "12:00"]})
    paths = BuildPaths(tmp_path / "msgs", tmp_path / "books", tmp_path / "meta",
                       tmp_path / "fig")
    day = "2025-12-08"
    raw = _day_file(tmp_path)
    job = pass1_jobs(cfg, paths, [day], ["AAA", "BBB", "MISSING"], {day: raw})[0]
    log = pass1_day(job)
    jobs, missing = stock_day_jobs(cfg, paths, [day], ["AAA", "BBB", "MISSING"],
                                   plot_symbols=["AAA"], plot_days=[day])
    rows = [build_stock_day(j) for j in jobs]
    return cfg, paths, day, log, jobs, missing, rows


def test_build_pipeline(built):
    cfg, paths, day, log, jobs, missing, rows = built
    assert log["n_messages"] > 0 and not log["truncated"]
    assert paths.census_file(day).exists()
    assert [m["symbol"] for m in missing] == ["MISSING"]
    book = pl.read_parquet(paths.book_file("AAA", day))
    assert book.width == 5 + 40 and book.height == 5
    assert book["ts_ns"].min() >= session_window(cfg, day)[0]
    assert book.schema["ask_q_10"] == pl.Int32 and book.schema["bid_p_1"] == pl.Int64
    assert book["bid_p_1"][-1] == D10 - 100 and book["bid_p_5"][-1] == 0      # level emptied
    r = {x["log"]["symbol"]: x for x in rows}
    assert r["AAA"]["validation"]["ok"] and not r["AAA"]["validation"]["halted"]
    assert r["BBB"]["validation"]["halted"]
    st = r["AAA"]["stats"]
    assert st["n_events"] == 5 and st["volume_displayed"] == 100 and st["volume_hidden"] == 7
    mid = ((book["bid_p_1"] + book["ask_p_1"]) / 2e4).mean()
    assert st["spread_median_ticks"] == 1 and st["relative_tick"] == pytest.approx(0.01 / mid)
    assert st["n_mid_changes"] == 1 and st["updates_per_price_change"] == 5
    assert (paths.figures / f"AAA_{day}.png").exists()
    assert r["AAA"]["log"]["peak_rss_mb"] > 0

    agg = aggregate(paths, missing)
    assert set(agg) == {"stock_day_stats", "validation", "build_log", "stocks"}
    val = agg["validation"]
    assert val.height == 3 and val.filter(pl.col("symbol") == "MISSING")["ok"][0] is False
    assert (paths.meta / "validation.parquet").exists()
    assert agg["stocks"].filter(pl.col("symbol") == "AAA")[f"n_events_{day}"][0] == 5

    oh = pilot_ohlc(cfg, paths, day, ["AAA"]).row(0, named=True)
    assert oh["n_trades"] == 3 and oh["high"] == 10.005 and oh["low"] == 10.0
    assert oh["open"] == 10.0 and oh["close"] == 10.005 and oh["volume"] == 107
    assert "public_close" in oh


def test_build_is_idempotent(built):
    cfg, paths, day, log, jobs, missing, rows = built
    mt = paths.book_file("AAA", day).stat().st_mtime_ns
    again = build_stock_day(jobs[0])
    assert again == json.loads(json.dumps(rows[0]))
    assert paths.book_file("AAA", day).stat().st_mtime_ns == mt
    job = pass1_jobs(cfg, paths, [day], ["AAA", "BBB"], {day: paths.msgs.parent / "day.gz"})[0]
    assert pass1_day(job)["skipped"]


def test_halt_info():
    m = {"type": np.array([ord("H")] * 3, np.uint8),
         "ts_ns": np.array([1, 50, 200], np.int64),
         "flag": np.array([ord("T"), ord("P"), ord("T")], np.uint8)}
    assert halt_info(m, (10, 100)) == (True, 1)
    assert halt_info(m, (60, 100)) == (True, 0)       # paused at the session start
    assert halt_info(m, (250, 300)) == (False, 0)


def test_itch_filename_and_half_day():
    cfg = load_config()
    assert itch_filename("2025-11-28") == "S112825-v50.txt.gz"
    assert session_window(cfg, "2025-11-28") == (hhmm_ns("09:40"), hhmm_ns("12:50"))
    assert session_window(cfg, "2025-12-08") == (hhmm_ns("09:40"), hhmm_ns("15:50"))


# ------------------------------------------------------------------ manifest
def test_manifest_roundtrip(tmp_path):
    for rel in ("books/AAA/2025-12-08.parquet", "meta/validation.parquet",
                "meta/rows/AAA_2025-12-08.json", "msgs/AAA/2025-12-08.npz", "raw/x.gz"):
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(rel.encode() * 100)
    files = list_files(tmp_path)
    assert files == ["books/AAA/2025-12-08.parquet", "meta/rows/AAA_2025-12-08.json",
                     "meta/validation.parquet"]
    man = build_manifest(tmp_path, git="abc")
    assert man["n_files"] == 3 and verify_manifest(tmp_path, man) == []
    (tmp_path / "meta/validation.parquet").write_bytes(b"tampered" * 100)
    (tmp_path / "books/AAA/2025-12-08.parquet").unlink()
    probs = verify_manifest(tmp_path, man)
    assert any("missing books" in p for p in probs) and any("validation" in p for p in probs)
    assert verify_manifest(tmp_path, man, subset=["meta/rows/*"]) == []


def test_mini_selection_is_subset_of_full():
    full = select_stocks(_fake_census(), {**SEL, "per_decile": 2}, 5.0)
    mini = select_stocks(_fake_census(), {**SEL, "per_decile": 1}, 5.0)
    assert mini.height == 10 and full.height == 20
    assert set(mini["symbol"]) <= set(full["symbol"])
