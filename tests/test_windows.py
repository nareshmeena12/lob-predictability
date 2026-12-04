"""Rolling windows: config switch, launcher pass-through, cross-window summary."""

import pandas as pd
import pytest

from lobpred.config import apply_window, load_config
from lobpred.eval.pipeline import analyse, evaluate
from lobpred.eval.windows import cross_window, window_cfg

from tests.test_eval import make_runs


def test_window_config():
    base = load_config()
    assert base["window"] is None and list(base["windows"]) == ["W1", "W2", "W3"]
    w1 = load_config(window="W1")
    assert w1["paths"]["runs"] == base["paths"]["runs"] and w1["data"]["days"] == base["data"]["days"]
    assert w1["pooled"]["enabled"] and w1["tsfm"]["enabled"]
    w3 = load_config(window="W3")
    assert w3["data"]["days"] == {"train": ["2025-11-28", "2025-12-08"], "val": ["2025-12-09"],
                                  "test": ["2025-12-10"]}
    assert w3["paths"]["runs"] == base["paths"]["runs"].parent / "W3" / "runs"
    assert w3["paths"]["books"] == base["paths"]["books"]          # data is shared
    assert not (w3["pooled"]["enabled"] or w3["tsfm"]["enabled"] or w3["oop"]["enabled"])
    for w in ("W2", "W3"):                                          # no leakage of test into train
        d = load_config(window=w)["data"]["days"]
        assert max(d["train"]) < min(d["val"]) < min(d["test"])
    with pytest.raises(KeyError):
        load_config(window="W9")
    with pytest.raises(ValueError):
        apply_window(w3, "W2")
    assert load_config("configs/mini.yaml")["window"] is None


def test_launcher_passes_window(monkeypatch):
    import lobpred.train.launch as L
    seen = {}

    def fake_launch(cfg, config_path, runtime, runs, jobs, extra, **kw):
        seen.update(cfg=cfg, extra=extra, runs=runs)
        return []
    monkeypatch.setattr(L, "launch", fake_launch)
    assert L.main(["--window", "W2", "--stocks", "AAA", "--extra", "--max-epochs", "1"]) == 0
    assert seen["extra"][:2] == ["--window", "W2"] and "--max-epochs" in seen["extra"]
    assert seen["cfg"]["paths"]["runs"].parent.name == "W2"
    cmd = L.train_cmd("configs/full.yaml", "local", "AAA", "deepLOB", seen["extra"])
    assert "--window" in cmd


def test_cross_window(tmp_path):
    cfg = load_config(overrides={"paths.tables": str(tmp_path / "tables"),
                                 "paths.figures": str(tmp_path / "figures"),
                                 "paths.meta": str(tmp_path / "meta"),
                                 "paths.runs": str(tmp_path / "runs")})
    cfg["runtime"]["export_root"] = tmp_path / "export"
    make_runs(tmp_path)                       # W1 at tmp/runs
    make_runs(tmp_path / "W2")                # W2 at tmp/W2/runs (W3 not run)
    stats = pd.DataFrame({"symbol": ["AAA", "BBB", "CCC"] * 2, "day": ["2025-12-08"] * 3 + ["2025-12-11"] * 3,
                          "updates_per_price_change": [2.0, 5.0, 20.0, 2.2, 4.0, 25.0],
                          "relative_tick": [1e-4, 5e-4, 1e-3] * 2, "n_events": [1e5] * 6})
    (tmp_path / "meta").mkdir()
    stats.to_parquet(tmp_path / "meta" / "stock_day_stats.parquet")
    for w in ("W1", "W2"):
        wc = window_cfg(cfg, w)
        evaluate(wc, reps=200, aggregate=20, log=lambda m: None)
        analyse(wc, log=lambda m: None)
    assert (tmp_path / "export" / "full" / "W2" / "figures" / "fig1_ce_improvement_vs_horizon.png").exists()
    msgs = []
    res = cross_window(cfg, log=msgs.append)
    assert any("W3: no metrics" in m for m in msgs)
    assert [u["window"] for u in res["windows"]] == ["W1", "W2"]
    ce = res["ce"]
    assert set(ce["n_windows"]) == {2} and set(ce["model"]) == {"deepLOB", "deepOF", "deepVOL"}
    mc = res["mcs"].set_index(["stock", "horizon"])["share_windows_bench_excluded_99"]
    assert mc[("AAA", 1000)] == 0 and mc[("CCC", 10)] == 1
    hz = res["horizon"].set_index("stock")
    assert hz.loc["CCC", "horizon_W1"] == 300 and hz.loc["CCC", "horizon_median"] == 300
    groups = set(res["correlations_table"]["group"])
    assert groups == {"per_stock_median_windows", "per_stock_W1", "per_stock_W2"}
    out = tmp_path / "windows"
    for f in ("tables/cross_window_ce.csv", "tables/cross_window_mcs.tex", "tables/cross_window_horizon.csv",
              "figures/fig1_ce_improvement_by_window.png", "figures/fig3_horizon_vs_ratio_windows.png",
              "tables/cross_window_correlations.csv"):
        assert (out / f).exists(), f
    assert (tmp_path / "export" / "full" / "windows" / "figures" / "fig1_ce_improvement_by_window.png").exists()
