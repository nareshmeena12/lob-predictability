"""M7/M8: metrics, MCS and analysis end to end on fake predictions in the M5 format."""

import numpy as np
import pandas as pd
import pytest

from lobpred.config import load_config
from lobpred.eval import analysis as A
from lobpred.eval.mcs import aggregate_losses, run_mcs
from lobpred.eval.metrics import (BENCH, align_stock, benchmark_dist, event_ce, macro_f1,
                                  stock_metrics)
from lobpred.eval.pipeline import analyse, evaluate

H = np.array([10, 20, 30, 50, 100, 200, 300, 500, 1000])
REPS = ["deepLOB", "deepOF", "deepVOL"]


def test_event_ce_and_f1():
    probs = np.array([[[0.2, 0.5, 0.3]], [[0.1, 0.1, 0.8]], [[1.0, 0.0, 0.0]]])
    lab = np.array([[1], [-1], [2]], np.int8)
    ce = event_ce(probs, lab)
    assert ce[0, 0] == pytest.approx(-np.log(0.5)) and np.isnan(ce[1, 0])
    assert ce[2, 0] == pytest.approx(-np.log(1e-7))       # clipped, finite
    assert macro_f1(np.array([0, 1, 2, 2]), np.array([0, 1, 2, 1])) == pytest.approx((1 + 2/3 + 2/3) / 3)


def test_benchmark_uses_train_plus_val_counts():
    p = {"class_count_train": np.array([[10, 20, 70]]), "class_count_val": np.array([[30, 20, 50]]),
         "class_freq_train": np.array([[0.1, 0.2, 0.7]]), "class_freq_val": np.array([[0.3, 0.2, 0.5]])}
    assert np.allclose(benchmark_dist(p), [[0.2, 0.2, 0.6]])
    del p["class_count_train"]
    assert np.allclose(benchmark_dist(p), [[0.2, 0.2, 0.6]])     # fallback: mean of freqs


def fake_preds(rng, n, skill, signal, bench, days=("2025-12-10",), drop=None):
    """M5-format preds. `skill[h]` mixes the true label into the probabilities."""
    rows = np.arange(100, 100 + n)
    labels = signal.copy()
    for j, h in enumerate(H):           # long horizons lose the last events of the day
        labels[n - h // 5:, j] = -1
    onehot = np.eye(3)[np.where(labels >= 0, labels, 1)]
    probs = (1 - skill[None, :, None]) * bench[None] + skill[None, :, None] * onehot
    probs = 0.9 * probs + 0.1 * rng.dirichlet(np.ones(3), size=(n, len(H)))
    keep = np.ones(n, bool) if drop is None else ~drop
    return {"probs": probs[keep].astype(np.float16), "labels": labels[keep].astype(np.int8),
            "days": np.array(days), "day_idx": np.zeros(keep.sum(), np.int8),
            "row": rows[keep].astype(np.int32), "ts_ns": rows[keep].astype(np.int64),
            "horizons": H, "class_freq_train": bench, "class_freq_val": bench,
            "class_count_train": (bench * 5000).astype(np.int64),
            "class_count_val": (bench * 5000).astype(np.int64)}


def make_runs(tmp_path, n=4000, stocks=("AAA", "BBB", "CCC")):
    rng = np.random.default_rng(0)
    bench = np.tile([0.3, 0.4, 0.3], (len(H), 1))
    # predictability decays with h; stock-specific cut-off: AAA none, BBB short, CCC long
    cutoffs = {"AAA": 0, "BBB": 30, "CCC": 300}
    runs = tmp_path / "runs" / "train"
    for s in stocks:
        signal = rng.choice(3, size=(n, len(H)), p=[0.3, 0.4, 0.3]).astype(np.int8)
        for r in REPS:
            skill = np.where(H <= cutoffs[s], 0.5 if r == "deepLOB" else 0.3, 0.0)
            drop = (np.arange(n) == 7) if r == "deepVOL" else None   # misaligned event -> dropped
            d = runs / f"{s}__{r}"
            d.mkdir(parents=True)
            np.savez(d / "preds_test.npz", **fake_preds(rng, n, skill, signal, bench, drop=drop))
    return runs, cutoffs


def test_align_drops_unshared_events(tmp_path):
    runs, _ = make_runs(tmp_path, n=500, stocks=("AAA",))
    preds = {r: dict(np.load(runs / f"AAA__{r}" / "preds_test.npz")) for r in REPS}
    al = align_stock(preds)
    assert al["labels"].shape[0] == 499 and 107 not in al["row"]
    assert set(al["probs"]) == set(REPS) | {BENCH}
    rows = pd.DataFrame(stock_metrics("AAA", al))
    assert len(rows) == 4 * len(H)
    assert (rows[rows.model == BENCH]["ce_improvement_pct"].abs() < 1e-9).all()


def test_mcs_excludes_clearly_worse_model():
    rng = np.random.default_rng(1)
    base = rng.exponential(1.0, size=(20000, 1))
    L = np.hstack([base + 0.2, base + rng.normal(0, 0.05, base.shape), base])
    rows = run_mcs(L, [BENCH, "a", "b"], reps=200, aggregate=50)
    d = {r["model"]: r for r in rows}
    assert not d[BENCH]["in_mcs_99"] and d["b"]["in_mcs_99"]
    assert d[BENCH]["block_length"] >= 1 and d[BENCH]["n_obs"] == 400
    assert aggregate_losses(np.arange(10.0)[:, None], 3).ravel().tolist() == [1, 4, 7]


def test_end_to_end(tmp_path):
    runs, cutoffs = make_runs(tmp_path)
    cfg = load_config(overrides={"paths.tables": str(tmp_path / "tables"),
                                 "paths.figures": str(tmp_path / "figures"),
                                 "paths.meta": str(tmp_path / "meta"),
                                 "paths.runs": str(tmp_path / "runs")})
    cfg["runtime"]["export_root"] = tmp_path / "export"
    stats = pd.DataFrame({"symbol": ["AAA", "BBB", "CCC"] * 2, "day": ["2025-12-08"] * 3 + ["2025-12-09"] * 3,
                          "updates_per_price_change": [2.0, 5.0, 20.0, 2.2, 4.0, 25.0],
                          "relative_tick": [1e-4, 5e-4, 1e-3] * 2, "n_events": [1e5] * 6})
    (tmp_path / "meta").mkdir()
    stats.to_parquet(tmp_path / "meta" / "stock_day_stats.parquet")
    msgs = []
    res = evaluate(cfg, reps=200, aggregate=20, log=msgs.append)
    assert set(res["metrics"]["stock"]) == {"AAA", "BBB", "CCC"}
    assert any("block length" in m for m in msgs)
    again = []
    evaluate(cfg, reps=200, aggregate=20, log=again.append)
    assert all("cached" in m for m in again[:3])

    out = analyse(cfg, log=lambda m: None)
    hz = out["predictability_horizon"]
    assert hz["AAA"] == 0 and hz["BBB"] == 30 and hz["CCC"] == 300
    assert out["spearman_horizon_vs_updates_per_price_change"]["rho"] == pytest.approx(1.0)
    t = tmp_path / "tables"
    for f in ["metrics.parquet", "mcs.parquet", "summary_by_stock.csv", "summary_by_stock.tex",
              "summary_by_horizon.csv", "summary_by_horizon.tex", "analysis.json", "correlations.csv"]:
        assert (t / f).exists(), f
    for f in ["fig1_ce_improvement_vs_horizon.png", "fig2_predictability_horizon.png",
              "fig3_horizon_vs_update_ratio.png"]:
        assert (tmp_path / "figures" / f).stat().st_size > 10_000
        assert (tmp_path / "export" / "full" / "figures" / f).exists()
    bh = pd.read_csv(t / "summary_by_horizon.csv")
    assert bh.set_index("horizon").loc[10, "n_stocks_predictable"] == 2
    assert "\\begin{tabular}" in (t / "summary_by_stock.tex").read_text(encoding="utf-8")


def test_stock_without_mcs_kept_and_plotted(tmp_path):
    from lobpred.eval.mcs import mcs_columns
    metrics = pd.DataFrame([{"stock": s, "model": m, "horizon": h, "n": 10, "ce": 1.0,
                             "accuracy": 0.4, "macro_f1": 0.3, "ce_improvement_pct": 1.0}
                            for s in ("AAA", "BBB") for m in ("benchmark", "deepLOB") for h in H])
    mcs = pd.DataFrame([{"stock": "AAA", "set": "core", "horizon": h, "model": BENCH, "in_mcs_99": h > 30}
                        for h in H])
    s = A.summary_by_stock(metrics, mcs, None)
    assert s.set_index("stock").loc["AAA", "predictability_horizon"] == 30
    assert pd.isna(s.set_index("stock").loc["BBB", "predictability_horizon"])
    A.fig_horizon_per_stock(s, list(H), tmp_path / "f2.png")
    assert (tmp_path / "f2.png").exists()
    empty = A.predictability_horizons(pd.DataFrame(columns=mcs_columns()))
    assert list(empty.columns)[0] == "stock" and empty.empty


def test_predictability_horizon_is_contiguous():
    H9 = [10, 20, 30, 50, 100, 200, 300, 500, 1000]
    assert A.contiguous_horizon(H9, [True, True, False, True] + [False] * 5) == 20
    assert A.contiguous_horizon(H9, [False, True, True] + [False] * 6) == 0
    assert A.contiguous_horizon(H9[::-1], [True] * 9) == 1000          # order of rows does not matter
    rows = []
    for s, excl in {"AAA": [True, False, True], "BBB": [False, True, True]}.items():
        for h, e in zip([10, 20, 30], excl):
            rows.append({"stock": s, "set": "core", "horizon": h, "model": BENCH, "in_mcs_99": not e})
            for st, m in (("pooled", "pooled" if s == "AAA" else "zeroshot"),):
                rows.append({"stock": s, "set": st, "horizon": h, "model": BENCH, "in_mcs_99": e})
    ph = A.predictability_horizons(pd.DataFrame(rows)).set_index("stock")
    assert ph.loc["AAA", "predictability_horizon"] == 10 and ph.loc["AAA", "n_horizons_predictable"] == 2
    assert ph.loc["BBB", "predictability_horizon"] == 0 and ph.loc["BBB", "n_horizons_predictable"] == 2
    rows += [{"stock": s, "set": "pooled", "horizon": h, "model": m, "in_mcs_99": True}
             for s, m in (("AAA", "pooled"), ("BBB", "zeroshot")) for h in (10, 20, 30)]
    pp = A.pooled_horizons(pd.DataFrame(rows)).set_index("stock")
    assert pp.loc["AAA", "pooled_role"] == "in-sample" and pp.loc["BBB", "pooled_role"] == "held-out"
    assert pp.loc["AAA", "predictability_horizon_pooled"] == 0              # AAA: excluded only at 20
    assert pp.loc["BBB", "predictability_horizon_pooled"] == 10
    assert A.pooled_horizons(pd.DataFrame(rows)[lambda d: d["set"] == "core"]).empty


def test_partial_spearman():
    from lobpred.eval.correlations import correlation_table, partial_spearman, spearman
    rng = np.random.default_rng(0)
    z = rng.normal(size=400)
    x, y = z + 0.1 * rng.normal(size=400), z + 0.1 * rng.normal(size=400)
    assert spearman(x, y)[0] > 0.9
    r, p, n = partial_spearman(x, y, z)          # all of the association runs through z
    assert abs(r) < 0.15 and n == 400
    y2 = y + 2 * x
    assert partial_spearman(x, y2, z)[0] > 0.5 and partial_spearman(x, y2, z)[1] < 1e-6
    df = pd.DataFrame({"updates_per_price_change": x, "n_events": np.exp(z), "h": y})
    t = correlation_table(df, {"predictability_horizon": "h"}, "g").set_index("characteristic")
    assert np.isnan(t.loc["n_events", "partial_rho"]) and t.loc["updates_per_price_change", "n"] == 400
