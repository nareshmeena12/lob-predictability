"""Labels, inputs, normalisation leakage, model shapes, training resume (CPU, deterministic)."""

import json

import numpy as np
import polars as pl
import pytest
import torch

from lobpred.config import load_config
from lobpred.features.dataset import build_stock_data
from lobpred.features.inputs import (gather_windows, max_scale, of_features, preprocess_book,
                                     vol_features, window_offsets)
from lobpred.features.labels import (class_weights, classify, gamma_from_returns,
                                     smoothed_returns)
from lobpred.models.deeplob import build_model, n_params
from lobpred.train.launch import run_list, status
from lobpred.train.loop import masked_ce, train_run
from tests.synth_books import write_books

DAYS = {"train": ["2025-11-28", "2025-12-08", "2025-12-09", "2025-12-10"],
        "val": ["2025-12-11"], "test": ["2025-12-12"]}
ALL = [d for s in ("train", "val", "test") for d in DAYS[s]]


def small_cfg(tmp_path, **over):
    base = {"data.days": DAYS, "data.half_days": [], "paths.runs": str(tmp_path / "runs"),
            "train.batch_size": 32, "train.max_epochs": 2, "train.eval_batch_size": 256,
            "train.seed": 3}
    base.update(over)
    return load_config(overrides=base)


# ------------------------------------------------------------------ labels
def test_smoothed_returns_linear_path():
    m = 100 + 0.01 * np.arange(12)
    r = smoothed_returns(m, [2, 4], k=1)
    # window mean of a linear path = its centre: r = (m_{t+h} - m_t) / m_t
    np.testing.assert_allclose(r[:9, 0], 0.02 / m[:9])
    np.testing.assert_allclose(r[:7, 1], 0.04 / m[:7])
    assert np.isnan(r[9:, 0]).all() and np.isnan(r[7:, 1]).all()   # t + h + k >= n


def test_smoothed_returns_window_is_centred_on_t_plus_h():
    m = np.full(30, 10.0)
    m[16] = 21.0                                     # spike at t + h + k for t = 10, h = 5
    r = smoothed_returns(m, [5], k=1)
    assert r[10, 0] == pytest.approx((10 + 10 + 21) / 3 / 10 - 1)
    assert r[11, 0] == pytest.approx((10 + 21 + 10) / 3 / 10 - 1)   # spike at t + h
    assert r[9, 0] == 0                              # window 13..15 misses the spike


def test_gamma_and_classes():
    r = np.array([[-3.0], [-1.0], [0.0], [0.0], [1.0], [2.0], [np.nan]])
    g = gamma_from_returns(r)
    lo, hi = np.quantile(r[:6, 0], [0.33, 0.66])
    assert g[0] == pytest.approx((abs(lo) + hi) / 2)
    y = classify(r, g)
    assert y[:, 0].tolist() == [0, 0, 1, 1, 2 if 1 > g[0] else 1, 2, -1]
    w = class_weights(np.array([[0], [1], [1], [2], [-1]], np.int8))
    np.testing.assert_allclose(w[0], [4 / 1, 4 / 2, 4 / 1])


# ------------------------------------------------------------------ inputs
def _book(ap, aq, bp, bq):
    pad = lambda v: np.array([list(x) + [0] * (10 - len(x)) for x in v], np.int64)  # noqa: E731
    return {"ask_p": pad(ap) * 100, "ask_q": pad(aq), "bid_p": pad(bp) * 100, "bid_q": pad(bq),
            "ts_ns": np.arange(len(ap), dtype=np.int64)}


def test_order_flow_two_snapshots():
    # level 1: bid up, ask up; level 2: bid equal, ask equal; level 3: bid down, ask down
    b = _book(ap=[[1001, 1003, 1006], [1002, 1003, 1005]], aq=[[10, 20, 30], [11, 25, 33]],
              bp=[[1000, 998, 995], [1001, 998, 994]], bq=[[40, 50, 60], [44, 57, 66]])
    of = of_features(b)                              # columns [aOF_1, bOF_1, aOF_2, bOF_2, ...]
    assert of[0].abs().sum() == 0
    assert of[1, :6].tolist() == [-10, 44,          # ask up: -q_a(t-1); bid up: q_b(t)
                                  25 - 20, 57 - 50,  # equal: differences
                                  33, -60]           # ask down: q_a(t); bid down: -q_b(t-1)


def test_vol_grid_odd_and_even_spread():
    # odd spread (1 tick): mid 10.005 -> bid tick 1 = 10.00, ask tick 1 = 10.01
    b = _book(ap=[[1001, 1004, 1012]], aq=[[70, 30, 9]], bp=[[1000, 998, 985]], bq=[[100, 50, 9]])
    v = vol_features(b, 10)
    assert v.shape == (1, 10, 2)
    assert v[0, :, 0].tolist() == [100, 0, 50, 0, 0, 0, 0, 0, 0, 0]   # 10.00, 9.98; 9.85 outside
    assert v[0, :, 1].tolist() == [70, 0, 0, 30, 0, 0, 0, 0, 0, 0]    # 10.01, 10.04; 10.12 outside
    # even spread (2 ticks): mid 10.01 sits on an (empty) tick -> excluded from both sides
    b = _book(ap=[[1002, 1003]], aq=[[5, 6]], bp=[[1000, 999]], bq=[[7, 8]])
    v = vol_features(b, 10)
    assert v[0, :3, 0].tolist() == [7, 8, 0] and v[0, :3, 1].tolist() == [5, 6, 0]
    assert max_scale(v[None])[0].max() == 1


def test_preprocess_collapse_crossed_onesided():
    b = _book(ap=[[1001], [1002], [1003], [999], [0]], aq=[[1]] * 5,
              bp=[[1000], [1000], [1000], [1000], [1000]], bq=[[1]] * 5)
    b["ts_ns"] = np.array([1, 2, 2, 3, 4])
    out = preprocess_book(b, (0, 10))
    assert out["ts_ns"].tolist() == [1, 2] and out["ask_p"][1, 0] == 1003 * 100   # last of ts 2
    assert preprocess_book(b, (2, 3))["ts_ns"].tolist() == [2]


def test_gather_windows_matches_slicing():
    x = torch.arange(50.0).view(25, 2)
    w = gather_windows(x, torch.tensor([4, 24]), window_offsets(5))
    assert torch.equal(w[0], x[0:5]) and torch.equal(w[1], x[20:25])


# ------------------------------------------------------------------ dataset: windows, leakage, halts
@pytest.mark.parametrize("rep", ["deepLOB", "deepOF", "deepVOL"])
def test_dataset_windows_stay_inside_days(tmp_path, rep):
    write_books(tmp_path / "books", "SYN", ALL, n=500)
    cfg = small_cfg(tmp_path)
    d = build_stock_data(cfg, "SYN", rep, tmp_path / "books")
    starts = np.cumsum([0] + [d.rows_per_day[x] for x in ALL])[:-1]
    start_of = dict(zip(ALL, starts))
    T = cfg["inputs"]["lookback"]
    for s, sp in d.splits.items():
        e = sp.ends.numpy()
        first = np.array([start_of[x] for x in sp.day])
        assert (e - T + 1 >= first + 1).all() and (sp.row == e - first).all()
        assert (d.y[sp.ends][:, 0] >= 0).all()
    n_val_all = d.rows_per_day[DAYS["val"][0]] - T
    assert d.splits["val"].ends.numel() == pytest.approx(n_val_all / 10, abs=2)
    assert d.splits["test"].ends.numel() >= d.rows_per_day[DAYS["test"][0]] - T - 1010
    assert d.feat_shape == {"deepLOB": (40,), "deepOF": (20,), "deepVOL": (10, 2)}[rep]
    if rep != "deepVOL":   # z-scored with training statistics
        tr = torch.cat([d.x[a: a + d.rows_per_day[x]] for x, a in start_of.items() if x in DAYS["train"]])
        assert tr[:, 1].mean().abs() < 0.05      # sizes / order flow (deepLOB v2 prices stay in ticks)


@pytest.mark.parametrize("rep", ["deepLOB", "deepOF"])
def test_no_leakage_from_val_and_test(tmp_path, rep):
    write_books(tmp_path / "a", "SYN", ALL, n=500)
    wild = {d: {"price_scale": 3.0, "size_scale": 50.0} for d in DAYS["val"] + DAYS["test"]}
    write_books(tmp_path / "b", "SYN", ALL, n=500, overrides=wild)
    cfg = small_cfg(tmp_path)
    a = build_stock_data(cfg, "SYN", rep, tmp_path / "a")
    b = build_stock_data(cfg, "SYN", rep, tmp_path / "b")
    np.testing.assert_array_equal(a.gamma, b.gamma)
    np.testing.assert_array_equal(a.class_weights, b.class_weights)
    assert torch.equal(a.norm["mean"], b.norm["mean"]) and torch.equal(a.norm["std"], b.norm["std"])
    assert torch.equal(a.splits["train"].ends, b.splits["train"].ends)
    assert not torch.equal(a.x, b.x)                 # the val/test rows did change


def test_halted_days_dropped(tmp_path):
    write_books(tmp_path / "books", "SYN", ALL, n=400)
    meta = tmp_path / "meta"
    meta.mkdir()
    pl.DataFrame({"symbol": ["SYN", "SYN"], "day": [DAYS["train"][1], DAYS["val"][0]],
                  "halted": [True, False]}).write_parquet(meta / "validation.parquet")
    d = build_stock_data(small_cfg(tmp_path), "SYN", "deepLOB", tmp_path / "books", meta)
    assert DAYS["train"][1] not in d.days["train"] and d.dropped_days == [DAYS["train"][1]]
    assert d.days["val"] == DAYS["val"]


# ------------------------------------------------------------------ model
@pytest.mark.parametrize("rep, shape", [("deepLOB", (5, 100, 40)), ("deepOF", (5, 100, 20)),
                                        ("deepVOL", (5, 100, 10, 2))])
def test_model_shapes(rep, shape):
    m = build_model(load_config(), rep)
    assert m(torch.randn(*shape)).shape == (5, 9, 3)
    assert 100_000 < n_params(m) < 200_000


def test_masked_ce_ignores_invalid_and_weights():
    lg = torch.zeros(2, 2, 3)
    y = torch.tensor([[0, -1], [2, 1]])
    assert masked_ce(lg, y).item() == pytest.approx(np.log(3))
    w = torch.tensor([[2.0, 1, 1], [1, 1, 1]])
    assert masked_ce(lg, y, w).item() == pytest.approx((np.log(3) * 1.5 + np.log(3)) / 2)


# ------------------------------------------------------------------ training: resume == uninterrupted
def test_resume_reproduces_uninterrupted_run(tmp_path):
    write_books(tmp_path / "books", "SYN", ALL, n=450)
    cfg = small_cfg(tmp_path)
    kw = dict(books_dir=tmp_path / "books", meta_dir=tmp_path / "none", device="cpu",
              log=lambda m: None)
    full = train_run(cfg, "SYN", "deepOF", run_dir=tmp_path / "full", **kw)
    part = train_run(cfg, "SYN", "deepOF", run_dir=tmp_path / "res", stop_after_epoch=1, **kw)
    assert part == {"stock": "SYN", "rep": "deepOF", "interrupted_after_epoch": 0}
    assert not (tmp_path / "res" / "done.json").exists()
    resumed = train_run(cfg, "SYN", "deepOF", run_dir=tmp_path / "res", **kw)
    for k in ("epochs", "best_epoch", "best_val_ce", "test_ce_per_horizon"):
        assert resumed[k] == full[k], k
    assert [h["val_ce"] for h in resumed["history"]] == [h["val_ce"] for h in full["history"]]
    sa = torch.load(tmp_path / "full" / "best.pt", weights_only=True)
    sb = torch.load(tmp_path / "res" / "best.pt", weights_only=True)
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    pa, pb = (np.load(tmp_path / d / "preds_test.npz") for d in ("full", "res"))
    assert np.array_equal(pa["probs"], pb["probs"]) and pa["probs"].dtype == np.float16
    assert pa["labels"].shape == pa["probs"].shape[:2] and pa["labels"].dtype == np.int8
    assert pa["days"].tolist() == DAYS["test"] and (pa["day_idx"] == 0).all()
    assert pa["class_freq_train"].shape == (9, 3)
    ct, cv = pa["class_count_train"], pa["class_count_val"]
    assert ct.shape == cv.shape == (9, 3) and ct.dtype == np.int64
    # counts cover every labelled event (not only the downsampled windows)
    assert ct[0].sum() > cfg["train"]["train_downsample"] * 0.9 * (pa["class_freq_train"][0] > 0).sum()
    assert np.allclose(cv / np.maximum(cv.sum(1, keepdims=True), 1), pa["class_freq_val"], atol=0.15)
    # the evaluator runs on real training output
    from lobpred.eval.pipeline import evaluate
    import shutil
    (tmp_path / "ev" / "SYN__deepOF").mkdir(parents=True)
    shutil.copy(tmp_path / "res" / "preds_test.npz", tmp_path / "ev" / "SYN__deepOF")
    res = evaluate(cfg, runs_dir=tmp_path / "ev", tables_dir=tmp_path / "tables", reps=50, aggregate=1,
                   log=lambda m: None)
    assert set(res["metrics"]["model"]) == {"benchmark", "deepOF"}
    # a finished run is skipped
    again = train_run(cfg, "SYN", "deepOF", run_dir=tmp_path / "res", **kw)
    assert again == json.loads((tmp_path / "res" / "done.json").read_text())


def test_launch_run_list_and_status(tmp_path):
    cfg = small_cfg(tmp_path)
    runs = run_list(cfg, ["AAA", "BBB"], ["deepLOB", "deepVOL"])
    assert runs == [("AAA", "deepLOB"), ("AAA", "deepVOL"), ("BBB", "deepLOB"), ("BBB", "deepVOL")]
    d = tmp_path / "runs" / "train" / "AAA__deepLOB"
    d.mkdir(parents=True)
    assert status(cfg, "AAA", "deepLOB") == "new"
    (d / "last.pt").write_bytes(b"x")
    assert status(cfg, "AAA", "deepLOB") == "partial"
    (d / "done.json").write_text("{}")
    assert status(cfg, "AAA", "deepLOB") == "done"


# ------------------------------------------------------------------ torch.compile opt-in (DEVIATIONS #26)
def test_compile_fallback_and_checkpoint_compat(tmp_path, monkeypatch):
    from lobpred.train import compile as tc
    # state dicts: the compile prefix is stripped
    assert tc.clean_state({"_orig_mod.a": 1, "b": 2}) == {"a": 1, "b": 2}
    # a compile error never fails the run: eager fallback with identical numbers
    def broken(model, **kw):
        def f(x):
            raise RuntimeError("inductor unavailable")
        return f
    monkeypatch.setattr(tc.torch, "compile", broken)
    write_books(tmp_path / "books", "SYN", ALL, n=450)
    cfg = small_cfg(tmp_path)
    kw = dict(books_dir=tmp_path / "books", meta_dir=tmp_path / "none", device="cpu", log=lambda m: None)
    eager = train_run(cfg, "SYN", "deepOF", run_dir=tmp_path / "eager", **kw)
    cfg["train"]["compile"] = True
    # interrupted "compiled" run whose checkpoint carries the _orig_mod. prefix, resumed eagerly
    train_run(cfg, "SYN", "deepOF", run_dir=tmp_path / "comp", stop_after_epoch=1, **kw)
    ck = torch.load(tmp_path / "comp" / "last.pt", weights_only=False)
    ck["model"] = {"_orig_mod." + k: v for k, v in ck["model"].items()}
    torch.save(ck, tmp_path / "comp" / "last.pt")
    comp = train_run(cfg, "SYN", "deepOF", run_dir=tmp_path / "comp", **kw)
    assert comp["compile_requested"] and not comp["compiled"] and "inductor" in comp["compile_error"]
    assert not eager["compile_requested"] and not eager["compiled"]
    assert [h["val_ce"] for h in comp["history"]] == [h["val_ce"] for h in eager["history"]]
    run = json.loads((tmp_path / "comp" / "run.json").read_text())
    assert run["compiled"] is False and run["compile_requested"] is True
