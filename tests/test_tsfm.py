"""Phase 2 foundation-model baselines: quantile -> class probabilities, Chronos-2 adapter
(stub pipeline, no download), plug-in loading, end-to-end on synthetic books (CPU)."""

import numpy as np
import pytest
import torch

from lobpred.eval.pipeline import analyse, evaluate
from lobpred.train.loop import train_run
from lobpred.tsfm.base import load_plugin
from lobpred.tsfm.chronos2 import Chronos2Forecaster
from lobpred.tsfm.probs import quantiles_to_probs
from lobpred.tsfm.run import pick_origins, tsfm_dir, tsfm_stock
from tests.synth_books import write_books
from tests.test_train import ALL, small_cfg

LEVELS = np.array([0.1, 0.5, 0.9])


def test_quantiles_to_probs_interpolation_and_tails():
    q = np.array([[[-1.0, 0.0, 1.0]]])                       # (n=1, H=1, Q=3)
    p = quantiles_to_probs(q, LEVELS, np.array([0.5]))
    assert np.allclose(p[0, 0], [0.3, 0.4, 0.3], atol=1e-3)
    p = quantiles_to_probs(q, LEVELS, np.array([5.0]))      # thresholds beyond the tails: clipped
    assert np.allclose(p[0, 0], [0.1, 0.8, 0.1], atol=1e-3)
    flat = quantiles_to_probs(np.zeros((1, 1, 3)), LEVELS, np.array([0.1]))   # tied quantiles
    assert np.allclose(flat[0, 0], [0.1, 0.8, 0.1], atol=1e-3)
    shifted = quantiles_to_probs(q + 2.0, LEVELS, np.array([0.5]))           # all mass above gamma
    assert shifted[0, 0, 2] > 0.85 and np.isclose(shifted.sum(), 1)
    nan_g = quantiles_to_probs(q, LEVELS, np.array([np.nan]))
    assert np.allclose(nan_g, 1 / 3)                         # undefined horizon: uniform


class StubPipeline:
    quantiles = [0.1, 0.5, 0.9]

    def __init__(self):
        self.calls = []

    def predict(self, inputs, prediction_length, batch_size):
        self.calls.append(inputs)
        out = []
        for d in inputs:
            last = float(d["target"][-1])
            q = last * (1 + np.array([-1e-4, 0.0, 1e-4]))[:, None] * np.ones(prediction_length)
            out.append(torch.as_tensor(q[None], dtype=torch.float32))
        return out


def test_chronos_adapter_shapes_and_covariates():
    stub = StubPipeline()
    ctx = [{"target": np.linspace(10, 11, 20), "past_covariates": {"a": np.zeros(20)}}] * 3
    mid = Chronos2Forecaster(pipeline=stub)
    lv, q = mid.predict_quantiles(ctx, 7)
    assert mid.name == "chronos2_mid" and q.shape == (3, 3, 7) and np.allclose(lv, LEVELS)
    assert "past_covariates" not in stub.calls[-1][0]
    cov = Chronos2Forecaster(pipeline=stub, uses_covariates=True)
    cov.predict_quantiles(ctx, 7)
    assert cov.name == "chronos2_cov" and "a" in stub.calls[-1][0]["past_covariates"]


def test_plugin_skipped_without_checkpoint():
    assert load_plugin({"checkpoint": None, "factory": None}, "cpu") is None
    with pytest.raises(ValueError):
        load_plugin({"checkpoint": "x.pt"}, "cpu")


def stub_factory(checkpoint, device, uses_covariates):
    f = Chronos2Forecaster(pipeline=StubPipeline(), uses_covariates=uses_covariates)
    return f


def test_plugin_factory_contract():
    f = load_plugin({"checkpoint": "x.pt", "factory": "tests.test_tsfm:stub_factory"}, "cpu")
    lv, q = f.predict_quantiles([{"target": np.ones(5)}], 3)
    assert q.shape == (1, 3, 3)


def test_pick_origins():
    rows = np.arange(100, 1100)
    o = pick_origins(rows, 50, context=512)
    assert o.size == 50 and rows[o].min() >= 511 and rows[o].max() == 1099
    assert np.all(np.diff(o) > 0)


def test_tsfm_end_to_end(tmp_path):
    write_books(tmp_path / "books", "AAA", ALL, n=600, seed=1)
    cfg = small_cfg(tmp_path, **{"paths.books": str(tmp_path / "books"),
                                 "paths.meta": str(tmp_path / "meta"),
                                 "paths.tables": str(tmp_path / "tables"),
                                 "paths.figures": str(tmp_path / "figures"),
                                 "tsfm.context": 50, "tsfm.n_origins": 40,
                                 "tsfm.calibration.min_events": 10})
    train_run(cfg, "AAA", "deepLOB", max_epochs=1, device="cpu", log=lambda m: None)
    assert tsfm_stock(cfg, "BBB", Chronos2Forecaster(pipeline=StubPipeline()),
                      log=lambda m: None) is None                     # no books, no run
    # labels rebuilt from the books (no trained model) equal the trained run's
    from lobpred.tsfm.run import reference_from_books
    rb = reference_from_books(cfg, "AAA")
    ref0 = np.load(tmp_path / "runs" / "train" / "AAA__deepLOB" / "preds_test.npz")
    for k in ("labels", "row", "ts_ns", "class_count_train", "class_count_val"):
        assert np.array_equal(rb[k], ref0[k]), k
    assert np.array_equal(rb["gamma"], ref0["gamma"], equal_nan=True)
    for cov in (False, True):
        f = tsfm_stock(cfg, "AAA", Chronos2Forecaster(pipeline=StubPipeline(), uses_covariates=cov),
                       log=lambda m: None)
        z = np.load(f)
        ref = np.load(tmp_path / "runs" / "train" / "AAA__deepLOB" / "preds_test.npz")
        assert 30 <= z["probs"].shape[0] <= 40 and z["row"].min() >= 49
        idx = np.searchsorted(ref["row"], z["row"])
        assert np.array_equal(ref["labels"][idx], z["labels"])
        assert np.allclose(z["probs"].astype(np.float64).sum(-1), 1, atol=1e-2)
    assert (tsfm_dir(cfg, "AAA", "chronos2_cov") / "done.json").exists()
    evaluate(cfg, reps=50, aggregate=1, log=lambda m: None)
    res = evaluate(cfg, reps=50, kind="tsfm", log=lambda m: None)
    assert set(res["metrics"]["model"]) == {"benchmark", "deepLOB", "chronos2_mid", "chronos2_cov",
                                            "chronos2_mid_cal", "chronos2_cov_cal"}
    fc = np.load(tsfm_dir(cfg, "AAA", "chronos2_mid") / "forecasts.npz")
    assert fc["val_qret"].shape[0] > 0 and fc["test_qret"].shape == (z["probs"].shape[0], 9, 3)
    assert np.array_equal(fc["test_row"], z["row"])
    zc = np.load(tsfm_dir(cfg, "AAA", "chronos2_cov_cal") / "preds_test.npz")
    assert np.array_equal(zc["row"], z["row"]) and np.array_equal(zc["labels"], z["labels"])
    assert np.allclose(zc["probs"].astype(np.float64).sum(-1), 1, atol=1e-2)
    import json
    info = json.loads((tsfm_dir(cfg, "AAA", "chronos2_cov_cal") / "done.json").read_text())
    assert any(h["calibrated"] for h in info["horizons"])
    assert not np.array_equal(zc["probs"], z["probs"])
    # rerun: forecasts are reused (no new forecasting), calibration recomputed from the saved file
    msgs = []
    tsfm_stock(cfg, "AAA", Chronos2Forecaster(pipeline=StubPipeline()), log=msgs.append)
    assert msgs[0].endswith("exists")
    assert res["metrics"]["n"].max() <= 40                              # restricted to the origins
    analyse(cfg, export=False, log=lambda m: None)
    assert (tmp_path / "figures" / "fig5_tsfm_vs_deeplob.png").exists()
    assert (tmp_path / "tables" / "summary_tsfm.tex").exists()


def test_calibration_recovers_signal():
    from lobpred.tsfm.calibrate import calibrate
    rng = np.random.default_rng(0)
    n, H, Q = 3000, 2, 3
    gamma = np.array([1.0, np.nan])
    def make(n):
        y = rng.integers(0, 3, n)
        centre = (y - 1) * 0.8 + rng.normal(0, 0.5, n)             # forecast median carries the label
        q = centre[:, None, None] + np.array([-0.3, 0.0, 0.3])[None, None, :] * 3   # over-dispersed
        lab = np.stack([y, np.full(n, -1)], 1)
        return np.repeat(q, H, 1), lab
    vq, vy = make(n)
    tq, ty = make(n)
    raw = np.full((n, H, 3), 1 / 3)
    p, info = calibrate(vq, vy, tq, gamma, raw)
    assert info[0]["calibrated"] and not info[1]["calibrated"]
    ce_cal = -np.log(p[np.arange(n), 0, ty[:, 0]]).mean()
    assert ce_cal < np.log(3) - 0.2                                  # clearly better than uniform
    assert np.allclose(p[:, 1], 1 / 3) and np.allclose(p.sum(-1), 1)
