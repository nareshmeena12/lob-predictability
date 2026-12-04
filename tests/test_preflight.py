"""Preflight runs every stage on one stock and reports PASS/FAIL (CPU, stub foundation model)."""

from lobpred.preflight import format_table, run_preflight
from lobpred.tsfm.chronos2 import Chronos2Forecaster
from tests.synth_books import write_books
from tests.test_train import ALL, small_cfg
from tests.test_tsfm import StubPipeline


def stub_forecasters(cfg, device, log):
    return [Chronos2Forecaster(pipeline=StubPipeline()),
            Chronos2Forecaster(pipeline=StubPipeline(), uses_covariates=True)]


def test_preflight_all_stages_pass(tmp_path):
    write_books(tmp_path / "books", "AAA", ALL, n=500, seed=4)
    cfg = small_cfg(tmp_path, **{"paths.books": str(tmp_path / "books"),
                                 "paths.meta": str(tmp_path / "meta"), "tsfm.context": 50})
    rows = run_preflight(cfg, "AAA", tmp_path / "pf", device="cpu", n_origins=30, mcs_reps=30,
                         forecasters_fn=stub_forecasters, log=lambda m: None)
    table = format_table(rows)
    assert [r["stage"] for r in rows] == ["train_deepLOB", "train_deepOF", "train_deepVOL", "pooled",
                                          "tsfm_load", "tsfm_chronos2_mid", "tsfm_chronos2_cov",
                                          "evaluate", "analyse"], table
    assert all(r["status"] == "PASS" for r in rows), table
    assert all(r["samples_per_s"] for r in rows if r["stage"].startswith("train_"))
    assert "PASS: 9/9" in table
    assert (tmp_path / "pf" / "preflight.json").exists()
    assert not (tmp_path / "runs").exists()          # real runs untouched


def test_preflight_reports_failures(tmp_path):
    cfg = small_cfg(tmp_path, **{"paths.books": str(tmp_path / "nobooks")})
    rows = run_preflight(cfg, "ZZZ", tmp_path / "pf", device="cpu", stages=("train", "analyse"),
                         log=lambda m: None)
    assert all(r["status"] == "FAIL" for r in rows)
    assert "FAIL: 0/4" in format_table(rows)
