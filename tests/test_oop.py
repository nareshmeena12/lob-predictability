"""Phase 2 out-of-period check: trained per-stock models on extra days, missing symbols skipped."""

import json

import numpy as np
import polars as pl

from lobpred.eval.oop import run_oop
from lobpred.eval.pipeline import analyse, evaluate
from lobpred.train.loop import train_run
from tests.synth_books import write_books
from tests.test_train import ALL, small_cfg

OOP = ["2019-12-30", "2020-01-30"]


def test_oop_end_to_end(tmp_path):
    write_books(tmp_path / "books", "AAA", ALL + OOP, n=400, seed=2)
    write_books(tmp_path / "books", "BBB", ALL, n=400, seed=5)          # BBB did not exist in 2019
    cfg = small_cfg(tmp_path, **{"paths.books": str(tmp_path / "books"),
                                 "paths.meta": str(tmp_path / "meta"),
                                 "paths.tables": str(tmp_path / "tables"),
                                 "paths.figures": str(tmp_path / "figures"),
                                 "oop.days": OOP, "oop.reps": ["deepLOB"]})
    (tmp_path / "meta").mkdir()
    pl.DataFrame({"symbol": ["AAA", "AAA"], "day": OOP, "ok": [True, False],
                  "failed": [None, "crossed"], "halted": [False, False]}).write_parquet(
        tmp_path / "meta" / "validation.parquet")
    for s in ("AAA", "BBB"):
        train_run(cfg, s, "deepLOB", max_epochs=1, device="cpu", log=lambda m: None)
    res = run_oop(cfg, ["AAA", "BBB", "CCC"], device="cpu", log=lambda m: None)
    assert res["done"] == ["AAA__deepLOB"]
    assert "validation failed" in res["skipped"]["AAA__deepLOB"]["2020-01-30"]
    assert "no book" in res["skipped"]["BBB__deepLOB"]["2019-12-30"]
    assert "no trained model" in res["skipped"]["CCC__deepLOB"]["*"]
    z = np.load(tmp_path / "runs" / "oop" / "AAA__deepLOB" / "preds_test.npz")
    ref = np.load(tmp_path / "runs" / "train" / "AAA__deepLOB" / "preds_test.npz")
    assert z["days"].tolist() == ["2019-12-30"]
    assert np.array_equal(z["gamma"], ref["gamma"], equal_nan=True)   # 2025 thresholds reused
    assert np.array_equal(z["class_count_train"], ref["class_count_train"])
    evaluate(cfg, reps=50, aggregate=1, log=lambda m: None)
    om = evaluate(cfg, reps=50, aggregate=1, kind="oop", log=lambda m: None)["metrics"]
    assert set(om["stock"]) == {"AAA"} and set(om["model"]) == {"benchmark", "deepLOB"}
    analyse(cfg, export=False, log=lambda m: None)
    assert (tmp_path / "tables" / "summary_oop.csv").exists()
    sk = json.loads((tmp_path / "tables" / "oop_skipped.json").read_text())
    assert "BBB__deepLOB" in sk["skipped"]
