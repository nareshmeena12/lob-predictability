"""Phase 2 pooled model: split rule, balanced sampling, train -> predict -> fine-tune -> evaluate (CPU)."""

import numpy as np
import pandas as pd
import torch

from lobpred.eval.mcs import model_sets
from lobpred.eval.pipeline import analyse, evaluate
from lobpred.train.loop import masked_ce, train_run
from lobpred.train.pooled import (MODEL_POOLED, MODEL_ZEROSHOT, PooledData, finetune_dir,
                                  finetune_stock, pooled_dir, pooled_split, predict_pooled,
                                  train_pooled)
from lobpred.features.dataset import build_stock_data
from tests.synth_books import write_books
from tests.test_train import ALL, small_cfg

ENTRIES = [{"symbol": f"S{d}{i}", "decile": d} for d in range(1, 11) for i in range(2)]


def test_split_rule_and_override(tmp_path):
    cfg = small_cfg(tmp_path)
    train, hold = pooled_split(cfg, ENTRIES)
    assert hold == ["S21", "S41", "S61", "S81", "S101"] and len(train) == 15
    assert not set(train) & set(hold)
    cfg["pooled"]["holdout_stocks"] = ["S11"]
    train, hold = pooled_split(cfg, ENTRIES)
    assert hold == ["S11"] and len(train) == 19


def test_per_sample_weights_match_per_stock_weights():
    torch.manual_seed(0)
    logits, y = torch.randn(6, 9, 3), torch.randint(0, 3, (6, 9))
    w = torch.rand(9, 3) + 0.5
    assert torch.allclose(masked_ce(logits, y, w), masked_ce(logits, y, w.expand(6, 9, 3)))


def test_balanced_sampling(tmp_path):
    cfg = small_cfg(tmp_path)
    for i, s in enumerate(["AAA", "BBB"]):
        write_books(tmp_path / "books", s, ALL, n=300 + 400 * i, seed=10 * i)
    parts = [build_stock_data(cfg, s, "deepOF", tmp_path / "books") for s in ["AAA", "BBB"]]
    pd_ = PooledData(parts, torch.device("cpu"))
    assert pd_.n_train[0] < pd_.n_train[1]
    ends, sid = pd_.epoch_samples(50, torch.Generator().manual_seed(0))
    assert (sid == 0).sum() == 50 and (sid == 1).sum() == 50
    # stock 1's windows come from its own rows (offset past stock 0)
    assert ends[sid == 1].min() >= parts[0].x.shape[0]
    assert set(ends[sid == 1].tolist()) <= set(pd_.ends["train"][1].tolist())


def test_pooled_end_to_end(tmp_path):
    stocks = ["AAA", "BBB", "CCC"]
    for i, s in enumerate(stocks):
        write_books(tmp_path / "books", s, ALL, n=400, seed=7 * i)
    cfg = small_cfg(tmp_path, **{"paths.books": str(tmp_path / "books"),
                                 "paths.meta": str(tmp_path / "meta"),
                                 "paths.tables": str(tmp_path / "tables"),
                                 "paths.figures": str(tmp_path / "figures"),
                                 "pooled.enabled": True, "pooled.train_stocks": ["AAA", "BBB"],
                                 "pooled.holdout_stocks": ["CCC"], "pooled.finetune_epochs": 1})
    kw = dict(device="cpu", log=lambda m: None)
    for s in stocks:                                     # per-stock deepOF baselines
        train_run(cfg, s, "deepOF", max_epochs=1, **kw)
    train, hold = pooled_split(cfg)
    summ = train_pooled(cfg, max_epochs=2, **kw)
    assert summ["epochs"] == 2 and (pooled_dir(cfg) / "best.pt").exists()
    assert train_pooled(cfg, **kw) == summ               # finished -> skipped
    predict_pooled(cfg, train, MODEL_POOLED, **kw)
    predict_pooled(cfg, hold, MODEL_ZEROSHOT, **kw)
    ft = finetune_stock(cfg, "CCC", **kw)
    assert ft["epochs"] == 1 and ft["init_state"].endswith("best.pt")
    assert (finetune_dir(cfg, "CCC") / "preds_test.npz").exists()
    # pooled predictions share labels with the per-stock run (same gamma, same test events)
    a = np.load(tmp_path / "runs" / "pooled" / "AAA__pooled" / "preds_test.npz")
    b = np.load(tmp_path / "runs" / "train" / "AAA__deepOF" / "preds_test.npz")
    assert np.array_equal(a["labels"], b["labels"]) and np.array_equal(a["row"], b["row"])

    res = evaluate(cfg, reps=50, aggregate=1, log=lambda m: None)
    models = res["metrics"].groupby("stock")["model"].apply(set).to_dict()
    assert models["AAA"] == {"benchmark", "deepOF", "pooled"}
    assert models["CCC"] == {"benchmark", "deepOF", "zeroshot", "finetuned"}
    assert set(res["mcs"]["set"]) == {"core", "all", "pooled"}
    out = analyse(cfg, export=False, log=lambda m: None)
    roles = out["by_stock"].set_index("stock")["pooled_role"]
    assert roles["AAA"] == "in-sample" and roles["CCC"] == "held-out"
    assert {"AAA", "CCC"} <= set(out["predictability_horizon_pooled"])
    assert (tmp_path / "figures" / "fig4_pooled_vs_per_stock.png").stat().st_size > 10_000
    assert set(out["predictability_horizon"]) == set(stocks)


def test_model_sets():
    s = model_sets(["benchmark", "deepLOB", "deepOF", "deepVOL", "pooled"])
    assert s["core"] == ["benchmark", "deepLOB", "deepOF", "deepVOL"]
    assert s["all"][-1] == "pooled"
    assert "all" not in model_sets(["benchmark", "deepLOB"])
    assert s["pooled"] == ["benchmark", "pooled"]
    z = model_sets(["deepLOB", "deepOF", "deepVOL", "zeroshot", "finetuned", "deepLOB_abs"])
    assert z["pooled"] == ["benchmark", "zeroshot"] and "deepLOB_abs" in z["all"]
    assert "deepLOB_abs" not in z["core"] and "pooled" not in model_sets(["deepLOB"])
