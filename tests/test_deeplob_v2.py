"""deepLOB input v2 (prices relative to the mid in ticks) and the deepLOB_abs migration."""

import json

import numpy as np
import torch

from lobpred.features.dataset import build_stock_data
from lobpred.features.inputs import lob_features, lob_price_columns
from lobpred.models.deeplob import build_model
from lobpred.train.loop import INPUT_VERSION, train_run
from lobpred.train.migrate import migrate_deeplob_abs
from tests.synth_books import write_books
from tests.test_train import ALL, small_cfg


def book(shift=0):
    ap = np.array([[1_000_100, 1_000_200, 0], [1_000_300, 1_000_400, 1_000_500]]) + shift
    bp = np.array([[999_900, 999_800, 999_700], [1_000_100, 0, 0]]) + shift
    ap[0, 2] = bp[1, 1:] = 0                       # empty levels stay 0 after the shift
    q = np.array([[5, 6, 0], [7, 8, 9]])
    return {"ask_p": ap, "bid_p": bp, "ask_q": q, "bid_q": q[:, ::-1].copy()}


def test_relative_prices_in_ticks():
    x = lob_features(book()).reshape(2, 3, 4)
    # row 0: mid = 1_000_000 (= $100.00); ask 1 is 1 cent above, bid 1 one cent below
    assert x[0, :, 0].tolist() == [1.0, 2.0, 0.0] and x[0, :, 2].tolist() == [-1.0, -2.0, -3.0]
    assert x[1, 0, 0] == 1.0 and x[1, 0, 2] == -1.0 and x[1, 1:, 2].tolist() == [0.0, 0.0]
    assert x[0, :, 1].tolist() == [5, 6, 0]        # sizes untouched
    shifted = lob_features(book(shift=37_00 * 100))  # price level +$37: identical input
    assert torch.equal(x.reshape(2, -1), shifted)
    absx = lob_features(book(), relative=False).reshape(2, 3, 4)
    assert absx[0, 0, 0] == float(np.float32(100.01))
    assert lob_price_columns(8) == [0, 2, 4, 6]


def test_v2_zscore_only_sizes(tmp_path):
    cfg = small_cfg(tmp_path)
    write_books(tmp_path / "books", "AAA", ALL, n=600)
    d = build_stock_data(cfg, "AAA", "deepLOB", tmp_path / "books")
    pc = lob_price_columns(40)
    assert torch.all(d.norm["mean"][pc] == 0) and torch.all(d.norm["std"][pc] == 1)
    sc = [i for i in range(40) if i not in pc]
    assert torch.any(d.norm["mean"][sc] != 0)
    a = build_stock_data(cfg, "AAA", "deepLOB_abs", tmp_path / "books")
    assert torch.all(a.norm["mean"][pc] != 0)      # v1: prices z-scored with train-day stats
    assert torch.equal(d.y, a.y) and np.array_equal(d.gamma, a.gamma, equal_nan=True)   # same labels
    assert build_model(cfg, "deepLOB_abs")(a.x[:100].reshape(1, 100, 40)).shape[:2] == (1, 9)


def test_migration(tmp_path):
    cfg = small_cfg(tmp_path, **{"train.max_epochs": 1})
    write_books(tmp_path / "books", "BBB", ALL, n=400)
    runs = tmp_path / "runs"
    old = runs / "train" / "AAA__deepLOB"                # a v1 run: no input_version
    old.mkdir(parents=True)
    (old / "done.json").write_text(json.dumps({"stock": "AAA", "rep": "deepLOB"}))
    (old / "preds_test.npz").write_bytes(b"x")
    (runs / "train" / "CCC__deepLOB").mkdir()          # empty dir: left alone
    (runs / "oop" / "AAA__deepLOB").mkdir(parents=True)
    (runs / "oop" / "AAA__deepLOB" / "preds_test.npz").write_bytes(b"x")
    train_run(cfg, "BBB", "deepLOB", device="cpu", books_dir=tmp_path / "books", log=lambda m: None)
    assert json.loads((runs / "train" / "BBB__deepLOB" / "done.json").read_text())["input_version"] \
        == INPUT_VERSION["deepLOB"]
    assert len(migrate_deeplob_abs(runs, dry_run=True, log=lambda m: None)) == 2
    assert old.exists()
    moved = migrate_deeplob_abs(runs, log=lambda m: None)
    assert sorted(d.name for _, d in moved) == ["AAA__deepLOB_abs", "AAA__deepLOB_abs"]
    assert (runs / "train" / "AAA__deepLOB_abs" / "done.json").exists() and not old.exists()
    assert (runs / "train" / "BBB__deepLOB").exists() and (runs / "train" / "CCC__deepLOB").exists()
    assert migrate_deeplob_abs(runs, log=lambda m: None) == []     # idempotent
