"""Phase 2: out-of-period check. Trained per-stock models applied to 2019/2020 days (inference only).

For every stock x rep with a finished Phase 1 run, the stock's data are rebuilt with the
out-of-period days as the test split. Training-day statistics (z-score, gamma, class
weights, benchmark counts) are recomputed from the same 2025 training days, so they are
identical to the ones the model was trained with, and the 2019 labels use the 2025 gamma.
Stock-days without a book (symbol not listed then), halted or failing validation are
skipped and logged. Output: runs/oop/<STOCK>__<rep>/preds_test.npz (M5 format) and
runs/oop/skipped.json.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Callable

import polars as pl
import torch

from ..features.dataset import build_stock_data
from ..models.deeplob import build_model
from ..runlog import git_hash, write_json
from ..train.loop import Batcher, ce_per_horizon, pick_amp, pick_device, predict, run_dir_for, save_preds


def oop_dir(cfg: dict, stock: str, rep: str) -> Path:
    return Path(cfg["paths"]["runs"]) / "oop" / f"{stock}__{rep}"


def usable_days(cfg: dict, stock: str, days: list[str], books_dir: Path, meta_dir: Path) -> tuple[list[str], dict]:
    """Out-of-period days with a book that passed validation (reason for every skipped day)."""
    val = pl.read_parquet(meta_dir / "validation.parquet") if (meta_dir / "validation.parquet").exists() \
        else None
    ok, why = [], {}
    for d in days:
        if not (books_dir / stock / f"{d}.parquet").exists():
            why[d] = "no book (symbol not in that day's directory, or not built)"
            continue
        if val is not None:
            r = val.filter((pl.col("symbol") == stock) & (pl.col("day") == d))
            if r.height and not bool(r["ok"][0]):
                why[d] = f"validation failed: {r['failed'][0]}"
                continue
            if r.height and bool(r["halted"][0]):
                why[d] = "halted"
                continue
        ok.append(d)
    return ok, why


def oop_stock(cfg: dict, stock: str, rep: str, *, books_dir: Path | None = None,
              meta_dir: Path | None = None, device: str | None = None, force: bool = False,
              log: Callable[[str], None] = print) -> tuple[Path | None, dict]:
    books_dir = Path(books_dir or cfg["paths"]["books"])
    meta_dir = Path(meta_dir or cfg["paths"]["meta"])
    out = oop_dir(cfg, stock, rep) / "preds_test.npz"
    best = run_dir_for(cfg, stock, rep) / "best.pt"
    if not best.exists():
        return None, {"*": f"no trained model ({best})"}
    days, why = usable_days(cfg, stock, cfg["oop"]["days"], books_dir, meta_dir)
    if not days:
        return None, why
    if out.exists() and not force:
        log(f"{stock} {rep}: out-of-period predictions exist")
        return out, why
    t0 = time.time()
    c = copy.deepcopy(cfg)
    c["data"]["days"]["test"] = days
    dev = pick_device(device)
    amp = pick_amp(dev, cfg["train"].get("amp_dtype", "auto"))
    data = build_stock_data(c, stock, rep, books_dir, meta_dir, device=dev)
    model = build_model(cfg, rep).to(dev)
    model.load_state_dict(torch.load(best, map_location=dev, weights_only=True))
    pt, yt = predict(model, Batcher(data, cfg["inputs"]["lookback"]), data.splits["test"].ends,
                     cfg["train"].get("eval_batch_size", 4096), amp)
    save_preds(out, cfg, data, pt, yt)
    write_json({"stock": stock, "rep": rep, "days": days, "skipped_days": why,
                "n_events": int(yt.shape[0]), "test_ce_per_horizon": ce_per_horizon(pt, yt),
                "seconds": time.time() - t0, "git": git_hash()}, out.parent / "done.json")
    log(f"{stock} {rep}: {yt.shape[0]:,} out-of-period events on {days} in {time.time() - t0:.1f}s")
    return out, why


def run_oop(cfg: dict, stocks: list[str], reps: list[str] | None = None, *, device: str | None = None,
            force: bool = False, log: Callable[[str], None] = print, **kw) -> dict:
    reps = reps or cfg["oop"]["reps"]
    skipped: dict[str, dict] = {}
    done = []
    for s in stocks:
        for r in reps:
            f, why = oop_stock(cfg, s, r, device=device, force=force, log=log, **kw)
            if why:
                skipped[f"{s}__{r}"] = why
            if f is None:
                log(f"{s} {r}: skipped ({why})")
            else:
                done.append(f"{s}__{r}")
    write_json({"done": done, "skipped": skipped, "days": cfg["oop"]["days"]},
               Path(cfg["paths"]["runs"]) / "oop" / "skipped.json")
    return {"done": done, "skipped": skipped}
