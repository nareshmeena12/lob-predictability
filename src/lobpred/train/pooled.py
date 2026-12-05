"""Phase 2: one model pooled across stocks, zero-shot transfer and fine-tuning.

* Split (fixed, stratified by decile): `pooled.train_stocks` / `pooled.holdout_stocks`
  from the config, or by default the 2nd stock of each decile in `pooled.holdout_deciles`
  (deciles 2, 4, 6, 8, 10 -> 5 held-out, 15 training stocks for the full plan).
* Data: each stock is featurised exactly as in Phase 1 (`build_stock_data`: per-stock
  z-score, gamma and class weights from that stock's training days only), then the
  stocks are concatenated on the device. Windows never cross stocks or days because
  window ends come from each stock's own splits.
* Balanced sampling: every epoch draws `samples_per_stock` training windows from each
  stock (default: median training-set size; without replacement when the stock has
  enough, with replacement otherwise). Each sample is weighted by its own stock's class
  weights. Validation = mean over stocks of the per-stock validation CE.
* Checkpoint/resume as `train_run` (last.pt every epoch, best.pt, done.json).
* Predictions: in-sample stocks -> runs/pooled/<S>__pooled/preds_test.npz; held-out
  stocks -> runs/pooled/<S>__zeroshot/preds_test.npz (held-out normalisation and gamma
  come from the held-out stock's own training days; no weights are trained on it).
* Fine-tuning: `train_run` initialised from the pooled best.pt on the held-out stock's
  training days, at most `pooled.finetune_epochs` epochs, lr `pooled.finetune_lr`
  -> runs/finetune/<S>__finetuned/.
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from ..config import REPO_ROOT
from ..features.dataset import StockData, build_stock_data
from ..models.deeplob import build_model, n_params
from ..runlog import git_hash, write_json
from .compile import SafeForward, clean_state, train_step
from .loop import (Batcher, _save_atomic, update_json, ce_per_horizon, masked_ce, pick_amp, pick_device,
                   predict, rng_state, save_preds, seed_epoch, train_run)

MODEL_POOLED, MODEL_ZEROSHOT, MODEL_FINETUNED = "pooled", "zeroshot", "finetuned"


# ------------------------------------------------------------------ split / paths
def stock_entries(cfg: dict) -> list[dict]:
    import yaml
    doc = yaml.safe_load((REPO_ROOT / cfg["data"]["stocks_file"]).read_text(encoding="utf-8")) or {}
    return [s if isinstance(s, dict) else {"symbol": str(s)} for s in doc.get("stocks") or []]


def pooled_split(cfg: dict, entries: list[dict] | None = None) -> tuple[list[str], list[str]]:
    """(train, holdout) stock lists; explicit config lists win over the decile rule."""
    pc = cfg["pooled"]
    entries = stock_entries(cfg) if entries is None else entries
    symbols = [e["symbol"] for e in entries]
    hold = pc.get("holdout_stocks")
    train = pc.get("train_stocks")
    if hold is None:
        hold = []
        for d in pc["holdout_deciles"]:
            in_d = [e["symbol"] for e in entries if e.get("decile") == d]
            if len(in_d) >= 2:
                hold.append(in_d[1])
    if train is None:
        train = [s for s in symbols if s not in hold]
    if set(train) & set(hold):
        raise ValueError(f"pooled train and holdout overlap: {sorted(set(train) & set(hold))}")
    return list(train), list(hold)


def pooled_dir(cfg: dict) -> Path:
    return Path(cfg["paths"]["runs"]) / "pooled" / f"model_{cfg['pooled']['rep']}"


def pooled_pred_dir(cfg: dict, stock: str, model: str) -> Path:
    return Path(cfg["paths"]["runs"]) / "pooled" / f"{stock}__{model}"


def finetune_dir(cfg: dict, stock: str, rep: str | None = None) -> Path:
    return Path(cfg["paths"]["runs"]) / "finetune" / f"{stock}__{MODEL_FINETUNED}"


# ------------------------------------------------------------------ pooled data
class PooledData:
    """Concatenation of per-stock StockData on one device."""

    def __init__(self, parts: list[StockData], device: torch.device):
        self.stocks = [p.stock for p in parts]
        self.rep = parts[0].rep
        offs = np.cumsum([0] + [p.x.shape[0] for p in parts])
        self.x = torch.cat([p.x.cpu() for p in parts]).to(device)
        self.y = torch.cat([p.y.cpu().to(torch.int8) for p in parts]).to(device)
        self.ends = {s: [(p.splits[s].ends.cpu() + int(o)).to(device) for p, o in zip(parts, offs)]
                     for s in ("train", "val")}
        self.w = torch.as_tensor(np.stack([p.class_weights for p in parts]), dtype=torch.float32,
                                 device=device)
        self.n_train = [int(e.numel()) for e in self.ends["train"]]

    def epoch_samples(self, per_stock: int, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """Balanced (ends, stock id) for one epoch, shuffled."""
        ends, sid = [], []
        for i, e in enumerate(self.ends["train"]):
            n = e.numel()
            if n == 0:
                continue
            idx = torch.randperm(n, generator=g)[:per_stock] if n >= per_stock \
                else torch.randint(n, (per_stock,), generator=g)
            ends.append(e[idx.to(e.device)])
            sid.append(torch.full((idx.numel(),), i, dtype=torch.int64, device=e.device))
        ends, sid = torch.cat(ends), torch.cat(sid)
        perm = torch.randperm(ends.numel(), generator=g).to(ends.device)
        return ends[perm], sid[perm]


def _load_parts(cfg, stocks, rep, books_dir, meta_dir, max_rows_per_day, log):
    parts = []
    for s in stocks:
        t0 = time.time()
        d = build_stock_data(cfg, s, rep, books_dir, meta_dir, device="cpu",
                             max_rows_per_day=max_rows_per_day)
        parts.append(d)
        log(f"pooled: {s} loaded in {time.time() - t0:.1f}s "
            f"({d.splits['train'].ends.numel():,} train / {d.splits['val'].ends.numel():,} val)")
    return parts


# ------------------------------------------------------------------ training
def train_pooled(cfg: dict, *, stocks: list[str] | None = None, books_dir: Path | None = None,
                 meta_dir: Path | None = None, run_dir: Path | None = None,
                 device: str | None = None, max_epochs: int | None = None,
                 max_rows_per_day: int | None = None, max_batches_per_epoch: int | None = None,
                 log: Callable[[str], None] = print) -> dict:
    tc, pc = cfg["train"], cfg["pooled"]
    rep = pc["rep"]
    run_dir = Path(run_dir or pooled_dir(cfg))
    run_dir.mkdir(parents=True, exist_ok=True)
    done = run_dir / "done.json"
    if done.exists():
        log(f"pooled {rep}: finished earlier ({done})")
        return json.loads(done.read_text())
    train_stocks, hold = pooled_split(cfg) if stocks is None else (stocks, [])
    t_start = time.time()
    dev = pick_device(device)
    amp = pick_amp(dev, tc.get("amp_dtype", "auto"))
    max_epochs = max_epochs or pc.get("max_epochs") or tc["max_epochs"]
    books_dir = Path(books_dir or cfg["paths"]["books"])
    meta_dir = Path(meta_dir or cfg["paths"]["meta"])

    parts = _load_parts(cfg, train_stocks, rep, books_dir, meta_dir, max_rows_per_day, log)
    data = PooledData(parts, dev)
    vals = [p.splits["val"].ends.numel() for p in parts]
    del parts
    per_stock = int(pc.get("samples_per_stock") or max(1, np.median(data.n_train)))
    log(f"pooled {rep}: {len(data.stocks)} stocks, rows {data.x.shape[0]:,}, "
        f"{per_stock:,} samples per stock per epoch, amp {amp[1] if amp[0] else 'off'}")

    seed_epoch(tc["seed"], -1)
    model = build_model(cfg, rep).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=tc["lr"], betas=tuple(tc["betas"]), eps=tc["eps"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp[2])
    fwd = SafeForward(model, tc.get("compile", False), log)
    batcher = Batcher(None, cfg["inputs"]["lookback"], x=data.x, y=data.y, rep=rep)
    B, eval_b = tc["batch_size"], tc.get("eval_batch_size", 4096)
    weighted = tc.get("weighted_ce", True)

    last = run_dir / "last.pt"
    start, best_val, bad, history = 0, float("inf"), 0, []
    if last.exists():
        ck = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(clean_state(ck["model"]))
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        start, best_val, bad, history = ck["epoch"] + 1, ck["best_val"], ck["bad_epochs"], ck["history"]
        log(f"pooled {rep}: resumed after epoch {ck['epoch']} (best val {best_val:.5f})")
    write_json({"rep": rep, "train_stocks": train_stocks, "holdout_stocks": hold,
                "samples_per_stock": per_stock, "n_train_per_stock": dict(zip(data.stocks, data.n_train)),
                "n_val_per_stock": dict(zip(data.stocks, vals)), "n_params": n_params(model),
                "git": git_hash(), "device": str(dev), **fwd.info(), "config": cfg}, run_dir / "run.json")

    for epoch in range(start, max_epochs):
        if bad >= tc["patience"]:
            break
        g = seed_epoch(tc["seed"], epoch)
        ends, sid = data.epoch_samples(per_stock, g)
        model.train()
        t_ep, tot, nb = time.time(), 0.0, 0
        for i in range(0, ends.numel(), B):
            if max_batches_per_epoch is not None and nb >= max_batches_per_epoch:
                break
            xb, yb = batcher(ends[i:i + B])
            wb = data.w[sid[i:i + B]] if weighted else None
            loss = train_step(fwd, xb, yb, lambda lg, y: masked_ce(lg, y, wb), opt, scaler, amp, dev.type)
            tot += loss.item()
            nb += 1
        if dev.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t_ep
        n_seen = min(ends.numel(), nb * B)
        per = []
        for e in data.ends["val"]:
            if e.numel():
                pv, yv = predict(fwd, batcher, e, eval_b, amp)
                per.append(float(ce_per_horizon(pv, yv).mean()))
        val_ce = float(np.mean(per)) if per else float("nan")
        improved = val_ce < best_val
        if improved:
            best_val, bad = val_ce, 0
            _save_atomic(model.state_dict(), run_dir / "best.pt")
        else:
            bad += 1
        history.append({"epoch": epoch, "train_loss": tot / max(nb, 1), "val_ce": val_ce,
                        "val_ce_per_stock": per, "samples_per_s": n_seen / max(dt, 1e-9),
                        "epoch_s": dt, "improved": improved, "compiled": fwd.active})
        _save_atomic({"model": model.state_dict(), "optimizer": opt.state_dict(),
                      "scaler": scaler.state_dict(), "epoch": epoch, "best_val": best_val,
                      "bad_epochs": bad, "history": history, "rng": rng_state()}, last)
        log(f"pooled {rep} epoch {epoch}: train {tot / max(nb, 1):.5f}  val CE {val_ce:.5f}"
            f"{' *' if improved else ''}  {n_seen / max(dt, 1e-9):,.0f} samples/s"
            f"  ({'compiled' if fwd.active else 'eager'})")
        update_json(run_dir / "run.json", fwd.info())

    sps = [h["samples_per_s"] for h in history]
    summary = {"rep": rep, "train_stocks": train_stocks, "holdout_stocks": hold,
               "epochs": len(history), "best_val_ce": best_val,
               "best_epoch": int(np.argmin([h["val_ce"] for h in history])) if history else None,
               "samples_per_s_median": float(np.median(sps)) if sps else None,
               "wall_s": time.time() - t_start, "history": history, **fwd.info(), "git": git_hash()}
    write_json(summary, done)
    return json.loads(done.read_text())


# ------------------------------------------------------------------ predictions
def predict_pooled(cfg: dict, stocks: list[str], model_name: str, *, model_dir: Path | None = None,
                   books_dir: Path | None = None, meta_dir: Path | None = None,
                   device: str | None = None, max_rows_per_day: int | None = None,
                   force: bool = False, log: Callable[[str], None] = print) -> list[Path]:
    """Pooled best.pt -> test predictions per stock (model_name 'pooled' or 'zeroshot')."""
    rep = cfg["pooled"]["rep"]
    model_dir = Path(model_dir or pooled_dir(cfg))
    dev = pick_device(device)
    amp = pick_amp(dev, cfg["train"].get("amp_dtype", "auto"))
    model = build_model(cfg, rep).to(dev)
    model.load_state_dict(clean_state(torch.load(model_dir / "best.pt", map_location=dev, weights_only=True)))
    out = []
    for s in stocks:
        f = pooled_pred_dir(cfg, s, model_name) / "preds_test.npz"
        if f.exists() and not force:
            log(f"{s} {model_name}: predictions exist")
            out.append(f)
            continue
        t0 = time.time()
        data = build_stock_data(cfg, s, rep, Path(books_dir or cfg["paths"]["books"]),
                                Path(meta_dir or cfg["paths"]["meta"]), device=dev,
                                max_rows_per_day=max_rows_per_day)
        pt, yt = predict(model, Batcher(data, cfg["inputs"]["lookback"]), data.splits["test"].ends,
                         cfg["train"].get("eval_batch_size", 4096), amp)
        save_preds(f, cfg, data, pt, yt)
        write_json({"stock": s, "model": model_name, "rep": rep, "model_dir": str(model_dir),
                    "test_ce_per_horizon": ce_per_horizon(pt, yt), "git": git_hash()},
                   f.parent / "done.json")
        log(f"{s} {model_name}: {yt.shape[0]:,} test events in {time.time() - t0:.1f}s")
        out.append(f)
        del data
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return out


def finetune_stock(cfg: dict, stock: str, *, model_dir: Path | None = None, run_dir: Path | None = None,
                   **kw) -> dict:
    """Fine-tune the pooled model on one (held-out) stock's training days."""
    pc = cfg["pooled"]
    c = copy.deepcopy(cfg)
    c["train"]["lr"] = pc["finetune_lr"]
    return train_run(c, stock, pc["rep"], run_dir=run_dir or finetune_dir(cfg, stock),
                     max_epochs=kw.pop("max_epochs", None) or pc["finetune_epochs"],
                     init_state=Path(model_dir or pooled_dir(cfg)) / "best.pt", **kw)
