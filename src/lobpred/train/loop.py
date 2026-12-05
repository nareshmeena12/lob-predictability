"""DataLoader-free training of one stock x representation (SPEC §7, CLAUDE.md Colab rules).

* Data: `build_stock_data` puts the whole stock on the device; batches are index
  tensors and windows are gathered by index arithmetic.
* Loss: per horizon, the class-weighted cross-entropy averaged over valid samples
  (paper App. A.1.2: (1/|I|) sum w_c * CE); the 9 horizons are averaged.
* Adam(lr 0.01, betas (0.9, 0.999), eps 1); AMP auto: bf16 on compute capability >= 8
  (A100/L4), fp16 + GradScaler below (T4), fp32 on CPU.
* Early stopping on the mean *unweighted* validation CE over the 9 heads.
* Every epoch: atomic `last.pt` (model, optimizer, scaler, epoch, best val, patience
  counter, history, RNG states); `best.pt` when validation improves. A rerun resumes
  from `last.pt`; `done.json` marks a finished run (skipped on rerun).
* Epoch e is seeded with seed + 1000 e (shuffle and dropout), so an interrupted and
  resumed run reproduces an uninterrupted one exactly on CPU.
* After training: the best model predicts every test-day event ->
  `preds_test.npz`: probs float16 (n, H, 3), labels int8 (n, H), day_idx into days,
  row (event index within the preprocessed test day), ts_ns, train/val class frequencies
  of the training windows and class counts over all labelled train/val events (the M7
  benchmark = train+val label distribution, paper App. A.4.2).
"""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from ..features.dataset import StockData, build_stock_data
from ..features.inputs import gather_windows, max_scale, window_offsets
from ..models.deeplob import build_model, n_params
from ..runlog import git_hash, write_json
from .compile import SafeForward, clean_state, train_step


# ------------------------------------------------------------------ helpers
# recorded in run.json / done.json; scripts/migrate_deeplob_abs.py renames deepLOB runs without it
INPUT_VERSION = {"deepLOB": "v2_mid_relative_ticks", "deepLOB_abs": "v1_absolute_prices"}


def run_dir_for(cfg: dict, stock: str, rep: str) -> Path:
    return Path(cfg["paths"]["runs"]) / "train" / f"{stock}__{rep}"


def pick_device(device: str | None = None) -> torch.device:
    if device:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def pick_amp(device: torch.device, amp_dtype: str = "auto") -> tuple[bool, torch.dtype, bool]:
    """(enabled, dtype, use_grad_scaler)."""
    if device.type != "cuda" or amp_dtype in ("off", "fp32", None):
        return False, torch.float32, False
    if amp_dtype == "bf16" or (amp_dtype == "auto" and torch.cuda.get_device_capability(device)[0] >= 8):
        return True, torch.bfloat16, False
    return True, torch.float16, True


def seed_epoch(seed: int, epoch: int) -> torch.Generator:
    s = seed + 1000 * epoch
    random.seed(s)
    np.random.seed(s % 2**32)
    torch.manual_seed(s)
    return torch.Generator().manual_seed(s)


def rng_state() -> dict:
    st = {"python": random.getstate(), "numpy": np.random.get_state(),
          "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def masked_ce(logits: torch.Tensor, y: torch.Tensor, w: torch.Tensor | None = None) -> torch.Tensor:
    """Mean over horizons of the (weighted) per-horizon CE over valid labels (y >= 0).

    w: (H, 3) class weights, or (B, H, 3) per-sample weights (pooled model: each sample
    carries its own stock's weights)."""
    logits = logits.float()
    mask = y >= 0
    yc = y.clamp_min(0)
    nll = -F.log_softmax(logits, dim=-1).gather(-1, yc.unsqueeze(-1)).squeeze(-1)
    if w is not None and w.dim() == 3:
        nll = nll * w.gather(-1, yc.unsqueeze(-1)).squeeze(-1)
    elif w is not None:
        nll = nll * w[torch.arange(y.shape[1], device=y.device)[None, :], yc]
    per_h = (nll * mask).sum(0) / mask.sum(0).clamp_min(1)
    return per_h.mean()


def update_json(path: Path, fields: dict) -> None:
    """Merge fields into an existing JSON file (run.json: compile status after each epoch)."""
    if path.exists():
        write_json({**json.loads(path.read_text()), **fields}, path)


def _save_atomic(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


class Batcher:
    """Turns window-end indices into model inputs (index arithmetic, no copies of x).

    Built from a StockData, or from raw (x, y, rep) tensors (pooled data)."""

    def __init__(self, data: StockData | None, lookback: int, x: torch.Tensor | None = None,
                 y: torch.Tensor | None = None, rep: str | None = None):
        self.x, self.y, self.rep = (data.x, data.y, data.rep) if data is not None else (x, y, rep)
        self.off = window_offsets(lookback, self.x.device)

    def __call__(self, ends: torch.Tensor):
        xb = gather_windows(self.x, ends, self.off)
        if self.rep == "deepVOL":
            xb = max_scale(xb)
        return xb, self.y[ends].long()


@torch.no_grad()
def predict(model, batcher: Batcher, ends: torch.Tensor, batch: int, amp) -> tuple[torch.Tensor, torch.Tensor]:
    """Softmax probabilities (n, H, 3) float32 on CPU and labels (n, H)."""
    model.eval()
    probs, ys = [], []
    for i in range(0, ends.numel(), batch):
        xb, yb = batcher(ends[i:i + batch])
        with torch.autocast(xb.device.type, dtype=amp[1], enabled=amp[0]):
            lg = model(xb)
        probs.append(F.softmax(lg.float(), dim=-1).cpu())
        ys.append(yb.cpu())
    if not probs:
        return torch.empty(0, 0, 3), torch.empty(0, 0, dtype=torch.int64)
    return torch.cat(probs), torch.cat(ys)


def ce_per_horizon(probs: torch.Tensor, y: torch.Tensor) -> np.ndarray:
    mask = y >= 0
    p = probs.gather(-1, y.clamp_min(0).unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)
    return ((-p.log() * mask).sum(0) / mask.sum(0).clamp_min(1)).numpy()


def save_preds(path: Path, cfg: dict, data: StockData, probs: torch.Tensor, y: torch.Tensor) -> Path:
    """Test predictions in the M5 format (atomic): probs f16 (n, H, 3), labels, keys, class stats."""
    te = data.splits["test"]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    days, day_idx = np.unique(te.day.astype("U10"), return_inverse=True)
    np.savez(tmp, probs=probs.numpy().astype(np.float16), labels=y.numpy().astype(np.int8),
             days=days, day_idx=day_idx.astype(np.int8), row=te.row.astype(np.int32),
             ts_ns=te.ts_ns.astype(np.int64), horizons=np.array(cfg["labels"]["horizons"]),
             class_freq_train=data.class_freq["train"], class_freq_val=data.class_freq["val"],
             class_count_train=data.class_count["train"], class_count_val=data.class_count["val"],
             gamma=np.asarray(data.gamma, np.float64))
    os.replace(tmp, path)
    return path


# ------------------------------------------------------------------ main entry
def train_run(cfg: dict, stock: str, rep: str, *, books_dir: Path | None = None,
              meta_dir: Path | None = None, run_dir: Path | None = None,
              device: str | None = None, max_epochs: int | None = None,
              max_rows_per_day: int | None = None, max_batches_per_epoch: int | None = None,
              stop_after_epoch: int | None = None, init_state: Path | None = None,
              log: Callable[[str], None] = print) -> dict:
    """Train (or resume) one run; returns its summary. Idempotent: finished runs are skipped.

    init_state: weights to start from on a fresh run (fine-tuning the pooled model);
    ignored when resuming from last.pt."""
    tc = cfg["train"]
    run_dir = Path(run_dir or run_dir_for(cfg, stock, rep))
    run_dir.mkdir(parents=True, exist_ok=True)
    done = run_dir / "done.json"
    if done.exists():
        log(f"{stock} {rep}: finished earlier ({done})")
        return json.loads(done.read_text())
    t_start = time.time()
    dev = pick_device(device)
    amp = pick_amp(dev, tc.get("amp_dtype", "auto"))
    max_epochs = max_epochs or tc["max_epochs"]

    t0 = time.time()
    data = build_stock_data(cfg, stock, rep, Path(books_dir or cfg["paths"]["books"]),
                            Path(meta_dir or cfg["paths"]["meta"]), device=dev,
                            max_rows_per_day=max_rows_per_day)
    t_data = time.time() - t0
    n_tr, n_va, n_te = (data.splits[s].ends.numel() for s in ("train", "val", "test"))
    log(f"{stock} {rep}: data on {dev} in {t_data:.1f}s; rows {data.x.shape[0]:,}, "
        f"samples train {n_tr:,} / val {n_va:,} / test {n_te:,}; amp {amp[1] if amp[0] else 'off'}")

    seed_epoch(tc["seed"], -1)                     # model init
    model = build_model(cfg, rep).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=tc["lr"], betas=tuple(tc["betas"]),
                           eps=tc["eps"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp[2])
    fwd = SafeForward(model, tc.get("compile", False), log)
    w = torch.as_tensor(data.class_weights, dtype=torch.float32, device=dev) \
        if tc.get("weighted_ce", True) else None
    batcher = Batcher(data, cfg["inputs"]["lookback"])
    B = tc["batch_size"]
    eval_b = tc.get("eval_batch_size", 4096)

    last = run_dir / "last.pt"
    start, best_val, bad, history = 0, float("inf"), 0, []
    if init_state is not None and not last.exists():
        model.load_state_dict(clean_state(torch.load(init_state, map_location=dev, weights_only=True)))
        log(f"{stock} {rep}: initialised from {init_state}")
    if last.exists():
        ck = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(clean_state(ck["model"]))
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        start, best_val, bad, history = ck["epoch"] + 1, ck["best_val"], ck["bad_epochs"], ck["history"]
        log(f"{stock} {rep}: resumed after epoch {ck['epoch']} (best val {best_val:.5f})")
    write_json({"stock": stock, "rep": rep, "git": git_hash(), "device": str(dev),
                "amp": str(amp[1]) if amp[0] else "off", "n_params": n_params(model),
                "gamma": data.gamma, "class_weights": data.class_weights,
                "class_freq": {k: v for k, v in data.class_freq.items()},
                "days": data.days, "dropped_days": data.dropped_days,
                "rows_per_day": data.rows_per_day, "max_rows_per_day": max_rows_per_day,
                "input_version": INPUT_VERSION.get(rep), **fwd.info(), "config": cfg}, run_dir / "run.json")

    for epoch in range(start, max_epochs):
        if bad >= tc["patience"]:
            break
        g = seed_epoch(tc["seed"], epoch)
        perm = data.splits["train"].ends[torch.randperm(n_tr, generator=g).to(dev)]
        model.train()
        t_ep, tot, nb = time.time(), 0.0, 0
        for i in range(0, n_tr, B):
            if max_batches_per_epoch is not None and nb >= max_batches_per_epoch:
                break
            xb, yb = batcher(perm[i:i + B])
            loss = train_step(fwd, xb, yb, lambda lg, y: masked_ce(lg, y, w), opt, scaler, amp, dev.type)
            tot += loss.item()
            nb += 1
        if dev.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t_ep
        n_seen = min(n_tr, nb * B)
        pv, yv = predict(fwd, batcher, data.splits["val"].ends, eval_b, amp)
        val_ce = float(ce_per_horizon(pv, yv).mean()) if yv.numel() else float("nan")
        improved = val_ce < best_val
        if improved:
            best_val, bad = val_ce, 0
            _save_atomic(model.state_dict(), run_dir / "best.pt")
        else:
            bad += 1
        history.append({"epoch": epoch, "train_loss": tot / max(nb, 1), "val_ce": val_ce,
                        "samples_per_s": n_seen / max(dt, 1e-9), "epoch_s": dt, "compiled": fwd.active,
                        "improved": improved})
        _save_atomic({"model": model.state_dict(), "optimizer": opt.state_dict(),
                      "scaler": scaler.state_dict(), "epoch": epoch, "best_val": best_val,
                      "bad_epochs": bad, "history": history, "rng": rng_state()}, last)
        log(f"{stock} {rep} epoch {epoch}: train {tot / max(nb, 1):.5f}  val CE {val_ce:.5f}"
            f"{' *' if improved else ''}  {n_seen / max(dt, 1e-9):,.0f} samples/s"
            f"  ({'compiled' if fwd.active else 'eager'})")
        update_json(run_dir / "run.json", fwd.info())
        if stop_after_epoch is not None and epoch + 1 >= stop_after_epoch:
            return {"stock": stock, "rep": rep, "interrupted_after_epoch": epoch}

    # ---- test predictions with the best model
    model.load_state_dict(clean_state(torch.load(run_dir / "best.pt", map_location=dev, weights_only=True)))
    te = data.splits["test"]
    t0 = time.time()
    pt, yt = predict(fwd, batcher, te.ends, eval_b, amp)
    t_pred = time.time() - t0
    pred_path = save_preds(run_dir / "preds_test.npz", cfg, data, pt, yt)
    ce = ce_per_horizon(pt, yt) if yt.numel() else np.full(len(cfg["labels"]["horizons"]), np.nan)
    sps = [h["samples_per_s"] for h in history]
    summary = {"stock": stock, "rep": rep, "epochs": len(history),
               "best_epoch": int(np.argmin([h["val_ce"] for h in history])) if history else None,
               "best_val_ce": best_val, "test_ce_per_horizon": ce, "n_test": int(te.ends.numel()),
               "samples_per_s_median": float(np.median(sps)) if sps else None,
               "predict_events_per_s": te.ends.numel() / max(t_pred, 1e-9),
               "preds_bytes": pred_path.stat().st_size, "data_s": t_data,
               "wall_s": time.time() - t_start, "device": str(dev), "n_params": n_params(model),
               "history": history, "init_state": str(init_state) if init_state else None,
               "input_version": INPUT_VERSION.get(rep), **fwd.info(),
               "git": git_hash()}
    write_json(summary, done)
    log(f"{stock} {rep}: done, best val CE {best_val:.5f}, test CE (mean of 9) {np.nanmean(ce):.5f},"
        f" preds {pred_path.stat().st_size / 1e6:.1f} MB")
    return json.loads(done.read_text())
