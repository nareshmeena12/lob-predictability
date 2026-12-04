"""Zero-shot foundation-model forecasts on the test day(s) (Phase 2).

For each stock, the reference per-stock run (`tsfm.reference_rep`, default deepLOB)
supplies the test events, their labels, gamma and the train+val class counts, so the
foundation-model predictions are evaluated on exactly the Phase 1 labels. If that run has
not finished (TSFM job running in parallel with training), the same arrays are rebuilt
from the books with `build_stock_data` (labels, gamma and counts do not depend on the
model or the representation), so the TSFM stage needs no trained model.

* Origins: `tsfm.n_origins` evenly spaced test events with at least `tsfm.context`
  events of history in the same day (context = mid prices m_{t-C+1..t}, event time).
* Covariates (variant `mid_cov`): level-1 order-flow imbalance (bOF_1 - aOF_1, Kolm et al.),
  spread in ticks, level-1 depth imbalance (q_b - q_a) / (q_b + q_a).
* Target of the forecast: the point return m(t+h)/m(t) - 1, while the labels use the
  11-event smoothed return (DEVIATIONS #17). Quantiles -> class probabilities with the
  stock's gamma (`probs.quantiles_to_probs`).
* Output: runs/tsfm/<STOCK>__<model>/preds_test.npz in the M5 format (origins only).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import numpy as np

from ..build import session_window
from ..features.dataset import load_day
from ..features.inputs import mid_price, of_features
from ..runlog import git_hash, write_json
from .base import Forecaster
from .probs import quantiles_to_probs

COVARIATES = ("ofi1", "spread_ticks", "depth_imb1")


def tsfm_dir(cfg: dict, stock: str, model: str) -> Path:
    return Path(cfg["paths"]["runs"]) / "tsfm" / f"{stock}__{model}"


def reference_preds(cfg: dict, stock: str) -> dict[str, np.ndarray] | None:
    rep = cfg["tsfm"].get("reference_rep", "deepLOB")
    f = Path(cfg["paths"]["runs"]) / "train" / f"{stock}__{rep}" / "preds_test.npz"
    if not f.exists():
        return None
    with np.load(f) as z:
        return {k: z[k] for k in z.files}


def reference_from_books(cfg: dict, stock: str, books_dir: Path | None = None,
                         meta_dir: Path | None = None) -> dict[str, np.ndarray]:
    """The reference arrays without a trained model (identical labels / rows / gamma)."""
    from ..features.dataset import build_stock_data
    d = build_stock_data(cfg, stock, "deepOF", Path(books_dir or cfg["paths"]["books"]),
                         Path(meta_dir or cfg["paths"]["meta"]), device="cpu")
    te = d.splits["test"]
    days, day_idx = np.unique(te.day.astype("U10"), return_inverse=True)
    return {"labels": d.y[te.ends].numpy().astype(np.int8), "days": days,
            "day_idx": day_idx.astype(np.int8), "row": te.row.astype(np.int32),
            "ts_ns": te.ts_ns.astype(np.int64), "horizons": np.array(cfg["labels"]["horizons"]),
            "class_freq_train": d.class_freq["train"], "class_freq_val": d.class_freq["val"],
            "class_count_train": d.class_count["train"], "class_count_val": d.class_count["val"],
            "gamma": np.asarray(d.gamma, np.float64)}


def get_reference(cfg: dict, stock: str, books_dir: Path | None = None,
                  log: Callable[[str], None] = print) -> dict[str, np.ndarray] | None:
    ref = reference_preds(cfg, stock)
    if ref is not None and "gamma" in ref:
        return ref
    try:
        log(f"{stock}: no finished {cfg['tsfm'].get('reference_rep', 'deepLOB')} run; "
            f"labels rebuilt from the books")
        return reference_from_books(cfg, stock, books_dir)
    except (FileNotFoundError, ValueError) as e:
        log(f"{stock}: cannot build reference labels ({e})")
        return None


def book_series(book: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    of = of_features(book).numpy().astype(np.float64)
    aq, bq = book["ask_q"][:, 0].astype(np.float64), book["bid_q"][:, 0].astype(np.float64)
    return {"mid": mid_price(book),
            "ofi1": of[:, 1] - of[:, 0],
            "spread_ticks": (book["ask_p"][:, 0] - book["bid_p"][:, 0]) / 100.0,
            "depth_imb1": (bq - aq) / np.maximum(bq + aq, 1.0)}


def pick_origins(rows: np.ndarray, n: int, context: int) -> np.ndarray:
    """Indices into `rows` of n evenly spaced events with row >= context - 1."""
    ok = np.flatnonzero(rows >= context - 1)
    if ok.size <= n:
        return ok
    return ok[np.unique(np.linspace(0, ok.size - 1, n).round().astype(np.int64))]


def tsfm_stock(cfg: dict, stock: str, forecaster: Forecaster, *, books_dir: Path | None = None,
               n_origins: int | None = None, force: bool = False, ref: dict | None = None,
               log: Callable[[str], None] = print) -> Path | None:
    """Forecasts for one stock; `ref` (from `get_reference`) can be shared across forecasters."""
    tc = cfg["tsfm"]
    out = tsfm_dir(cfg, stock, forecaster.name) / "preds_test.npz"
    if out.exists() and not force:
        log(f"{stock} {forecaster.name}: exists")
        return out
    ref = ref if ref is not None else get_reference(cfg, stock, books_dir, log)
    if ref is None:
        log(f"{stock} {forecaster.name}: no reference labels; skipped")
        return None
    t0 = time.time()
    C = tc["context"]
    H = np.asarray(ref["horizons"])
    n_origins = n_origins or tc["n_origins"]
    days = ref["days"].astype("U10")
    day_of = days[ref["day_idx"].astype(np.int64)]
    # spread the origins over the test days in proportion to their events
    sel_all, probs_all = [], []
    for d in days:
        idx = np.flatnonzero(day_of == d)
        k = max(1, round(n_origins * idx.size / len(day_of)))
        sel = idx[pick_origins(ref["row"][idx], k, C)]
        if sel.size == 0:
            continue
        book = load_day(Path(books_dir or cfg["paths"]["books"]), stock, d, session_window(cfg, d),
                        cfg["data"]["levels"])
        ser = book_series(book)
        contexts = []
        for r in ref["row"][sel].astype(np.int64):
            c = {"target": ser["mid"][r - C + 1:r + 1]}
            if forecaster.uses_covariates:
                c["past_covariates"] = {k_: ser[k_][r - C + 1:r + 1] for k_ in COVARIATES}
            contexts.append(c)
        levels, q = forecaster.predict_quantiles(contexts, int(H.max()))
        m_t = ser["mid"][ref["row"][sel].astype(np.int64)]
        qret = q[:, :, H - 1] / m_t[:, None, None] - 1.0            # (n, Q, H)
        probs_all.append(quantiles_to_probs(np.transpose(qret, (0, 2, 1)), levels, ref["gamma"]))
        sel_all.append(sel)
    if not sel_all:
        log(f"{stock} {forecaster.name}: no origins with {C} events of context; skipped")
        return None
    sel = np.concatenate(sel_all)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.npz")
    keep = {k: ref[k] for k in ("horizons", "days", "class_freq_train", "class_freq_val",
                                "class_count_train", "class_count_val", "gamma") if k in ref}
    np.savez(tmp, probs=np.concatenate(probs_all).astype(np.float16), labels=ref["labels"][sel],
             day_idx=ref["day_idx"][sel], row=ref["row"][sel], ts_ns=ref["ts_ns"][sel], **keep)
    tmp.replace(out)
    dt = time.time() - t0
    write_json({"stock": stock, "model": forecaster.name, "n_origins": int(sel.size), "context": C,
                "seconds": dt, "forecasts_per_s": sel.size / max(dt, 1e-9), "git": git_hash()},
               out.parent / "done.json")
    log(f"{stock} {forecaster.name}: {sel.size} origins in {dt:.1f}s ({sel.size / max(dt, 1e-9):.1f}/s)")
    return out


def build_forecasters(cfg: dict, device: str, log: Callable[[str], None] = print) -> list[Forecaster]:
    """Chronos-2 variants from config, plus the Fluxion-Tide plug-in when a checkpoint is set."""
    from .base import load_plugin
    tc = cfg["tsfm"]
    out: list[Forecaster] = []
    c2 = tc.get("chronos2") or {}
    variants = c2.get("variants") or []
    if variants:
        from .chronos2 import Chronos2Forecaster
        base = Chronos2Forecaster(c2.get("model_id", "amazon/chronos-2"), device=device,
                                  batch_size=tc.get("batch_size", 256),
                                  dtype=c2.get("dtype", "float32"))
        for v in variants:
            if v not in ("mid", "mid_cov"):
                raise ValueError(f"unknown chronos2 variant {v!r}")
            out.append(base if v == "mid" else
                       Chronos2Forecaster(device=device, uses_covariates=True,
                                          batch_size=base.batch_size, pipeline=base.pipeline))
    if "mid" not in variants and out:
        out = [f for f in out if f.uses_covariates]
    ft = tc.get("fluxion_tide") or {}
    for cov in (False, True):
        if ft.get("checkpoint") and (cov is False or ft.get("covariates", False)):
            plug = load_plugin(ft, device, uses_covariates=cov)
            plug.name = "fluxiontide_" + ("cov" if cov else "mid")
            out.append(plug)
    if not ft.get("checkpoint"):
        log("Fluxion-Tide: no checkpoint configured (tsfm.fluxion_tide.checkpoint); skipped")
    return out
