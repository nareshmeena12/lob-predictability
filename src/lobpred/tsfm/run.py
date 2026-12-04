"""Zero-shot foundation-model forecasts on the test day(s) (Phase 2), with validation-day calibration.

For each stock the reference labels (test events, labels, gamma, train+val class counts) come
from the per-stock run (`tsfm.reference_rep`, default deepLOB) or, if it has not finished or
calibration needs the validation day, are rebuilt from the books with `build_stock_data`
(labels, gamma and counts do not depend on the model or the representation; tested equal).

* Origins: `tsfm.n_origins` evenly spaced events of the split with at least `tsfm.context`
  events of history in the same day (context = mid prices m_{t-C+1..t}, event time).
  Test origins for the evaluation; with `tsfm.calibrate`, also validation origins.
* Covariates (variant `mid_cov`): level-1 order-flow imbalance (bOF_1 - aOF_1, Kolm et al.),
  spread in ticks, level-1 depth imbalance (q_b - q_a) / (q_b + q_a).
* Target of the forecast: the point return m(t+h)/m(t) - 1, while the labels use the
  11-event smoothed return (DEVIATIONS #17). Quantiles -> class probabilities with the
  stock's gamma (`probs.quantiles_to_probs`).
* Calibration (`calibrate.py`): per horizon, a multinomial logistic regression on the
  validation origins (features: return quantiles / gamma) -> model `<name>_cal`.
* Output: runs/tsfm/<STOCK>__<model>/preds_test.npz in the M5 format (origins only),
  forecasts.npz (raw return quantiles of the test and validation origins, levels, labels),
  and runs/tsfm/<STOCK>__<model>_cal/preds_test.npz.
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
from .calibrate import calibrate
from .probs import quantiles_to_probs

COVARIATES = ("ofi1", "spread_ticks", "depth_imb1")
CAL_SUFFIX = "_cal"
KEEP = ("horizons", "days", "class_freq_train", "class_freq_val", "class_count_train",
        "class_count_val", "gamma")


def tsfm_dir(cfg: dict, stock: str, model: str) -> Path:
    return Path(cfg["paths"]["runs"]) / "tsfm" / f"{stock}__{model}"


def reference_preds(cfg: dict, stock: str) -> dict[str, np.ndarray] | None:
    rep = cfg["tsfm"].get("reference_rep", "deepLOB")
    f = Path(cfg["paths"]["runs"]) / "train" / f"{stock}__{rep}" / "preds_test.npz"
    if not f.exists():
        return None
    with np.load(f) as z:
        return {k: z[k] for k in z.files}


def _split_arrays(d, split: str) -> dict[str, np.ndarray]:
    sp = d.splits[split]
    days, day_idx = np.unique(sp.day.astype("U10"), return_inverse=True)
    return {"labels": d.y[sp.ends].cpu().numpy().astype(np.int8), "days": days,
            "day_idx": day_idx.astype(np.int8), "row": sp.row.astype(np.int32),
            "ts_ns": sp.ts_ns.astype(np.int64)}


def reference_from_books(cfg: dict, stock: str, books_dir: Path | None = None,
                         meta_dir: Path | None = None) -> dict[str, np.ndarray]:
    """The reference arrays without a trained model (identical labels / rows / gamma),
    plus the validation split as val_* (labels, days, day_idx, row, ts_ns)."""
    from ..features.dataset import build_stock_data
    d = build_stock_data(cfg, stock, "deepOF", Path(books_dir or cfg["paths"]["books"]),
                         Path(meta_dir or cfg["paths"]["meta"]), device="cpu")
    out = _split_arrays(d, "test")
    if len(d.splits["val"].day):
        out.update({f"val_{k}": v for k, v in _split_arrays(d, "val").items()})
    out.update({"horizons": np.array(cfg["labels"]["horizons"]),
                "class_freq_train": d.class_freq["train"], "class_freq_val": d.class_freq["val"],
                "class_count_train": d.class_count["train"], "class_count_val": d.class_count["val"],
                "gamma": np.asarray(d.gamma, np.float64)})
    return out


def get_reference(cfg: dict, stock: str, books_dir: Path | None = None,
                  log: Callable[[str], None] = print) -> dict[str, np.ndarray] | None:
    need_val = bool(cfg["tsfm"].get("calibrate", False))
    ref = reference_preds(cfg, stock)
    if ref is not None and "gamma" in ref and not need_val:
        return ref
    try:
        why = "validation labels for calibration" if ref is not None else \
            f"no finished {cfg['tsfm'].get('reference_rep', 'deepLOB')} run"
        log(f"{stock}: {why}; labels rebuilt from the books")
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


def forecast_split(cfg: dict, stock: str, forecaster: Forecaster, days: np.ndarray,
                   day_idx: np.ndarray, rows: np.ndarray, H: np.ndarray, n_origins: int,
                   books_dir: Path | None = None) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Return quantiles at the origins of one split: (sel into the split's arrays,
    levels (Q,), qret (n, H, Q) float32). Origins are spread over the days in proportion
    to their events."""
    C = cfg["tsfm"]["context"]
    days = days.astype("U10")
    day_of = days[day_idx.astype(np.int64)]
    sel_all, q_all, levels = [], [], None
    for d in days:
        idx = np.flatnonzero(day_of == d)
        k = max(1, round(n_origins * idx.size / len(day_of)))
        sel = idx[pick_origins(rows[idx], k, C)]
        if sel.size == 0:
            continue
        book = load_day(Path(books_dir or cfg["paths"]["books"]), stock, d, session_window(cfg, d),
                        cfg["data"]["levels"])
        ser = book_series(book)
        contexts = []
        for r in rows[sel].astype(np.int64):
            c = {"target": ser["mid"][r - C + 1:r + 1]}
            if forecaster.uses_covariates:
                c["past_covariates"] = {k_: ser[k_][r - C + 1:r + 1] for k_ in COVARIATES}
            contexts.append(c)
        levels, q = forecaster.predict_quantiles(contexts, int(H.max()))
        m_t = ser["mid"][rows[sel].astype(np.int64)]
        qret = q[:, :, H - 1] / m_t[:, None, None] - 1.0            # (n, Q, H)
        q_all.append(np.transpose(qret, (0, 2, 1)).astype(np.float32))
        sel_all.append(sel)
    if not sel_all:
        return np.empty(0, np.int64), None, np.empty((0, len(H), 0), np.float32)
    return np.concatenate(sel_all), np.asarray(levels, np.float64), np.concatenate(q_all)


def _write_preds(out: Path, probs: np.ndarray, ref: dict, sel: np.ndarray) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.npz")
    keep = {k: ref[k] for k in KEEP if k in ref}
    np.savez(tmp, probs=probs.astype(np.float16), labels=ref["labels"][sel],
             day_idx=ref["day_idx"][sel], row=ref["row"][sel], ts_ns=ref["ts_ns"][sel], **keep)
    tmp.replace(out)


def calibrate_stock(cfg: dict, stock: str, model: str, force: bool = False,
                    log: Callable[[str], None] = print) -> Path | None:
    """<model>_cal predictions from the saved forecasts.npz (no forecasting)."""
    src = tsfm_dir(cfg, stock, model)
    fc, raw = src / "forecasts.npz", src / "preds_test.npz"
    out = tsfm_dir(cfg, stock, model + CAL_SUFFIX) / "preds_test.npz"
    if out.exists() and not force:
        return out
    if not fc.exists() or not raw.exists():
        log(f"{stock} {model}: no forecasts.npz; rerun run_tsfm.py to calibrate")
        return None
    with np.load(fc) as z, np.load(raw) as r:
        f = {k: z[k] for k in z.files}
        ref = {k: r[k] for k in r.files}
    if f["val_qret"].shape[0] == 0:
        log(f"{stock} {model}: no validation origins; not calibrated")
        return None
    tc = cfg["tsfm"].get("calibration") or {}
    probs, info = calibrate(f["val_qret"], f["val_labels"], f["test_qret"], f["gamma"],
                            ref["probs"].astype(np.float64), l2=tc.get("l2", 1e-2),
                            min_events=tc.get("min_events", 50))
    _write_preds(out, probs, ref, np.arange(ref["labels"].shape[0]))
    write_json({"stock": stock, "model": model + CAL_SUFFIX, "from": model, "horizons": info,
                "n_val_origins": int(f["val_qret"].shape[0]), "git": git_hash()}, out.parent / "done.json")
    log(f"{stock} {model}{CAL_SUFFIX}: calibrated {sum(i['calibrated'] for i in info)}/{len(info)} horizons "
        f"on {f['val_qret'].shape[0]} validation origins")
    return out


def tsfm_complete(cfg: dict, stock: str, model: str) -> bool:
    d = tsfm_dir(cfg, stock, model)
    return (d / "preds_test.npz").exists() and (
        not cfg["tsfm"].get("calibrate", False) or (d / "forecasts.npz").exists())


def tsfm_stock(cfg: dict, stock: str, forecaster: Forecaster, *, books_dir: Path | None = None,
               n_origins: int | None = None, force: bool = False, ref: dict | None = None,
               log: Callable[[str], None] = print) -> Path | None:
    """Forecasts for one stock; `ref` (from `get_reference`) can be shared across forecasters.
    Skipped if done (with calibration: forecasts.npz must exist too); then calibrates."""
    tc = cfg["tsfm"]
    cal = bool(tc.get("calibrate", False))
    out = tsfm_dir(cfg, stock, forecaster.name) / "preds_test.npz"
    if tsfm_complete(cfg, stock, forecaster.name) and not force:
        log(f"{stock} {forecaster.name}: exists")
        if cal:
            calibrate_stock(cfg, stock, forecaster.name, log=log)
        return out
    ref = ref if ref is not None else get_reference(cfg, stock, books_dir, log)
    if ref is None:
        log(f"{stock} {forecaster.name}: no reference labels; skipped")
        return None
    t0 = time.time()
    H = np.asarray(ref["horizons"])
    n_origins = n_origins or tc["n_origins"]
    sel, levels, qret = forecast_split(cfg, stock, forecaster, ref["days"], ref["day_idx"], ref["row"],
                                       H, n_origins, books_dir)
    if sel.size == 0:
        log(f"{stock} {forecaster.name}: no origins with {tc['context']} events of context; skipped")
        return None
    _write_preds(out, quantiles_to_probs(qret, levels, ref["gamma"]), ref, sel)
    vsel, vq = np.empty(0, np.int64), np.empty((0, len(H), len(levels)), np.float32)
    if cal and "val_row" in ref:
        vsel, _, vq = forecast_split(cfg, stock, forecaster, ref["val_days"], ref["val_day_idx"],
                                     ref["val_row"], H, n_origins, books_dir)
        vq = vq if vsel.size else np.empty((0, len(H), len(levels)), np.float32)
    n_val = int(vsel.size)
    val_labels = ref["val_labels"][vsel] if n_val else np.empty((0, len(H)), np.int8)
    val_row = ref["val_row"][vsel] if n_val else np.empty(0, np.int32)
    tmp = out.parent / "forecasts.tmp.npz"                   # raw quantiles: recalibration without forecasting
    np.savez(tmp, levels=levels, horizons=H, gamma=ref["gamma"], test_row=ref["row"][sel], test_qret=qret,
             val_row=val_row, val_qret=vq, val_labels=val_labels)
    tmp.replace(out.parent / "forecasts.npz")
    dt = time.time() - t0
    n = sel.size + n_val
    write_json({"stock": stock, "model": forecaster.name, "n_origins": int(sel.size), "n_val_origins": n_val,
                "context": tc["context"], "seconds": dt, "forecasts_per_s": n / max(dt, 1e-9), "git": git_hash()},
               out.parent / "done.json")
    log(f"{stock} {forecaster.name}: {sel.size} test + {n_val} validation origins in {dt:.1f}s "
        f"({n / max(dt, 1e-9):.1f}/s)")
    if cal and n_val:
        calibrate_stock(cfg, stock, forecaster.name, force=True, log=log)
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
