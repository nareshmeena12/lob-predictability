"""Per-event losses, cross-entropy, accuracy, macro-F1 and the unconditional benchmark (SPEC §8).

Inputs are the `preds_test.npz` files written by `train/loop.py` (one per stock x rep).
All representations of a stock are aligned on the test events they share ((day, row)
keys), so their loss series are paired, as the MCS requires.

Benchmark (paper Remark 2.1, App. A.4.2): predict the unconditional label distribution
of the **training + validation** days for every test event. It uses the class counts over
all labelled train/val events (`class_count_*`); older prediction files without counts
fall back to the mean of the train and val frequencies.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

BENCH = "benchmark"
EPS = 1e-7          # probabilities are stored as float16: clip before the log


def load_preds(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def benchmark_dist(p: dict[str, np.ndarray]) -> np.ndarray:
    """(H, 3) train+val class distribution."""
    if "class_count_train" in p and "class_count_val" in p:
        c = p["class_count_train"].astype(np.float64) + p["class_count_val"]
        return c / np.maximum(c.sum(1, keepdims=True), 1)
    f = np.nanmean(np.stack([p["class_freq_train"], p["class_freq_val"]]), axis=0)
    return f / np.maximum(f.sum(1, keepdims=True), 1e-12)


def event_ce(probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """(n, H) per-event cross-entropy -log p[label]; NaN where the label is invalid (-1)."""
    lab = np.where(labels >= 0, labels, 0).astype(np.int64)
    pl = np.take_along_axis(probs.astype(np.float64), lab[..., None], axis=-1)[..., 0]
    out = -np.log(np.clip(pl, EPS, 1.0))
    out[labels < 0] = np.nan
    return out


def macro_f1(pred: np.ndarray, y: np.ndarray, n_classes: int = 3) -> float:
    """Unweighted mean of per-class F1 (a class absent from both pred and y is skipped)."""
    f1 = []
    for c in range(n_classes):
        tp = np.sum((pred == c) & (y == c))
        fp = np.sum((pred == c) & (y != c))
        fn = np.sum((pred != c) & (y == c))
        if tp + fp + fn:
            f1.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1)) if f1 else np.nan


def align_stock(preds: dict[str, dict[str, np.ndarray]]) -> dict:
    """Pair the reps of one stock on shared test events.

    Returns {"labels": (n, H) int8, "horizons", "keys": (day, row) arrays,
    "probs": {model: (n, H, 3)}} with the benchmark added as a model."""
    reps = sorted(preds)
    keyed = {}
    for r in reps:
        p = preds[r]
        day = p["days"][p["day_idx"].astype(np.int64)].astype("U10")
        keyed[r] = np.char.add(np.char.add(day, "#"), p["row"].astype("U12"))
    common = keyed[reps[0]]
    for r in reps[1:]:
        common = np.intersect1d(common, keyed[r])
    common = np.unique(common)
    out_probs, labels = {}, None
    for r in reps:
        order = np.argsort(keyed[r])
        idx = order[np.searchsorted(keyed[r][order], common)]
        lab = preds[r]["labels"][idx]
        if labels is None:
            labels = lab
        elif not np.array_equal(labels, lab):
            raise ValueError(f"test labels differ between representations ({reps[0]} vs {r})")
        out_probs[r] = preds[r]["probs"][idx]
    p0 = preds[reps[0]]
    bench = benchmark_dist(p0).astype(np.float32)
    out_probs[BENCH] = np.broadcast_to(bench, out_probs[reps[0]].shape)
    day, row = np.char.partition(common, "#")[:, [0, 2]].T
    return {"labels": labels, "horizons": p0["horizons"], "probs": out_probs,
            "day": day, "row": row.astype(np.int64), "benchmark": bench}


def stock_metrics(stock: str, aligned: dict) -> list[dict]:
    """Long-format rows: stock, model, horizon, n, ce, accuracy, macro_f1, ce_improvement_pct."""
    labels, H = aligned["labels"], aligned["horizons"]
    ce = {m: event_ce(p, labels) for m, p in aligned["probs"].items()}
    rows = []
    for j, h in enumerate(H):
        ok = labels[:, j] >= 0
        y = labels[ok, j]
        ce_b = float(np.mean(ce[BENCH][ok, j])) if ok.any() else np.nan
        for m, p in aligned["probs"].items():
            pred = p[ok, j].argmax(-1)
            c = float(np.mean(ce[m][ok, j])) if ok.any() else np.nan
            rows.append({"stock": stock, "model": m, "horizon": int(h), "n": int(ok.sum()),
                         "ce": c, "accuracy": float(np.mean(pred == y)) if ok.any() else np.nan,
                         "macro_f1": macro_f1(pred, y),
                         "ce_improvement_pct": 100 * (ce_b - c) / ce_b if ok.any() else np.nan})
    return rows


def loss_matrix(aligned: dict, j: int, models: list[str]) -> np.ndarray:
    """(n_valid, n_models) per-event CE at horizon index j (rows with a valid label only)."""
    labels = aligned["labels"]
    ok = labels[:, j] >= 0
    return np.stack([event_ce(aligned["probs"][m][ok, j][:, None], labels[ok, j][:, None])[:, 0]
                     for m in models], axis=1)
