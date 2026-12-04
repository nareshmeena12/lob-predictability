"""Smoothed mid-price returns, per-stock gamma from training days, 3-class labels (SPEC §5).

Paper Sec. 3.2.2 (arXiv 2211.13777 v3):
    r_{t,t+h} = (mbar^(k)_{t+h} - m_t) / m_t,   mbar^(k)_{t+h} = 1/(2k+1) sum_{i=-k..k} m_{t+h+i}
with k = 5 for every horizon (an 11-event window centred on t+h), and
    gamma_h = (|Q_h(0.33)| + Q_h(0.66)) / 2
from training-set returns only. Classes: 0 down (r < -gamma), 1 flat, 2 up (r > gamma).
Returns whose window passes the end of the day are NaN and their labels -1 (ignored); a
horizon with no training return at all (only in tiny runs) gets gamma NaN and no labels.
"""

from __future__ import annotations

import numpy as np

IGNORE = -1


def smoothed_returns(mid: np.ndarray, horizons: list[int], k: int) -> np.ndarray:
    """(n, H) float64 returns for one day's mid-price path; NaN where t+h+k >= n."""
    mid = np.asarray(mid, np.float64)
    n = mid.size
    c = np.concatenate([[0.0], np.cumsum(mid)])
    out = np.full((n, len(horizons)), np.nan)
    t = np.arange(n)
    for j, h in enumerate(horizons):
        ok = t + h + k < n
        tt = t[ok]
        mbar = (c[tt + h + k + 1] - c[tt + h - k]) / (2 * k + 1)
        out[ok, j] = (mbar - mid[tt]) / mid[tt]
    return out


def gamma_from_returns(r_train: np.ndarray, q: tuple[float, float] = (0.33, 0.66)) -> np.ndarray:
    """Per-horizon threshold from training returns (rows of any training days, NaN ignored)."""
    g = np.empty(r_train.shape[1])
    for j in range(r_train.shape[1]):
        x = r_train[:, j]
        x = x[~np.isnan(x)]
        if x.size == 0:          # horizon longer than every training day (tiny mode)
            g[j] = np.nan
            continue
        lo, hi = np.quantile(x, q)
        g[j] = (abs(lo) + hi) / 2
    return g


def classify(r: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """(n, H) int8 labels: 0 down, 1 flat, 2 up, -1 where r is NaN."""
    y = np.ones(r.shape, np.int8)
    y[r < -gamma] = 0
    y[r > gamma] = 2
    y[np.isnan(r)] = IGNORE
    y[:, np.isnan(gamma)] = IGNORE   # horizon without a training threshold: never labelled
    return y


def class_counts(y: np.ndarray, n_classes: int = 3) -> np.ndarray:
    """(H, 3) class counts per horizon, ignoring -1."""
    out = np.zeros((y.shape[1], n_classes), np.int64)
    for j in range(y.shape[1]):
        v = y[:, j][y[:, j] >= 0]
        out[j] = np.bincount(v, minlength=n_classes)[:n_classes]
    return out


def class_frequencies(y: np.ndarray, n_classes: int = 3) -> np.ndarray:
    """(H, 3) empirical class frequencies per horizon, ignoring -1."""
    out = np.zeros((y.shape[1], n_classes))
    for j in range(y.shape[1]):
        v = y[:, j][y[:, j] >= 0]
        out[j] = np.bincount(v, minlength=n_classes)[:n_classes] / max(v.size, 1)
    return out


def class_weights(y_train: np.ndarray, n_classes: int = 3) -> np.ndarray:
    """(H, 3) weights w_c = N / N_c from training labels (paper App. A.1.2)."""
    w = np.zeros((y_train.shape[1], n_classes))
    for j in range(y_train.shape[1]):
        v = y_train[:, j][y_train[:, j] >= 0]
        cnt = np.bincount(v, minlength=n_classes)[:n_classes].astype(np.float64)
        w[j] = np.where(cnt > 0, v.size / np.maximum(cnt, 1), 0.0)
    return w
