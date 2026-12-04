"""Quantile forecast of the return -> P(down / flat / up) with the stock's thresholds gamma.

The return quantiles at horizon h define a piecewise-linear CDF F through the points
(q_i, level_i). Outside [q_1, q_Q] the CDF is clipped to [level_1, level_Q] (tails are not
extrapolated). P(down) = F(-gamma), P(up) = 1 - F(gamma), P(flat) = the rest; each class
gets at least `eps` and the row is renormalised. Horizons with an undefined gamma (no training
labels) get 1/3 each; their labels are always ignored.
"""

from __future__ import annotations

import numpy as np


def monotone(q: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Sort quantiles along the last axis and break ties so they are strictly increasing."""
    q = np.sort(q, axis=-1)
    bump = np.arange(q.shape[-1]) * tol
    return q + bump


def quantiles_to_probs(qret: np.ndarray, levels: np.ndarray, gamma: np.ndarray,
                       eps: float = 1e-4) -> np.ndarray:
    """qret (n, H, Q) return quantiles, levels (Q,), gamma (H,) -> probs (n, H, 3)."""
    q = monotone(np.asarray(qret, np.float64))
    n, H, _ = q.shape
    p = np.full((n, H, 3), 1.0 / 3)         # horizons without gamma are never labelled
    for j in range(H):
        g = gamma[j]
        if not np.isfinite(g):
            continue
        # vectorised interpolation of F at -g and +g for every row
        f_lo = _interp_rows(-g, q[:, j], levels)
        f_hi = _interp_rows(g, q[:, j], levels)
        p[:, j, 0] = f_lo
        p[:, j, 2] = 1.0 - f_hi
        p[:, j, 1] = f_hi - f_lo
    p = np.clip(p, eps, None)
    return p / p.sum(-1, keepdims=True)


def _interp_rows(x: float, q: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """F(x) for each row of q (n, Q), clipped to [levels[0], levels[-1]]."""
    k = (q < x).sum(1)                                   # number of quantiles below x
    k = np.clip(k, 1, q.shape[1] - 1)
    rows = np.arange(q.shape[0])
    x0, x1 = q[rows, k - 1], q[rows, k]
    l0, l1 = levels[k - 1], levels[k]
    t = np.clip((x - x0) / np.maximum(x1 - x0, 1e-300), 0.0, 1.0)
    return l0 + t * (l1 - l0)
