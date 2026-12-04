"""Calibration of foundation-model class probabilities on the validation day (W1).

Per stock x horizon h, a multinomial logistic regression maps the forecast return quantiles
divided by the stock's gamma_h (Q features: where the forecast distribution sits relative to
the class thresholds) to P(down / flat / up). It is fitted on the validation-day origins
(labels of the validation day; gamma, as always, from the training days) and applied to the
test origins. L2-penalised (features standardised with the validation statistics), fitted
with L-BFGS. Horizons with too few labelled validation origins, fewer than two classes, or
an undefined gamma keep the raw probabilities.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_multinomial(X: np.ndarray, y: np.ndarray, l2: float = 1e-2, n_classes: int = 3,
                    maxiter: int = 500) -> dict:
    """Weights of softmax(Xs W + b) minimising mean CE + l2/2 ||W||^2 (Xs = standardised X)."""
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Xs = (X - mu) / sd
    n, F = Xs.shape
    Y = np.eye(n_classes)[y]

    def f(w):
        W, b = w[:F * n_classes].reshape(F, n_classes), w[F * n_classes:]
        P = _softmax(Xs @ W + b)
        loss = -np.mean(np.sum(Y * np.log(np.clip(P, 1e-12, None)), 1)) + 0.5 * l2 * np.sum(W * W)
        G = (P - Y) / n
        return loss, np.concatenate([(Xs.T @ G + l2 * W).ravel(), G.sum(0)])

    w0 = np.zeros(F * n_classes + n_classes)
    w0[F * n_classes:] = np.log(np.bincount(y, minlength=n_classes) + 1.0)   # class priors
    r = minimize(f, w0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
    return {"W": r.x[:F * n_classes].reshape(F, n_classes), "b": r.x[F * n_classes:], "mu": mu, "sd": sd,
            "loss": float(r.fun), "converged": bool(r.success)}


def predict_multinomial(m: dict, X: np.ndarray) -> np.ndarray:
    return _softmax(((X - m["mu"]) / m["sd"]) @ m["W"] + m["b"])


def calibrate(val_q: np.ndarray, val_y: np.ndarray, test_q: np.ndarray, gamma: np.ndarray,
              raw_test: np.ndarray, l2: float = 1e-2, min_events: int = 50,
              eps: float = 1e-4) -> tuple[np.ndarray, list[dict]]:
    """val_q / test_q (n, H, Q) return quantiles, val_y (n, H) labels (-1 = none), gamma (H,),
    raw_test (n_test, H, 3) fallback -> calibrated probs (n_test, H, 3) and per-horizon info."""
    out = raw_test.astype(np.float64).copy()
    info = []
    for j in range(test_q.shape[1]):
        g = gamma[j]
        ok = val_y[:, j] >= 0
        classes = np.unique(val_y[ok, j])
        if not np.isfinite(g) or g <= 0 or ok.sum() < min_events or classes.size < 2:
            info.append({"h_index": j, "calibrated": False, "n_val": int(ok.sum())})
            continue
        m = fit_multinomial(val_q[ok, j] / g, val_y[ok, j].astype(np.int64), l2)
        out[:, j] = predict_multinomial(m, test_q[:, j] / g)
        info.append({"h_index": j, "calibrated": True, "n_val": int(ok.sum()), "val_loss": m["loss"],
                     "converged": m["converged"]})
    out = np.clip(out, eps, None)
    return out / out.sum(-1, keepdims=True), info
