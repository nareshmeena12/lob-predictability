"""Predictability vs stock characteristics: Spearman and partial Spearman correlations.

Targets per stock: the predictability horizon and the CE improvement (%) at h = 10, 50, 100
(per representation for the per-stock models; pooled model: in-sample `pooled` and held-out
`zeroshot` predictions in one column). Characteristics: CHARS. The partial Spearman
correlation controls for log(n_events) (activity): ranks of x and y are regressed on the ranks
of the control, and the residuals are correlated (p-value: t test with n - 3 df). Ranks are
invariant to the log, so log only documents the intent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

CHARS = ("updates_per_price_change", "relative_tick", "spread_mean_ticks",
         "share_time_spread_1tick", "n_events")
CONTROL = "n_events"
DCE_HORIZONS = (10, 50, 100)
CORR_COLS = ["group", "target", "characteristic", "n", "rho", "p", "partial_rho", "partial_p"]


def spearman(x, y) -> tuple[float, float, int]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < 3 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return np.nan, np.nan, n
    r = stats.spearmanr(x[ok], y[ok])
    return float(r.statistic), float(r.pvalue), n


def partial_spearman(x, y, z) -> tuple[float, float, int]:
    """Spearman correlation of x and y controlling for z (rank residuals)."""
    x, y, z = (np.asarray(v, float) for v in (x, y, z))
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    n = int(ok.sum())
    if n < 5:
        return np.nan, np.nan, n
    rx, ry, rz = (stats.rankdata(v[ok]) for v in (x, y, z))
    A = np.column_stack([np.ones(n), rz])
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    if ex.std() == 0 or ey.std() == 0:
        return np.nan, np.nan, n
    r = float(np.clip(np.corrcoef(ex, ey)[0, 1], -1, 1))
    t = r * np.sqrt((n - 3) / max(1 - r * r, 1e-12))
    return r, float(2 * stats.t.sf(abs(t), n - 3)), n


def correlation_table(df: pd.DataFrame, targets: dict[str, str], group: str) -> pd.DataFrame:
    """Rows: every target column x every characteristic present in `df`."""
    rows = []
    for name, col in targets.items():
        if col not in df or df[col].notna().sum() == 0:
            continue
        for c in CHARS:
            if c not in df:
                continue
            rho, p, n = spearman(df[c], df[col])
            if c == CONTROL or CONTROL not in df:
                prho, pp = np.nan, np.nan
            else:
                prho, pp, _ = partial_spearman(df[c], df[col], np.log(df[CONTROL].clip(lower=1)))
            rows.append({"group": group, "target": name, "characteristic": c, "n": n,
                         "rho": rho, "p": p, "partial_rho": prho, "partial_p": pp})
    return pd.DataFrame(rows, columns=CORR_COLS)


def with_pooled_dce(by_stock: pd.DataFrame, horizons=DCE_HORIZONS) -> pd.DataFrame:
    """Adds dCE%_pooledmodel_h{h}: pooled (in-sample stocks), else zero-shot (held-out)."""
    s = by_stock.copy()
    for h in horizons:
        a, b = f"dCE%_pooled_h{h}", f"dCE%_zeroshot_h{h}"
        if a in s or b in s:
            s[f"dCE%_pooledmodel_h{h}"] = s.get(a, pd.Series(np.nan, index=s.index)).fillna(
                s.get(b, pd.Series(np.nan, index=s.index)))
    return s


def per_stock_targets(by_stock: pd.DataFrame, reps=("deepLOB", "deepOF", "deepVOL"),
                      horizon_col: str = "predictability_horizon", dce_fmt: str = "dCE%_{rep}_h{h}"
                      ) -> dict[str, str]:
    t = {"predictability_horizon": horizon_col}
    for rep in reps:
        for h in DCE_HORIZONS:
            col = dce_fmt.format(rep=rep, h=h)
            if col in by_stock:
                t[f"dCE%_{rep}_h{h}"] = col
    return t


def pooled_targets() -> dict[str, str]:
    return {"predictability_horizon": "predictability_horizon_pooled",
            **{f"dCE%_pooled_h{h}": f"dCE%_pooledmodel_h{h}" for h in DCE_HORIZONS}}


def stock_correlations(by_stock: pd.DataFrame) -> pd.DataFrame:
    """Per-stock models and (if present) the pooled model, for one window's summary_by_stock."""
    s = with_pooled_dce(by_stock)
    parts = [correlation_table(s, per_stock_targets(s), "per_stock")]
    if "predictability_horizon_pooled" in s and s["predictability_horizon_pooled"].notna().any():
        parts.append(correlation_table(s, pooled_targets(), "pooled"))
    return pd.concat(parts, ignore_index=True)
