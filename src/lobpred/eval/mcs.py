"""Model Confidence Sets over {benchmark, deepLOB, deepOF, deepVOL} per stock x horizon.

Hansen, Lunde & Nason (2011) via `arch.bootstrap.MCS`, T_max statistic (method="max",
as in the paper, App. A.2), stationary bootstrap. The paper states neither the block
length nor the number of replications:

* Losses are the per-event test CE. To keep ~300k-event series tractable, they are first
  averaged over non-overlapping blocks of `aggregate` consecutive events (default 100;
  DEVIATIONS #14). Means of block means equal the full-sample mean loss, and the bootstrap
  of block means is a block bootstrap of the original series with blocks of at least
  `aggregate` events.
* The bootstrap block length (in aggregated observations) is chosen with Politis & White
  (2004, corrected by Patton, Politis & White 2009) `optimal_block_length` on the loss
  differentials vs. the benchmark: the max of the stationary estimates, rounded up and at
  least 1. Both are reported (`block_events` = block length x aggregate).

One MCS run at the smallest size gives MCS p-values for every model. A model is in the
(1 - a) MCS iff its MCS p-value >= a, so 95% and 99% sets come from the same run.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from arch.bootstrap import MCS, optimal_block_length

from .metrics import BENCH, loss_matrix


def aggregate_losses(losses: np.ndarray, block: int) -> np.ndarray:
    """Means over non-overlapping blocks of `block` rows (a trailing partial block is dropped)."""
    if block <= 1:
        return losses
    n = (losses.shape[0] // block) * block
    return losses[:n].reshape(-1, block, losses.shape[1]).mean(1)


def choose_block_length(losses: np.ndarray, bench_col: int = 0) -> int:
    """Max stationary-bootstrap optimal block length over loss differentials vs. the benchmark."""
    d = np.delete(losses - losses[:, [bench_col]], bench_col, axis=1)
    if d.shape[1] == 0 or d.shape[0] < 10:
        return 1
    obl = optimal_block_length(d)
    b = float(np.nanmax(obl["stationary"].to_numpy()))
    return max(1, int(np.ceil(b))) if np.isfinite(b) else 1


def run_mcs(losses: np.ndarray, models: list[str], levels=(0.95, 0.99), reps: int = 1000,
            aggregate: int = 100, block_size: int | None = None, seed: int = 0) -> list[dict]:
    """MCS p-values and membership for one (stock, horizon) loss matrix (n, n_models)."""
    x = aggregate_losses(losses, aggregate)
    bench_col = models.index(BENCH) if BENCH in models else 0
    b = block_size or choose_block_length(x, bench_col)
    size = 1 - max(levels)          # smallest size: p-values serve every level
    mcs = MCS(pd.DataFrame(x, columns=models), size=size, reps=reps, block_size=b,
              method="max", bootstrap="stationary", seed=seed)
    mcs.compute()
    pv = mcs.pvalues["Pvalue"]
    rows = []
    for m in models:
        row = {"model": m, "pvalue": float(pv[m]), "mean_loss": float(x[:, models.index(m)].mean()),
               "n_events": int(losses.shape[0]), "n_obs": int(x.shape[0]), "aggregate": aggregate,
               "block_length": b, "block_events": b * max(aggregate, 1), "reps": reps}
        for lv in levels:
            row[f"in_mcs_{round(lv * 100)}"] = bool(pv[m] >= 1 - lv)
        rows.append(row)
    return rows


CORE = ("deepLOB", "deepOF", "deepVOL")


def mcs_columns(levels=(0.95, 0.99)) -> list[str]:
    """Column order of the MCS table (also used to write an empty table)."""
    return (["stock", "set", "horizon", "model", "pvalue", "mean_loss", "n_events", "n_obs",
             "aggregate", "block_length", "block_events", "reps"]
            + [f"in_mcs_{round(lv * 100)}" for lv in levels])


POOLED_SET = ("pooled", "zeroshot")      # in-sample stocks / held-out stocks of the pooled model


def model_sets(models: list[str]) -> dict[str, list[str]]:
    """'core' = benchmark + per-stock representations (Phase 1 definition of predictability);
    'pooled' = benchmark + the pooled model (in-sample stocks) or its zero-shot predictions
    (held-out stocks), for the pooled model's own predictability horizon;
    'all' = every model, incl. pooled / zero-shot / fine-tuned / deepLOB_abs (only if there are extras)."""
    core = [BENCH] + [m for m in CORE if m in models]
    sets = {"core": core}
    pooled = next((m for m in POOLED_SET if m in models), None)
    if pooled:
        sets["pooled"] = [BENCH, pooled]
    extra = sorted(m for m in models if m not in core)
    if extra:
        sets["all"] = core + extra
    return sets


def stock_mcs(stock: str, aligned: dict, levels=(0.95, 0.99), reps: int = 1000,
              aggregate: int = 100, block_size: int | None = None, seed: int = 0) -> list[dict]:
    """MCS for every horizon of one stock and every model set (column `set`)."""
    rows = []
    for set_name, models in model_sets(list(aligned["probs"])).items():
        for j, h in enumerate(aligned["horizons"]):
            L = loss_matrix(aligned, j, models)
            if L.shape[0] < 2 * max(aggregate, 1) * 10:      # too few events for a meaningful MCS
                continue
            for r in run_mcs(L, models, levels, reps, aggregate, block_size, seed + j):
                rows.append({"stock": stock, "set": set_name, "horizon": int(h), **r})
    return rows
