"""Cross-window summary of the rolling windows (W1 = the plan, W2, W3, ...; config `windows:`).

Each window is evaluated on its own (scripts/evaluate.py + analyse.py --window W): its own
training-day statistics, its own test day, its own MCS. This module only reads the
per-window tables and writes, under `<plan results>/windows/`:

* tables/cross_window_ce.{csv,tex}: per stock x horizon x rep, mean / sd / min / max CE
  improvement (%) over the windows, and the number of windows.
* tables/cross_window_mcs.{csv,tex}: per stock x horizon, share of windows with the
  benchmark excluded from the 99% MCS (core set), and the number of windows.
* tables/cross_window_horizon.{csv,tex}: predictability horizon per stock and window, its
  mean, and the characteristics (over all days of all windows).
* figures/fig1_ce_improvement_by_window.png: figure 1 with one panel per window.
* tables/cross_window_correlations.{csv,tex}: Spearman / partial Spearman (control
  log n_events) of the predictability horizon and dCE% at h = 10, 50, 100 against the stock
  characteristics: per window, for the per-window medians, and for the pooled model.
* figures/fig3_horizon_vs_ratio_windows.png: figure 3, left = per-stock models (median
  horizon over windows, min-max bar), right = pooled model (W1).
"""

from __future__ import annotations

import copy
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from ..runlog import git_hash, write_json
from . import analysis as A
from .correlations import (DCE_HORIZONS, correlation_table, per_stock_targets, pooled_targets,
                           with_pooled_dce)
from .metrics import BENCH


def window_names(cfg: dict) -> list[str]:
    return list(cfg.get("windows") or {})


def window_cfg(cfg: dict, name: str) -> dict:
    """The window's config from the plan config (window None) without reloading it."""
    from ..config import apply_window
    if cfg.get("window"):
        raise ValueError("pass the plan config (no --window) to the cross-window summary")
    return apply_window(copy.deepcopy(cfg), name)


def windows_dir(cfg: dict) -> Path:
    return Path(cfg["paths"]["tables"]).parent / "windows"


def load_window_tables(cfg: dict, names: list[str] | None = None, log=print
                       ) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Concatenated metrics and MCS tables (column `window`) of the evaluated windows."""
    ms, cs, used = [], [], []
    for w in names or window_names(cfg):
        wc = window_cfg(cfg, w)
        t = Path(wc["paths"]["tables"])
        if not (t / "metrics.parquet").exists() or not (t / "mcs.parquet").exists():
            log(f"{w}: no metrics/mcs in {t} (run evaluate --window {w}); skipped")
            continue
        ms.append(pd.read_parquet(t / "metrics.parquet").assign(window=w))
        cs.append(pd.read_parquet(t / "mcs.parquet").assign(window=w))
        used.append({"window": w, **{s: wc["data"]["days"][s] for s in ("train", "val", "test")}})
    if not ms:
        raise FileNotFoundError("no evaluated window")
    return pd.concat(ms, ignore_index=True), pd.concat(cs, ignore_index=True), used


def cross_window_ce(metrics: pd.DataFrame) -> pd.DataFrame:
    m = metrics[metrics["model"] != BENCH]
    g = m.groupby(["stock", "horizon", "model"])["ce_improvement_pct"]
    return pd.DataFrame({"mean_dCE%": g.mean(), "sd_dCE%": g.std(ddof=1), "min_dCE%": g.min(),
                         "max_dCE%": g.max(), "n_windows": g.size()}).reset_index()


def cross_window_mcs(mcs: pd.DataFrame, level: int = 99) -> pd.DataFrame:
    b = A._set(mcs, "core")
    b = b[b["model"] == BENCH]
    g = b.groupby(["stock", "horizon"])[f"in_mcs_{level}"]
    return pd.DataFrame({f"share_windows_bench_excluded_{level}": g.apply(lambda v: float((~v.astype(bool)).mean())),
                         "n_windows": g.size()}).reset_index()


def cross_window_horizon(mcs: pd.DataFrame, chars: pd.DataFrame | None) -> pd.DataFrame:
    rows = [A.predictability_horizons(g).assign(window=w) for w, g in mcs.groupby("window")]
    ph = pd.concat(rows, ignore_index=True)
    piv = ph.pivot(index="stock", columns="window", values="predictability_horizon")
    piv.columns = [f"horizon_{c}" for c in piv.columns]
    v = ph.groupby("stock")["predictability_horizon"]
    out = piv.assign(horizon_mean=v.mean(), horizon_median=v.median(), horizon_min=v.min(),
                     horizon_max=v.max(), n_windows=v.size()).reset_index()
    if chars is not None and len(chars):
        out = chars.merge(out, on="stock", how="right")
    return out.sort_values(["decile", "stock"] if "decile" in out else ["stock"]).reset_index(drop=True)


def median_by_stock(metrics: pd.DataFrame, hz: pd.DataFrame, reps=A.REP_ORDER) -> pd.DataFrame:
    """Per stock: horizon median/min/max over windows + median dCE% per rep at DCE_HORIZONS."""
    m = metrics[metrics["model"].isin(reps) & metrics["horizon"].isin(DCE_HORIZONS)]
    piv = m.groupby(["stock", "model", "horizon"])["ce_improvement_pct"].median().unstack(["model", "horizon"])
    piv.columns = [f"dCE%_{r}_h{h}" for r, h in piv.columns]
    return hz.merge(piv.reset_index(), on="stock", how="left")


def fig_ce_by_window(metrics: pd.DataFrame, out: Path) -> Path:
    plt = A._plt()
    wins = list(dict.fromkeys(metrics["window"]))
    fig, axes = plt.subplots(1, len(wins), figsize=(4.2 * len(wins), 4.0), dpi=200, sharey=True,
                             squeeze=False)
    for i, (ax, w) in enumerate(zip(axes[0], wins)):
        sub = metrics[metrics["window"] == w]
        A.draw_ce_improvement(ax, sub, f"{w} (n = {sub['stock'].nunique()} stocks)", legend=i == 0)
    axes[0][0].set_ylabel("Test CE improvement over benchmark (%)", color=A.INK, fontsize=10)
    fig.suptitle("Cross-entropy improvement vs horizon per window (median, IQR across stocks)",
                 color=A.INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    return A._save(fig, out)


def cross_window(cfg: dict, names: list[str] | None = None, stats_path: Path | None = None,
                 export: bool = True, log=print) -> dict:
    from .pipeline import _stock_entries, export_dir
    metrics, mcs, used = load_window_tables(cfg, names, log)
    out_dir = windows_dir(cfg)
    tables, figs = out_dir / "tables", out_dir / "figures"
    days = sorted({d for u in used for s in ("train", "val", "test") for d in u[s]})
    stats_path = Path(stats_path or Path(cfg["paths"]["meta"]) / "stock_day_stats.parquet")
    chars = None
    if stats_path.exists():
        st = pd.read_parquet(stats_path)
        chars = A.stock_characteristics(st[st["day"].isin(days)] if "day" in st else st, _stock_entries(cfg))
    ce, mc, hz = cross_window_ce(metrics), cross_window_mcs(mcs), cross_window_horizon(mcs, chars)
    H = sorted(int(h) for h in metrics["horizon"].unique())
    by_w = {w: with_pooled_dce(A.summary_by_stock(metrics[metrics["window"] == w], mcs[mcs["window"] == w], chars))
            for w in dict.fromkeys(metrics["window"])}
    med = median_by_stock(metrics, hz)
    corr = [correlation_table(med, per_stock_targets(med, horizon_col="horizon_median"), "per_stock_median_windows")]
    corr += [correlation_table(b, per_stock_targets(b), f"per_stock_{w}") for w, b in by_w.items()]
    pooled_w = [w for w, b in by_w.items()
                if "predictability_horizon_pooled" in b and b["predictability_horizon_pooled"].notna().any()]
    corr += [correlation_table(by_w[w], pooled_targets(), f"pooled_{w}") for w in pooled_w]
    corr = pd.concat(corr, ignore_index=True)
    files = []
    files += A.write_table(ce, tables / "cross_window_ce",
                           "CE improvement (%) over the benchmark across rolling windows")
    files += A.write_table(mc, tables / "cross_window_mcs",
                           "Share of windows with the benchmark excluded from the 99% MCS")
    files += A.write_table(hz, tables / "cross_window_horizon",
                           "Predictability horizon (99% MCS) per stock and window")
    files += A.write_table(med, tables / "cross_window_median",
                           "Per stock: predictability horizon median / min / max over windows and median dCE% "
                           "per representation at h = 10, 50, 100")
    files += A.write_table(corr, tables / "cross_window_correlations",
                           "Spearman / partial Spearman (control log n_events) correlations, per window, "
                           "per-window medians and pooled model", float_fmt="%.4f")
    files.append(fig_ce_by_window(metrics, figs / "fig1_ce_improvement_by_window.png"))
    rho = (float("nan"),) * 2 + (0,)
    if "updates_per_price_change" in hz:
        nw = int(hz["n_windows"].max())
        panels = [A.horizon_panel(med, "horizon_median", f"Per-stock models: median of {nw} windows (bar = min-max)",
                                  "horizon_min", "horizon_max")]
        if pooled_w:
            panels.append(A.horizon_panel(by_w[pooled_w[0]], "predictability_horizon_pooled",
                                          f"Pooled model ({pooled_w[0]})", role_col="pooled_role"))
        f, rhos = A.fig_horizon_vs_ratio(panels, H, figs / "fig3_horizon_vs_ratio_windows.png")
        rho = rhos[0]
        files.append(f)
    res = {"git": git_hash(), "windows": used,
           "spearman_median_horizon_vs_updates_per_price_change": {"rho": rho[0], "p": rho[1], "n": rho[2]},
           "correlations": corr.replace({np.nan: None}).to_dict("records"),
           "files": [str(f) for f in files]}
    write_json(res, tables / "cross_window.json")
    files.append(tables / "cross_window.json")
    for f in files:
        log(f"wrote {f}")
    exp = export_dir(cfg)
    if export and exp:
        for f in files:
            dest = exp / "windows" / f.parent.name / f.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest)
        log(f"copied to {exp / 'windows'}")
    return {"ce": ce, "mcs": mc, "horizon": hz, "median": med, "correlations_table": corr, **res}
