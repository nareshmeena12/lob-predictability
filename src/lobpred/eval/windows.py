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
* figures/fig3_horizon_vs_ratio_windows.png: figure 3 with the median predictability
  horizon over windows and a min-max bar per stock.
"""

from __future__ import annotations

import copy
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from ..runlog import git_hash, write_json
from . import analysis as A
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


def fig_horizon_vs_ratio_windows(hz: pd.DataFrame, horizons, out: Path) -> tuple[Path, tuple]:
    """Median predictability horizon over windows (dot) with its min-max range (bar)."""
    plt = A._plt()
    s = hz.dropna(subset=["updates_per_price_change", "horizon_median"])
    grid = [0] + list(horizons)
    idx = lambda v: np.interp(v, grid, range(len(grid)))     # position on the categorical grid
    y, lo, hi = idx(s["horizon_median"]), idx(s["horizon_min"]), idx(s["horizon_max"])
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=200)
    A._style(ax)
    ax.errorbar(s["updates_per_price_change"], y, yerr=[y - lo, hi - y], fmt="none",
                ecolor="#257de0", elinewidth=1.5, capsize=3, alpha=0.6, zorder=2)
    ax.scatter(s["updates_per_price_change"], y, s=48, color="#257de0", edgecolor="white",
               linewidth=2, zorder=3)
    for xi, yi, st in zip(s["updates_per_price_change"], y, s["stock"]):
        ax.annotate(st, (xi, yi), xytext=(5, 4), textcoords="offset points", fontsize=8, color=A.INK)
    rho = A.spearman(s["updates_per_price_change"], s["horizon_median"])
    A.log_x_plain(ax)
    ax.set_yticks(range(len(grid)), ["none"] + [str(h) for h in horizons])
    ax.text(0.02, 0.97, f"Spearman ρ (median horizon) = {rho[0]:.2f}  (p = {rho[1]:.3f}, n = {rho[2]})",
            transform=ax.transAxes, va="top", fontsize=9, color=A.INK)
    ax.set_xlabel("Order-book updates per mid-price change (mean over days)", color=A.INK, fontsize=10)
    ax.set_ylabel("Predictability horizon h", color=A.INK, fontsize=10)
    ax.set_title(f"Predictability horizon vs update ratio ({hz['n_windows'].max()} windows; bar = min-max)",
                 color=A.INK, fontsize=10, loc="left")
    fig.tight_layout()
    return A._save(fig, out), rho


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
    files = []
    files += A.write_table(ce, tables / "cross_window_ce",
                           "CE improvement (%) over the benchmark across rolling windows")
    files += A.write_table(mc, tables / "cross_window_mcs",
                           "Share of windows with the benchmark excluded from the 99% MCS")
    files += A.write_table(hz, tables / "cross_window_horizon",
                           "Predictability horizon (99% MCS) per stock and window")
    files.append(fig_ce_by_window(metrics, figs / "fig1_ce_improvement_by_window.png"))
    rho = (float("nan"),) * 2 + (0,)
    if "updates_per_price_change" in hz:
        f, rho = fig_horizon_vs_ratio_windows(hz, H, figs / "fig3_horizon_vs_ratio_windows.png")
        files.append(f)
    res = {"git": git_hash(), "windows": used,
           "spearman_median_horizon_vs_updates_per_price_change": {"rho": rho[0], "p": rho[1], "n": rho[2]},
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
    return {"ce": ce, "mcs": mc, "horizon": hz, **res}
