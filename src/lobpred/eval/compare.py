"""B6: ITCH 6-day study vs Databento 6-month study, per common stock.

Inputs are the two studies' cross-window summaries (`windows/tables/cross_window_median.csv`:
median over windows of the predictability horizon and of dCE% per representation). Figure:
left, predictability horizon (ITCH x, Databento y, diagonal = same); right, dCE% at h = 10
per representation. Spearman rho across the common stocks per panel.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis as A

REPS = ("deepLOB", "deepOF", "deepVOL")


def merge_studies(itch: pd.DataFrame, dbn: pd.DataFrame, h: int = 10) -> pd.DataFrame:
    cols = ["stock", "horizon_median", "horizon_min", "horizon_max"] + [f"dCE%_{r}_h{h}" for r in REPS]
    a = itch[[c for c in cols if c in itch]].rename(columns=lambda c: c if c == "stock" else f"itch_{c}")
    b = dbn[[c for c in cols if c in dbn]].rename(columns=lambda c: c if c == "stock" else f"dbn_{c}")
    return a.merge(b, on="stock", how="inner").sort_values("stock").reset_index(drop=True)


def fig_compare(m: pd.DataFrame, horizons, out: Path, h: int = 10) -> tuple[Path, dict]:
    plt = A._plt()
    grid = [0] + list(horizons)
    pos = lambda v: np.interp(np.asarray(v, float), grid, range(len(grid)))   # noqa: E731
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6), dpi=200)
    rho = {}
    A._style(ax1)
    x, y = pos(m["itch_horizon_median"]), pos(m["dbn_horizon_median"])
    ax1.plot([0, len(grid) - 1], [0, len(grid) - 1], color=A.INK2, linewidth=1, linestyle="--", zorder=1)
    ax1.scatter(x, y, s=48, color="#257de0", edgecolor="white", linewidth=2, zorder=3)
    for xi, yi, s in zip(x, y, m["stock"]):
        ax1.annotate(s, (xi, yi), xytext=(4, 3), textcoords="offset points", fontsize=7, color=A.INK)
    rho["horizon"] = A.spearman(m["itch_horizon_median"], m["dbn_horizon_median"])
    ticks = ["none"] + [str(v) for v in horizons]
    ax1.set_xticks(range(len(grid)), ticks, fontsize=8)
    ax1.set_yticks(range(len(grid)), ticks, fontsize=8)
    ax1.set_xlabel("ITCH, 6 days (median over 3 windows)", color=A.INK, fontsize=10)
    ax1.set_ylabel("Databento, 6 months (median over 5 windows)", color=A.INK, fontsize=10)
    ax1.set_title(f"Predictability horizon (ρ = {rho['horizon'][0]:.2f}, n = {rho['horizon'][2]})",
                  color=A.INK, fontsize=10, loc="left")
    A._style(ax2)
    allv = []
    for r in REPS:
        a, b = f"itch_dCE%_{r}_h{h}", f"dbn_dCE%_{r}_h{h}"
        if a in m and b in m:
            rho[f"dCE_{r}"] = A.spearman(m[a], m[b])
            ax2.scatter(m[a], m[b], s=40, color=A.REP_COLORS[r], edgecolor="white", linewidth=1.5, zorder=3,
                        label=f"{r} (ρ = {rho[f'dCE_{r}'][0]:.2f})")
            allv += list(m[a].dropna()) + list(m[b].dropna())
    if allv:
        lo, hi = min(allv), max(allv)
        ax2.plot([lo, hi], [lo, hi], color=A.INK2, linewidth=1, linestyle="--", zorder=1)
    ax2.axhline(0, color=A.GRID, linewidth=1)
    ax2.axvline(0, color=A.GRID, linewidth=1)
    ax2.set_xlabel(f"ITCH: dCE% at h = {h} (median over windows)", color=A.INK, fontsize=10)
    ax2.set_ylabel(f"Databento: dCE% at h = {h}", color=A.INK, fontsize=10)
    ax2.set_title(f"CE improvement over the benchmark at h = {h}", color=A.INK, fontsize=10, loc="left")
    ax2.legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle(f"ITCH 6-day study vs Databento 6-month study ({len(m)} common stocks)", color=A.INK,
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    return A._save(fig, out), rho
