"""Predictability horizon per stock and its relation to stock characteristics (SPEC §9).

* Predictability horizon of a stock = largest h such that the benchmark is **excluded**
  from the 99% MCS at every horizon <= h (0 if it is not excluded at the first horizon,
  h = 10). `n_horizons_predictable` counts all excluded horizons (contiguous or not).
  Per-stock models: MCS set 'core'; pooled model: set 'pooled' (benchmark vs pooled on the
  in-sample stocks, vs zero-shot on the held-out stocks).
* Characteristics: per-stock means over the built days of `stock_day_stats.parquet`
  (updates per mid-price change, relative tick, spread), decile from the plan's stock list (data.stocks_file).
* Figures (static PNG, light theme, colour = representation in a fixed order):
  1. CE improvement over the benchmark vs horizon: median across stocks with IQR band.
  2. Predictability horizon per stock (stocks in decile order).
  3. Predictability horizon vs updates-per-price-change ratio, Spearman rho.
* Tables: per-stock summary and per-horizon summary as CSV + LaTeX.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import BENCH

REP_ORDER = ["deepLOB", "deepOF", "deepVOL"]
# dataviz reference palette, categorical slots 1-3 (validated all-pairs for 3 series)
REP_COLORS = {"deepLOB": "#257de0", "deepOF": "#f47230", "deepVOL": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"


POOLED_MODELS = ("pooled", "zeroshot", "finetuned")


def _set(mcs: pd.DataFrame, name: str) -> pd.DataFrame:
    """Rows of one MCS model set (files without a `set` column hold only the core set)."""
    if "set" not in mcs:
        return mcs
    sub = mcs[mcs["set"] == name]
    return sub if len(sub) or name == "core" else mcs[mcs["set"] == "core"]


def contiguous_horizon(horizons, excluded) -> int:
    """Largest h with the benchmark excluded at every tested horizon <= h (0 if not at the first)."""
    best = 0
    for h, e in sorted(zip(horizons, excluded)):
        if not e:
            break
        best = int(h)
    return best


def predictability_horizons(mcs: pd.DataFrame, level: int = 99, set_name: str = "core") -> pd.DataFrame:
    """Per stock: predictability horizon (contiguous from the first horizon) with the benchmark
    outside the `level`% MCS of `set_name`, and the count of excluded horizons.
    'core' (benchmark + per-stock representations) is the Phase 1 definition."""
    if set_name != "core" and ("set" not in mcs or not (mcs["set"] == set_name).any()):
        b = mcs[:0]
    else:
        b = _set(mcs, set_name)
    b = b[b["model"] == BENCH]
    out_col = f"in_mcs_{level}"
    rows = []
    for stock, g in b.groupby("stock"):
        excl = ~g[out_col].astype(bool)
        rows.append({"stock": stock,
                     "predictability_horizon": contiguous_horizon(g["horizon"], excl),
                     "n_horizons_predictable": int(excl.sum()), "n_horizons_tested": int(len(g))})
    return pd.DataFrame(rows, columns=["stock", "predictability_horizon", "n_horizons_predictable",
                                       "n_horizons_tested"])


def pooled_horizons(mcs: pd.DataFrame, level: int = 99) -> pd.DataFrame:
    """Pooled model's predictability horizon per stock (set 'pooled'): role 'in-sample'
    (benchmark vs pooled) or 'held-out' (benchmark vs zero-shot)."""
    cols = ["stock", "predictability_horizon_pooled", "n_horizons_predictable_pooled", "pooled_role"]
    if "set" not in mcs or not (mcs["set"] == "pooled").any():
        return pd.DataFrame(columns=cols)
    p = mcs[mcs["set"] == "pooled"]
    role = (p[p["model"] != BENCH].groupby("stock")["model"].first()
            .map({"pooled": "in-sample", "zeroshot": "held-out"}))
    ph = predictability_horizons(mcs, level, "pooled").rename(columns={
        "predictability_horizon": "predictability_horizon_pooled",
        "n_horizons_predictable": "n_horizons_predictable_pooled"})
    ph["pooled_role"] = ph["stock"].map(role)
    return ph[cols]


def stock_characteristics(stats: pd.DataFrame, stocks: list[dict] | None = None) -> pd.DataFrame:
    cols = [c for c in ["updates_per_price_change", "relative_tick", "spread_mean_ticks",
                        "share_time_spread_1tick", "n_events", "mean_mid"] if c in stats]
    ch = stats.groupby("symbol")[cols].mean().reset_index().rename(columns={"symbol": "stock"})
    if stocks:
        dec = pd.DataFrame([{"stock": s["symbol"], "decile": s.get("decile")} for s in stocks
                            if isinstance(s, dict)])
        if len(dec):
            ch = ch.merge(dec, on="stock", how="left")
    return ch


def summary_by_stock(metrics: pd.DataFrame, mcs: pd.DataFrame, chars: pd.DataFrame | None,
                     horizons_show=(10, 50, 100)) -> pd.DataFrame:
    s = pd.DataFrame({"stock": sorted(metrics["stock"].unique())}).merge(
        predictability_horizons(mcs), on="stock", how="left")      # stocks without an MCS: NaN
    ph = pooled_horizons(mcs)
    if len(ph):
        s = s.merge(ph, on="stock", how="left")
    m = metrics[metrics["model"] != BENCH]
    for h in horizons_show:
        piv = m[m["horizon"] == h].pivot(index="stock", columns="model", values="ce_improvement_pct")
        piv.columns = [f"dCE%_{c}_h{h}" for c in piv.columns]
        s = s.merge(piv.reset_index(), on="stock", how="left")
    if chars is not None and len(chars):
        s = chars.merge(s, on="stock", how="right")
    if "decile" in s:
        s = s.sort_values(["decile", "stock"])
    return s.reset_index(drop=True)


def summary_by_horizon(metrics: pd.DataFrame, mcs: pd.DataFrame) -> pd.DataFrame:
    """Per horizon: median CE improvement per rep, share of stocks where each model is in the
    99% MCS, and the number of stocks with the benchmark excluded."""
    m = metrics[metrics["model"] != BENCH]
    out = m.pivot_table(index="horizon", columns="model", values="ce_improvement_pct",
                        aggfunc="median")
    out.columns = [f"median_dCE%_{c}" for c in out.columns]
    share = _set(mcs, "all").pivot_table(index="horizon", columns="model", values="in_mcs_99",
                                         aggfunc="mean")
    share.columns = [f"share_in_MCS99_{c}" for c in share.columns]
    out = out.join(share)
    core = _set(mcs, "core")
    b = core[core["model"] == BENCH].groupby("horizon")["in_mcs_99"]
    out["n_stocks_predictable"] = b.apply(lambda v: int((~v.astype(bool)).sum()))
    out["n_stocks"] = b.size()
    return out.reset_index()


def write_table(df: pd.DataFrame, path_stem: Path, caption: str, float_fmt="%.3f") -> list[Path]:
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    csv, tex = path_stem.with_suffix(".csv"), path_stem.with_suffix(".tex")
    df.to_csv(csv, index=False)
    body = df.to_latex(index=False, float_format=lambda x: float_fmt % x, na_rep="--",
                       escape=True)
    tex.write_text(f"% {caption}\n{body}", encoding="utf-8")
    return [csv, tex]


def spearman(x, y) -> tuple[float, float, int]:
    from scipy.stats import spearmanr
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return np.nan, np.nan, int(ok.sum())
    r = spearmanr(x[ok], y[ok])
    return float(r.statistic), float(r.pvalue), int(ok.sum())


# ---------------------------------------------------------------- figures
def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelcolor=INK, labelsize=9, width=0.8)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def draw_ce_improvement(ax, metrics: pd.DataFrame, title: str, legend: bool = True) -> None:
    """Median (line) and IQR (band) across stocks of the CE improvement per rep, on `ax`."""
    m = metrics[metrics["model"].isin(REP_ORDER)]
    _style(ax)
    H = sorted(m["horizon"].unique())
    for r in [r for r in REP_ORDER if r in set(m["model"])]:
        g = m[m["model"] == r].groupby("horizon")["ce_improvement_pct"]
        q = g.quantile([0.25, 0.5, 0.75]).unstack().reindex(H)
        c = REP_COLORS[r]
        ax.fill_between(H, q[0.25], q[0.75], color=c, alpha=0.12, linewidth=0)
        ax.plot(H, q[0.5], color=c, linewidth=2, marker="o", markersize=4.5,
                markeredgecolor="white", markeredgewidth=1, label=r)
    ax.axhline(0, color=INK2, linewidth=1)
    ax.set_xscale("log")
    ax.set_xticks(H, [str(h) for h in H])
    ax.minorticks_off()
    ax.set_xlabel("Horizon h (order-book events)", color=INK, fontsize=10)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    if legend:
        ax.legend(frameon=False, fontsize=9, loc="upper right")


def fig_ce_improvement(metrics: pd.DataFrame, out: Path) -> Path:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=200)
    draw_ce_improvement(ax, metrics, "Cross-entropy improvement vs horizon (median, IQR across stocks)")
    ax.set_ylabel("Test CE improvement over benchmark (%)", color=INK, fontsize=10)
    fig.tight_layout()
    return _save(fig, out)


def fig_pooled(metrics: pd.DataFrame, rep: str, out: Path) -> Path:
    """Median CE improvement by horizon. Left: in-sample stocks, per-stock vs pooled.
    Right: held-out stocks, per-stock vs zero-shot vs fine-tuned. Same colour = same weights
    family (per-stock blue, pooled/zero-shot orange, fine-tuned aqua)."""
    plt = _plt()
    H = sorted(metrics["horizon"].unique())
    piv = metrics.pivot_table(index=["stock", "horizon"], columns="model",
                              values="ce_improvement_pct").reset_index()
    ins = piv[piv.get("pooled", pd.Series(np.nan, index=piv.index)).notna()] if "pooled" in piv else piv[:0]
    hold = piv[piv["zeroshot"].notna()] if "zeroshot" in piv else piv[:0]
    panels = [("In-sample stocks", ins, [(rep, f"per-stock {rep}", "#257de0"),
                                          ("pooled", "pooled", "#f47230")]),
              ("Held-out stocks", hold, [(rep, f"per-stock {rep}", "#257de0"),
                                         ("zeroshot", "pooled, zero-shot", "#f47230"),
                                         ("finetuned", "pooled, fine-tuned", "#00b894")])]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), dpi=200, sharey=True)
    for ax, (title, df, series) in zip(axes, panels):
        _style(ax)
        n = df["stock"].nunique()
        for col, label, c in series:
            if col not in df or df[col].isna().all():
                continue
            med = df.groupby("horizon")[col].median().reindex(H)
            ax.plot(H, med, color=c, linewidth=2, marker="o", markersize=4.5,
                    markeredgecolor="white", markeredgewidth=1, label=label)
        ax.axhline(0, color=INK2, linewidth=1)
        ax.set_xscale("log")
        ax.set_xticks(H, [str(h) for h in H])
        ax.minorticks_off()
        ax.set_xlabel("Horizon h (order-book events)", color=INK, fontsize=10)
        ax.set_title(f"{title} (n = {n}, median)", color=INK, fontsize=11, loc="left")
        ax.legend(frameon=False, fontsize=9, loc="best")
    axes[0].set_ylabel("Test CE improvement over benchmark (%)", color=INK, fontsize=10)
    fig.tight_layout()
    return _save(fig, out)


def summary_tsfm(metrics: pd.DataFrame, mcs: pd.DataFrame) -> pd.DataFrame:
    m = metrics[metrics["model"] != BENCH]
    out = m.pivot_table(index="horizon", columns="model", values="ce_improvement_pct",
                        aggfunc="median")
    out.columns = [f"median_dCE%_{c}" for c in out.columns]
    share = _set(mcs, "all").pivot_table(index="horizon", columns="model", values="in_mcs_99",
                                         aggfunc="mean")
    share.columns = [f"share_in_MCS99_{c}" for c in share.columns]
    out = out.join(share)
    out["n_stocks"] = m.groupby("horizon")["stock"].nunique()
    out["n_origins_median"] = m.groupby("horizon")["n"].median()
    return out.reset_index()


def summary_oop(metrics: pd.DataFrame) -> pd.DataFrame:
    """Per horizon and rep: median CE improvement over the benchmark, share of stocks with an
    improvement, number of stocks."""
    m = metrics[metrics["model"] != BENCH]
    g = m.groupby(["horizon", "model"])["ce_improvement_pct"]
    out = pd.DataFrame({"median_dCE%": g.median(), "share_improved": g.apply(lambda v: float((v > 0).mean())),
                        "n_stocks": g.size()}).reset_index()
    return out.pivot(index="horizon", columns="model").pipe(
        lambda d: d.set_axis([f"{a}_{b}" for a, b in d.columns], axis=1)).reset_index()


TSFM_COLORS = ["#f47230", "#00b894", "#f2a600", "#ee7fac"]   # categorical slots 2-5 (slot 1 = reference)


def fig_tsfm(metrics: pd.DataFrame, out: Path) -> Path:
    """Median CE improvement by horizon on the TSFM origins: reference per-stock model vs
    each foundation-model variant."""
    plt = _plt()
    m = metrics[metrics["model"] != BENCH]
    H = sorted(m["horizon"].unique())
    ref = [x for x in REP_ORDER if x in set(m["model"])]
    others = sorted(set(m["model"]) - set(ref))
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=200)
    _style(ax)
    bases = list(dict.fromkeys(o.removesuffix("_cal") for o in others))
    color = dict(zip(bases, TSFM_COLORS))
    series = [(r, REP_COLORS[r], "-", r) for r in ref]
    for o in others:                      # same hue per model: raw dashed, calibrated solid
        b = o.removesuffix("_cal")
        cal = o.endswith("_cal")
        series.append((o, color.get(b, INK2), "-" if cal else "--",
                       f"{b.replace('_', ' ')} ({'calibrated' if cal else 'raw'})"))
    for name, c, ls, label in series:
        med = m[m["model"] == name].groupby("horizon")["ce_improvement_pct"].median().reindex(H)
        ax.plot(H, med, color=c, linewidth=2, linestyle=ls, marker="o", markersize=4.5,
                markeredgecolor="white", markeredgewidth=1, label=label)
    ax.axhline(0, color=INK2, linewidth=1)
    ax.set_xscale("log")
    ax.set_xticks(H, [str(h) for h in H])
    ax.minorticks_off()
    ax.set_xlabel("Horizon h (order-book events)", color=INK, fontsize=10)
    ax.set_ylabel("Test CE improvement over benchmark (%)", color=INK, fontsize=10)
    ax.set_title(f"Zero-shot foundation models vs per-stock model "
                 f"(n = {m['stock'].nunique()} stocks, median)", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="best")
    fig.tight_layout()
    return _save(fig, out)


def fig_horizon_per_stock(summary: pd.DataFrame, horizons, out: Path) -> Path:
    plt = _plt()
    s = summary.copy()
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=200)
    _style(ax)
    ax.grid(axis="x", visible=False)
    labels = [f"{st}\n(d{int(d)})" if "decile" in s and pd.notna(d) else st
              for st, d in zip(s["stock"], s["decile"] if "decile" in s else [None] * len(s))]
    # categorical y = index of the horizon grid (0 = none) so the log-spaced grid reads evenly
    grid = [0] + list(horizons)
    pos = [grid.index(h) if h in grid else 0 for h in s["predictability_horizon"]]
    ax.bar(range(len(s)), pos, width=0.6, color="#257de0", edgecolor="white", linewidth=2)
    for i, (p, h) in enumerate(zip(pos, s["predictability_horizon"])):
        txt = "n/a" if pd.isna(h) else (str(int(h)) if h else "none")   # n/a: no MCS for the stock
        ax.text(i, p + 0.1, txt, ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_yticks(range(len(grid)), ["none"] + [str(h) for h in horizons])
    ax.set_ylim(0, len(grid) - 0.3)
    ax.set_xticks(range(len(s)), labels, fontsize=8)
    ax.set_ylabel("Predictability horizon h", color=INK, fontsize=10)
    ax.set_title("Largest h with the benchmark excluded from the 99% MCS",
                 color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    return _save(fig, out)


ROLE_MARKERS = {"in-sample": ("o", "pooled, in-sample"), "held-out": ("D", "zero-shot, held-out")}


def horizon_panel(df: pd.DataFrame, horizon_col: str, title: str, lo_col: str | None = None,
                  hi_col: str | None = None, role_col: str | None = None) -> dict:
    """One panel of figure 3: x = updates per price change, y = horizon (optional bars / roles)."""
    keep = ["stock", "updates_per_price_change", horizon_col] + [c for c in (lo_col, hi_col, role_col) if c]
    d = df[[c for c in keep if c in df]].dropna(subset=["updates_per_price_change", horizon_col])
    return {"title": title, "df": d, "y": horizon_col, "lo": lo_col, "hi": hi_col, "role": role_col}


def fig_horizon_vs_ratio(panels: list[dict], horizons, out: Path) -> tuple[Path, list[tuple]]:
    """Predictability horizon vs updates per mid-price change, one panel per model group,
    Spearman rho per panel. Bars (lo/hi) show a min-max range (e.g. over windows)."""
    plt = _plt()
    grid = [0] + list(horizons)
    pos = lambda v: np.interp(np.asarray(v, float), grid, range(len(grid)))   # noqa: E731
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(6.4 * n if n > 1 else 6.4, 4.0), dpi=200, squeeze=False,
                             sharey=True)
    rhos = []
    for ax, p in zip(axes[0], panels):
        _style(ax)
        d = p["df"]
        x, y = d["updates_per_price_change"], pos(d[p["y"]])
        if p.get("lo") and p.get("hi") and len(d):
            lo, hi = pos(d[p["lo"]]), pos(d[p["hi"]])
            ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="none", ecolor="#257de0", elinewidth=1.5,
                        capsize=3, alpha=0.6, zorder=2)
        if p.get("role") and p["role"] in d:
            for role, (mk, label) in ROLE_MARKERS.items():
                m = (d[p["role"]] == role).to_numpy()
                if m.any():
                    ax.scatter(x[m], y[m], s=48, marker=mk, color="#f47230", edgecolor="white",
                               linewidth=2, zorder=3, label=label)
            ax.legend(frameon=False, fontsize=8, loc="lower right")
        else:
            ax.scatter(x, y, s=48, color="#257de0", edgecolor="white", linewidth=2, zorder=3)
        for xi, yi, st in zip(x, y, d["stock"]):
            ax.annotate(st, (xi, yi), xytext=(5, 4), textcoords="offset points", fontsize=8, color=INK)
        rho = spearman(x, d[p["y"]])
        rhos.append(rho)
        if len(d):
            log_x_plain(ax)
        ax.set_yticks(range(len(grid)), ["none"] + [str(h) for h in horizons])
        ax.text(0.02, 0.97, f"Spearman ρ = {rho[0]:.2f}  (p = {rho[1]:.3f}, n = {rho[2]})",
                transform=ax.transAxes, va="top", fontsize=9, color=INK)
        ax.set_xlabel("Order-book updates per mid-price change (mean over days)", color=INK, fontsize=10)
        ax.set_title(p["title"], color=INK, fontsize=10, loc="left")
    axes[0][0].set_ylabel("Predictability horizon h", color=INK, fontsize=10)
    fig.tight_layout()
    return _save(fig, out), rhos


def log_x_plain(ax) -> None:
    """Log x-axis with plain-number ticks at 1, 2, 5 x 10^k."""
    from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())


def _save(fig, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    _plt().close(fig)
    return out
