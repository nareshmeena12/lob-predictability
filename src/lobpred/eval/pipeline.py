"""Evaluate all finished runs (M7) and build tables/figures (M8); called by scripts/ and notebooks.

evaluate(cfg) : <runs>/train/<STOCK>__<rep>/preds_test.npz
                -> <tables>/eval/<STOCK>.metrics.parquet, <STOCK>.mcs.parquet (cached per stock)
                -> <tables>/metrics.{parquet,csv}, <tables>/mcs.{parquet,csv}
analyse(cfg)  : metrics + mcs + meta/stock_day_stats.parquet + data.stocks_file
                -> <tables>/summary_by_stock.{csv,tex}, summary_by_horizon.{csv,tex},
                   <figures>/fig1..3*.png, <tables>/analysis.json; copies to export_root/<plan>.
"""

from __future__ import annotations

import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..build import all_days
from ..config import REPO_ROOT
from ..runlog import git_hash, write_json
from . import analysis as A
from .correlations import stock_correlations
from .mcs import mcs_columns, model_sets, stock_mcs
from .metrics import align_stock, load_preds, stock_metrics


MODEL_DIRS = ("train", "pooled", "finetune")     # Phase 1 runs + Phase 2 pooled models


def find_preds(runs_dirs: Path | list[Path], stocks: list[str] | None = None,
               models: list[str] | None = None) -> dict[str, dict[str, Path]]:
    """{stock: {model: preds path}} from `<dir>/<STOCK>__<model>/preds_test.npz`."""
    out: dict[str, dict[str, Path]] = defaultdict(dict)
    dirs = [runs_dirs] if isinstance(runs_dirs, (str, Path)) else runs_dirs
    for d in dirs:
        for f in sorted(Path(d).glob("*__*/preds_test.npz")):
            stock, _, model = f.parent.name.partition("__")
            if (stocks is None or stock in stocks) and (models is None or model in models):
                out[stock][model] = f
    return dict(out)


def _tsfm_preds(cfg: dict, stocks: list[str] | None) -> dict[str, dict[str, Path]]:
    """Foundation-model preds + the per-stock reference run, for stocks that have both."""
    runs = Path(cfg["paths"]["runs"])
    tsfm = find_preds(runs / "tsfm", stocks)
    ref = find_preds(runs / "train", list(tsfm), models=[cfg["tsfm"].get("reference_rep", "deepLOB")])
    return {s: {**ref.get(s, {}), **m} for s, m in tsfm.items() if s in ref}


def _cached_sets_ok(fc: Path, files: dict) -> bool:
    """The cached MCS has every model set the current models call for (e.g. a new 'pooled' set)."""
    c = pd.read_parquet(fc)
    if "set" not in c.columns:
        return False
    return c.empty or set(c["set"]) >= set(model_sets(list(files)))


def evaluate(cfg: dict, stocks: list[str] | None = None, runs_dir: Path | None = None,
             tables_dir: Path | None = None, reps: int | None = None, aggregate: int | None = None,
             block_size: int | None = None, force: bool = False, kind: str = "main",
             log=print) -> dict[str, pd.DataFrame]:
    """kind 'main': per-stock + pooled models on every test event -> metrics/mcs tables.
    kind 'tsfm': foundation models vs the reference per-stock run on the TSFM origins only
    -> tsfm_metrics/tsfm_mcs tables.
    kind 'oop': per-stock models on the out-of-period days -> oop_metrics/oop_mcs tables."""
    ev = cfg["eval"]
    prefix = "" if kind == "main" else f"{kind}_"
    if kind == "tsfm":
        aggregate = aggregate or ev.get("tsfm_aggregate", 1)
    runs_dirs = [Path(runs_dir)] if runs_dir else [Path(cfg["paths"]["runs"]) / d for d in MODEL_DIRS]
    tables = Path(tables_dir or cfg["paths"]["tables"])
    cache = tables / f"eval{'_' + kind if prefix else ''}"
    cache.mkdir(parents=True, exist_ok=True)
    reps = reps or ev["mcs_reps"]
    aggregate = aggregate or ev.get("mcs_aggregate", 100)
    block_size = block_size or ev.get("mcs_block_size")
    levels = tuple(ev["mcs_levels"])
    if kind == "main":
        found = find_preds(runs_dirs, stocks)
    elif kind == "tsfm":
        found = _tsfm_preds(cfg, stocks)
    else:
        found = find_preds(Path(cfg["paths"]["runs"]) / kind, stocks)
    if not found:
        if kind != "main":
            log(f"{kind}: no predictions to evaluate; skipped")
            return {}
        raise FileNotFoundError(f"no preds_test.npz under {[str(d) for d in runs_dirs]}")
    expected = set(cfg["inputs"]["representations"]) if kind == "main" else set()
    all_m, all_c = [], []
    for stock, files in sorted(found.items()):
        fm, fc = cache / f"{stock}.metrics.parquet", cache / f"{stock}.mcs.parquet"
        newest = max(p.stat().st_mtime for p in files.values())
        if not force and fm.exists() and fc.exists() and fm.stat().st_mtime >= newest \
                and set(pd.read_parquet(fm)["model"]) >= set(files) \
                and _cached_sets_ok(fc, files):
            log(f"{stock}: cached")
        else:
            t0 = time.time()
            if not expected <= set(files):
                log(f"{stock}: WARNING per-stock runs missing: {sorted(expected - set(files))}")
            aligned = align_stock({r: load_preds(p) for r, p in files.items()})
            m = pd.DataFrame(stock_metrics(stock, aligned))
            c = pd.DataFrame(stock_mcs(stock, aligned, levels, reps, aggregate, block_size,
                                       seed=cfg["train"]["seed"]), columns=mcs_columns(levels))
            if c.empty:
                log(f"{stock}: too few test events for an MCS with {aggregate}-event blocks")
            m.to_parquet(fm)
            c.to_parquet(fc)
            bl = sorted(c["block_length"].unique()) if len(c) else []
            log(f"{stock}: {len(aligned['labels']):,} test events, reps {sorted(files)}, "
                f"MCS block length {bl} x {aggregate} events, {time.time() - t0:.1f}s")
        all_m.append(pd.read_parquet(fm))
        all_c.append(pd.read_parquet(fc))
    metrics, mcs = pd.concat(all_m, ignore_index=True), pd.concat(all_c, ignore_index=True)
    for name, df in ((f"{prefix}metrics", metrics), (f"{prefix}mcs", mcs)):
        df.to_parquet(tables / f"{name}.parquet")
        df.to_csv(tables / f"{name}.csv", index=False)
    write_json({"git": git_hash(), "stocks": sorted(found), "mcs_reps": reps,
                "mcs_aggregate": aggregate, "mcs_block_size": block_size, "levels": levels,
                "block_lengths": sorted(map(int, mcs["block_length"].unique())) if len(mcs) else []},
               tables / f"{prefix}evaluate.json")
    log(f"wrote {tables / f'{prefix}metrics.parquet'} ({len(metrics)} rows), "
        f"{tables / f'{prefix}mcs.parquet'} ({len(mcs)} rows)")
    return {"metrics": metrics, "mcs": mcs}


def export_dir(cfg: dict) -> Path | None:
    """export_root/<plan>[/<window>] (None without an export root)."""
    exp = cfg["runtime"].get("export_root")
    if not exp:
        return None
    d = Path(exp) / cfg.get("plan", "base")
    return d / cfg["window_dir"] if cfg.get("window_dir") else d


def _stock_entries(cfg: dict) -> list[dict]:
    import yaml
    f = REPO_ROOT / cfg["data"]["stocks_file"]
    if not f.exists():
        return []
    doc = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
    return [s for s in doc.get("stocks") or [] if isinstance(s, dict)]


def analyse(cfg: dict, tables_dir: Path | None = None, figures_dir: Path | None = None,
            stats_path: Path | None = None, export: bool = True, log=print) -> dict:
    tables = Path(tables_dir or cfg["paths"]["tables"])
    figs = Path(figures_dir or cfg["paths"]["figures"])
    metrics = pd.read_parquet(tables / "metrics.parquet")
    mcs = pd.read_parquet(tables / "mcs.parquet")
    stats_path = Path(stats_path or Path(cfg["paths"]["meta"]) / "stock_day_stats.parquet")
    chars = None
    if stats_path.exists():
        st = pd.read_parquet(stats_path)
        st = st[st["day"].isin(all_days(cfg))] if "day" in st else st   # plan days only (not 2019)
        chars = A.stock_characteristics(st, _stock_entries(cfg))
    else:
        log(f"WARNING {stats_path} missing: no stock characteristics / figure 3")
    H = sorted(int(h) for h in metrics["horizon"].unique())
    by_stock = A.summary_by_stock(metrics, mcs, chars)
    by_h = A.summary_by_horizon(metrics, mcs)
    out = []
    out += A.write_table(by_stock, tables / "summary_by_stock",
                         "Per stock: predictability horizon (99% MCS), CE improvement (%) over the "
                         "train+val benchmark, characteristics")
    out += A.write_table(by_h, tables / "summary_by_horizon",
                         "Per horizon: median CE improvement (%) and share of stocks in the 99% MCS")
    out.append(A.fig_ce_improvement(metrics, figs / "fig1_ce_improvement_vs_horizon.png"))
    if metrics["model"].isin(A.POOLED_MODELS).any():
        out.append(A.fig_pooled(metrics, cfg["pooled"]["rep"], figs / "fig4_pooled_vs_per_stock.png"))
    out.append(A.fig_horizon_per_stock(by_stock, H, figs / "fig2_predictability_horizon.png"))
    rho = (float("nan"),) * 2 + (0,)
    corr = stock_correlations(by_stock)
    out += A.write_table(corr, tables / "correlations",
                         "Spearman and partial Spearman (control: log n_events) correlations of "
                         "predictability with stock characteristics", float_fmt="%.4f")
    if "updates_per_price_change" in by_stock:
        win = f" ({cfg['window']})" if cfg.get("window") else ""
        panels = [A.horizon_panel(by_stock, "predictability_horizon", f"Per-stock models{win}")]
        if "predictability_horizon_pooled" in by_stock and by_stock["predictability_horizon_pooled"].notna().any():
            panels.append(A.horizon_panel(by_stock, "predictability_horizon_pooled", f"Pooled model{win}",
                                          role_col="pooled_role"))
        p, rhos = A.fig_horizon_vs_ratio(panels, H, figs / "fig3_horizon_vs_update_ratio.png")
        rho = rhos[0]
        out.append(p)
    if (tables / "oop_metrics.parquet").exists():
        om = pd.read_parquet(tables / "oop_metrics.parquet")
        sk = Path(cfg["paths"]["runs"]) / "oop" / "skipped.json"
        out += A.write_table(A.summary_oop(om), tables / "summary_oop",
                             "Out-of-period days: median CE improvement (%) of the trained per-stock "
                             "models over the 2025 train+val benchmark")
        if sk.exists():
            shutil.copy2(sk, tables / "oop_skipped.json")
            out.append(tables / "oop_skipped.json")
    if (tables / "tsfm_metrics.parquet").exists():
        tm, tq = pd.read_parquet(tables / "tsfm_metrics.parquet"), pd.read_parquet(tables / "tsfm_mcs.parquet")
        out += A.write_table(A.summary_tsfm(tm, tq), tables / "summary_tsfm",
                             "Foundation-model baselines on the TSFM origins: median CE improvement (%) "
                             "and share of stocks in the 99% MCS")
        out.append(A.fig_tsfm(tm, figs / "fig5_tsfm_vs_deeplob.png"))
    res = {"git": git_hash(), "n_stocks": int(by_stock["stock"].nunique()),
           "window": cfg.get("window"),
           "spearman_horizon_vs_updates_per_price_change": {"rho": rho[0], "p": rho[1], "n": rho[2]},
           "correlations": corr.replace({np.nan: None}).to_dict("records"),
           "predictability_horizon": dict(zip(by_stock["stock"], by_stock["predictability_horizon"])),
           "predictability_horizon_pooled": (
               {s: {"horizon": h, "role": r} for s, h, r in zip(by_stock["stock"], by_stock["predictability_horizon_pooled"],
                                                               by_stock["pooled_role"]) if pd.notna(h)}
               if "predictability_horizon_pooled" in by_stock else {}),
           "files": [str(p) for p in out]}
    write_json(res, tables / "analysis.json")
    out.append(tables / "analysis.json")
    for f in out:
        log(f"wrote {f}")
    exp = cfg["runtime"].get("export_root")
    if export and exp:
        for f in out + [tables / f"{p}{n}" for p in ("", "tsfm_", "oop_")
                        for n in ("metrics.csv", "mcs.csv", "evaluate.json")]:
            if f.exists():
                dest = export_dir(cfg) / f.parent.name / f.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dest)
        log(f"copied tables and figures to {export_dir(cfg)}")
    return {"by_stock": by_stock, "by_horizon": by_h, **res}
