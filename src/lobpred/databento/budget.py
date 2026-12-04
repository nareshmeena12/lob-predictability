"""B8: GPU-hour estimate of the Databento study from the measured events/day.

Training samples per run = training-day events / train_downsample (+ validation events /
val_downsample for the per-epoch validation pass), times the expected number of epochs, at
the per-run throughput measured in the ITCH W1 runs (done.json: samples_per_s_median, epochs;
measured with several runs sharing a GPU, so GPU time = run time / runs per GPU). Test
inference uses the measured events/s. Pooled ~ the per-stock deepOF cost of the last window;
TSFM = forecasts / measured forecasts/s.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULTS = {"samples_per_s": 1500.0, "epochs": 15.0, "predict_events_per_s": 20000.0, "forecasts_per_s": 20.0}


def measured(itch_runs: Path) -> dict:
    """Median throughput / epochs of the ITCH study's finished runs (defaults if none)."""
    out = dict(DEFAULTS)
    done = [json.loads(p.read_text()) for p in Path(itch_runs).glob("train/*/done.json")]
    if done:
        for k in ("samples_per_s_median", "predict_events_per_s"):
            v = [d[k] for d in done if d.get(k)]
            if v:
                out[k.replace("_median", "")] = float(np.median(v))
        ep = [d["epochs"] for d in done if d.get("epochs")]
        if ep:
            out["epochs"] = float(np.median(ep))
    ts = [json.loads(p.read_text()) for p in Path(itch_runs).glob("tsfm/*/done.json")]
    fps = [d["forecasts_per_s"] for d in ts if d.get("forecasts_per_s")]
    if fps:
        out["forecasts_per_s"] = float(np.median(fps))
    out["source"] = f"{len(done)} ITCH runs" if done else "defaults (no ITCH runs found)"
    return out


def estimate(stats: pd.DataFrame, windows: dict, n_reps: int, train_ds: int, val_ds: int,
             m: dict, jobs_per_gpu: int = 3, n_tsfm_variants: int = 2, n_origins: int = 2000) -> pd.DataFrame:
    ev = stats.groupby(["symbol", "day"])["n_events"].sum()
    rows = []
    for w, spec in windows.items():
        for s in stats["symbol"].unique():
            e = {k: float(ev.reindex([(s, d) for d in spec[k]]).fillna(0).sum()) for k in ("train", "val", "test")}
            per_epoch = e["train"] / train_ds + e["val"] / val_ds
            run_h = (per_epoch * m["epochs"] / m["samples_per_s"] + e["test"] / m["predict_events_per_s"]) / 3600
            rows.append({"window": w, "symbol": s, "train_events": e["train"], "run_hours": run_h,
                         "gpu_hours": n_reps * run_h / jobs_per_gpu})
    df = pd.DataFrame(rows)
    last = list(windows)[-1]
    lw = df[df["window"] == last]
    extra = pd.DataFrame([
        {"window": last, "symbol": "pooled", "run_hours": lw["run_hours"].sum(), "gpu_hours": lw["run_hours"].sum()},
        {"window": last, "symbol": "tsfm", "run_hours": stats["symbol"].nunique() * n_tsfm_variants * 2 * n_origins
         / m["forecasts_per_s"] / 3600}])
    extra.loc[1, "gpu_hours"] = extra.loc[1, "run_hours"]
    return pd.concat([df, extra], ignore_index=True)
