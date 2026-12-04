"""Preflight: every pipeline stage once on one stock with real books, small settings.

Stages (each timed, PASS/FAIL, peak GPU memory):
  train_<rep>   per-stock training, `max_epochs` epochs, test predictions (samples/s)
  pooled        pooled model on the stock -> predictions; zero-shot / fine-tune code paths
                exercised on the same stock (a code check, not a result)
  tsfm_<model>  each configured foundation model on `n_origins` test origins
  evaluate      metrics + MCS (main and TSFM)
  analyse       tables and figures
Everything is written under `out_dir` (default results/<plan>/preflight), never into the
real runs. A failing stage does not stop the later ones (dependent stages then fail too).
"""

from __future__ import annotations

import copy
import time
import traceback
from pathlib import Path
from typing import Callable

import torch

from .runlog import git_hash, write_json


def _gpu_reset(dev: str) -> None:
    if dev.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def _gpu_peak_mb(dev: str) -> float | None:
    if dev.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() / 2**20
    return None


def preflight_cfg(cfg: dict, out_dir: Path) -> dict:
    c = copy.deepcopy(cfg)
    c["paths"]["runs"] = out_dir / "runs"
    c["paths"]["tables"] = out_dir / "tables"
    c["paths"]["figures"] = out_dir / "figures"
    c["runtime"]["export_root"] = None
    return c


def run_preflight(cfg: dict, stock: str, out_dir: Path, *, device: str | None = None,
                  max_epochs: int = 1, max_batches: int | None = None, n_origins: int = 100,
                  max_rows_per_day: int | None = None, mcs_reps: int = 100,
                  stages: tuple[str, ...] = ("train", "pooled", "tsfm", "evaluate", "analyse"),
                  forecasters_fn: Callable | None = None,
                  log: Callable[[str], None] = print) -> list[dict]:
    from .eval.pipeline import analyse, evaluate
    from .train.loop import train_run
    from .train.pooled import (MODEL_POOLED, MODEL_ZEROSHOT, finetune_stock, predict_pooled,
                               train_pooled)
    from .tsfm.run import build_forecasters, tsfm_stock

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    c = preflight_cfg(cfg, Path(out_dir))
    rows: list[dict] = []
    tiny = dict(device=dev, max_rows_per_day=max_rows_per_day)

    def stage(name: str, fn: Callable[[], dict | None]) -> None:
        _gpu_reset(dev)
        t0 = time.time()
        row = {"stage": name, "status": "PASS", "seconds": None, "samples_per_s": None,
               "peak_gpu_mb": None, "note": ""}
        try:
            extra = fn() or {}
            row.update(extra)
        except Exception as e:                       # report and continue
            row["status"] = "FAIL"
            row["note"] = f"{type(e).__name__}: {e}"[:300]
            log(traceback.format_exc())
        row["seconds"] = round(time.time() - t0, 1)
        row["peak_gpu_mb"] = _gpu_peak_mb(dev)
        rows.append(row)
        log(f"[{row['status']}] {name} in {row['seconds']}s {row['note']}")

    if "train" in stages:
        for rep in cfg["inputs"]["representations"]:
            def tr(rep=rep):
                s = train_run(c, stock, rep, max_epochs=max_epochs, max_batches_per_epoch=max_batches,
                              log=log, **tiny)
                if not s.get("epochs"):
                    raise RuntimeError("no epoch finished")
                return {"samples_per_s": s.get("samples_per_s_median"),
                        "note": f"test CE mean {float(sum(s['test_ce_per_horizon'][:5]) / 5):.4f} (h<=50), "
                                f"predict {s.get('predict_events_per_s', 0):,.0f} ev/s"}
            stage(f"train_{rep}", tr)

    if "pooled" in stages:
        def pooled():
            pc = copy.deepcopy(c)
            pc["pooled"]["finetune_epochs"] = max_epochs
            s = train_pooled(pc, stocks=[stock], max_epochs=max_epochs,
                             max_batches_per_epoch=max_batches, log=log, **tiny)
            predict_pooled(pc, [stock], MODEL_POOLED, log=log, **tiny)
            predict_pooled(pc, [stock], MODEL_ZEROSHOT, log=log, **tiny)     # code path only
            finetune_stock(pc, stock, max_batches_per_epoch=max_batches, log=log, **tiny)
            return {"samples_per_s": s.get("samples_per_s_median"),
                    "note": f"rep {pc['pooled']['rep']}; zero-shot/fine-tune on the same stock (code check)"}
        stage("pooled", pooled)

    if "tsfm" in stages:
        fcs: list = []

        def load():
            fcs.extend((forecasters_fn or build_forecasters)(c, dev, log))
            return {"note": ", ".join(f.name for f in fcs) or "no forecasters configured"}
        stage("tsfm_load", load)
        for f in fcs:
            def run(f=f):
                t0 = time.time()
                out = tsfm_stock(c, stock, f, n_origins=n_origins, force=True, log=log)
                if out is None:
                    raise RuntimeError("no predictions (reference run missing?)")
                return {"samples_per_s": n_origins / max(time.time() - t0, 1e-9),
                        "note": "forecasts/s"}
            stage(f"tsfm_{f.name}", run)

    if "evaluate" in stages:
        def ev():
            m = evaluate(c, reps=mcs_reps, force=True, log=log)
            t = evaluate(c, reps=mcs_reps, force=True, kind="tsfm", log=log)
            return {"note": f"{len(m['metrics'])} metric rows, models {sorted(set(m['metrics']['model']))}"
                            + (f"; tsfm {sorted(set(t['metrics']['model']))}" if t else "")}
        stage("evaluate", ev)

    if "analyse" in stages:
        def an():
            res = analyse(c, export=False, log=log)
            figs = [f for f in res["files"] if f.endswith(".png")]
            if not figs:
                raise RuntimeError("no figures written")
            return {"note": f"{len(figs)} figures"}
        stage("analyse", an)

    write_json({"stock": stock, "device": dev, "git": git_hash(), "stages": rows,
                "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name() if dev.startswith("cuda") and torch.cuda.is_available() else None},
               Path(out_dir) / "preflight.json")
    return rows


def format_table(rows: list[dict]) -> str:
    head = f"{'stage':<26}{'status':<8}{'seconds':>9}{'samples/s':>12}{'peak GPU MB':>13}  note"
    lines = [head, "-" * len(head)]
    for r in rows:
        sps = f"{r['samples_per_s']:,.0f}" if r.get("samples_per_s") else "-"
        mem = f"{r['peak_gpu_mb']:,.0f}" if r.get("peak_gpu_mb") is not None else "-"
        lines.append(f"{r['stage']:<26}{r['status']:<8}{r['seconds']:>9}{sps:>12}{mem:>13}  {r['note']}")
    n_fail = sum(r["status"] == "FAIL" for r in rows)
    lines.append(f"\n{'PASS' if not n_fail else 'FAIL'}: {len(rows) - n_fail}/{len(rows)} stages passed")
    return "\n".join(lines)
