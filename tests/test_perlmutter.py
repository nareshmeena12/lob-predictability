"""Perlmutter runtime resolution and GPU assignment in the launcher (no GPU needed)."""

import sys
from pathlib import PurePosixPath

import pytest

from lobpred.config import load_config
from lobpred.train import launch as L


def test_perlmutter_paths(monkeypatch):
    monkeypatch.setenv("PSCRATCH", "/pscratch/sd/n/nm")
    monkeypatch.setenv("HOME", "/global/homes/n/nm")
    cfg = load_config(runtime="perlmutter")
    assert PurePosixPath(cfg["paths"]["books"].as_posix()) == \
        PurePosixPath("/pscratch/sd/n/nm/lob-predictability/data/books")
    assert cfg["paths"]["runs"].as_posix() == "/pscratch/sd/n/nm/lob-predictability/results/full/runs"
    assert cfg["runtime"]["export_root"].as_posix() == "/global/homes/n/nm/lob-results"


def test_perlmutter_needs_pscratch(monkeypatch):
    monkeypatch.delenv("PSCRATCH", raising=False)
    with pytest.raises(KeyError, match="PSCRATCH"):
        load_config(runtime="perlmutter")


def test_other_runtimes_have_no_export():
    assert load_config(runtime="local")["runtime"]["export_root"] is None


def test_pick_gpu_round_robin_and_cap():
    gpus = ["0", "1", "2", "3"]
    load = {g: 0 for g in gpus}
    order = []
    for _ in range(8):
        g = L.pick_gpu(gpus, load, cap=2)
        load[g] += 1
        order.append(g)
    assert order == ["0", "1", "2", "3"] * 2
    assert L.pick_gpu(gpus, load, cap=2) is None
    load["2"] -= 1
    assert L.pick_gpu(gpus, load, cap=2) == "2"


def test_detect_gpus(monkeypatch):
    assert L.detect_gpus(None) == [] and L.detect_gpus("0") == []
    assert L.detect_gpus("4") == ["0", "1", "2", "3"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    assert L.detect_gpus("auto") == ["0", "1", "2", "3"]


def test_order_runs_largest_first():
    runs = [(s, r) for s in ["A", "B", "C"] for r in ["deepLOB", "deepOF"]]
    out = L.order_runs(runs, {"A": 10, "B": 30})
    assert [s for s, _ in out] == ["B", "B", "A", "A", "C", "C"]


def test_launch_assigns_gpus(tmp_path):
    """12 dummy runs on 4 fake GPUs x 2 jobs: never more than 2 per GPU, all GPUs used."""
    cfg = load_config(overrides={"paths.runs": str(tmp_path / "runs")})
    stocks = [f"S{i}" for i in range(4)]
    runs = [(s, r) for s in stocks for r in ["deepLOB", "deepOF", "deepVOL"]]
    # a finished run is skipped
    done = tmp_path / "runs" / "train" / "S0__deepLOB"
    done.mkdir(parents=True)
    (done / "done.json").write_text("{}", encoding="utf-8")

    code = ("import os, sys, time; time.sleep(0.3); "
            "print('GPU', os.environ['CUDA_VISIBLE_DEVICES'], 'THR', os.environ['OMP_NUM_THREADS'])")

    def cmd_fn(config_path, runtime, stock, rep, extra):
        return [sys.executable, "-c", code]

    recs = L.launch(cfg, "cfg.yaml", "local", runs, gpus=["0", "1", "2", "3"], jobs_per_gpu=2,
                    cpus=16, poll_s=0.05, log=lambda *_: None, cmd_fn=cmd_fn)
    assert len(recs) == 11 and all(r["rc"] == 0 for r in recs)
    assert ("S0", "deepLOB") not in [r["run"] for r in recs]
    assert {r["gpu"] for r in recs} == {"0", "1", "2", "3"}
    # concurrency per GPU never above 2
    for g in "0123":
        iv = sorted((r["start"], r["end"]) for r in recs if r["gpu"] == g)
        for i, (s, _) in enumerate(iv):
            assert sum(1 for s2, e2 in iv[:i] if e2 > s) < 2
    log = (tmp_path / "runs" / "train" / "S1__deepOF" / "stdout.log").read_text(encoding="utf-8")
    assert "THR 2" in log and "GPU " in log      # 16 cpus / 8 concurrent jobs
