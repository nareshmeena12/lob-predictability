"""Config loading: YAML (with `extends:` inheritance) + runtime profile + CLI overrides.

Experiment files (`configs/full.yaml`, the default, and `configs/mini.yaml`) start with
`extends: default.yaml` and override only what differs. Dicts merge recursively; lists
and scalars replace.

Rolling windows (`windows:` in the experiment file or a `windows_file:`, `--window W2`): a
window replaces the train/val/test days and moves the per-run results (runs, tables, figures)
to `<plan results>/<window>/`. A window with `subdir: null` (W1 of the ITCH study) is the plan
itself. Phase 2 stages (pooled, TSFM, out-of-period) run only in windows with `phase2: true`
(default: only the subdir-null window); they are switched off in every other window.

Paths in `paths:` are resolved to absolute `pathlib.Path`s so callers never
depend on the current working directory: data paths (raw, books, meta) go under
`data_root` (falls back to `root`); result paths under `results_root`.
"""

from __future__ import annotations

import argparse
import copy
import os
import re
from pathlib import Path
from typing import Any

import yaml

RUNTIMES = ("local", "box", "colab", "perlmutter")
DATA_KEYS = {"raw", "msgs", "books", "meta", "pilot"}
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "full.yaml"


def _set_dotted(cfg: dict, key: str, value: Any) -> None:
    node = cfg
    *parents, last = key.split(".")
    for p in parents:
        node = node.setdefault(p, {})
    node[last] = value


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def read_yaml_tree(path: str | Path, _seen: tuple = ()) -> dict[str, Any]:
    """Read a config file, resolving `extends:` (relative to the file) recursively."""
    path = Path(path).resolve()
    if path in _seen:
        raise ValueError(f"config inheritance cycle: {[str(p) for p in _seen + (path,)]}")
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("extends", None)
    if parent:
        cfg = _merge(read_yaml_tree(path.parent / parent, _seen + (path,)), cfg)
    if not _seen:
        _load_windows_file(cfg)
    return cfg


def _load_windows_file(cfg: dict) -> None:
    """`windows_file:` (repo-relative YAML with `windows:`) fills `windows`; `data.days_window`
    names the window whose days become the plan's `data.days`."""
    f = cfg.get("windows_file")
    if f and (REPO_ROOT / f).exists():
        with open(REPO_ROOT / f, encoding="utf-8") as fh:
            cfg["windows"] = (yaml.safe_load(fh) or {}).get("windows") or {}
    dw = (cfg.get("data") or {}).get("days_window")
    if dw and dw in (cfg.get("windows") or {}):
        w = cfg["windows"][dw]
        cfg["data"]["days"] = {s: list(w[s]) for s in ("train", "val", "test")}


def _expand(value: str) -> str:
    """Expand ${VAR} / $VAR from the environment; fail loudly if a variable is unset."""
    missing = [m for m in re.findall(r"\$\{?(\w+)\}?", value) if m not in os.environ]
    if missing:
        raise KeyError(f"environment variable(s) {missing} needed by runtime path {value!r} are not set")
    return os.path.expandvars(value)


def _resolve_root(value: str) -> Path:
    value = _expand(str(value))
    p = Path(value)
    # "/content/..." has no drive on Windows but is still meant as absolute (Colab/Linux).
    if p.is_absolute() or value.startswith("/"):
        return p
    return (REPO_ROOT / p).resolve()


WINDOW_KEYS = ("runs", "tables", "figures")


def apply_window(cfg: dict[str, Any], name: str | None) -> dict[str, Any]:
    """Switch a loaded config (paths resolved) to rolling window `name` in place; returns it."""
    cfg.setdefault("window", None)
    cfg.setdefault("window_dir", None)
    if not name:
        return cfg
    if cfg.get("window"):
        raise ValueError(f"config already in window {cfg['window']!r}")
    wins = cfg.get("windows") or {}
    if name not in wins:
        raise KeyError(f"window {name!r} not in {sorted(wins)} ({cfg.get('config_file')})")
    w = wins[name]
    cfg["data"]["days"] = {s: list(w[s]) for s in ("train", "val", "test")}
    sub = w.get("subdir", name)
    cfg["window"], cfg["window_dir"] = name, sub
    if sub:
        for k in WINDOW_KEYS:
            p = Path(cfg["paths"][k])
            cfg["paths"][k] = p.parent / sub / p.name
    if not w.get("phase2", sub is None):
        for stage in ("pooled", "tsfm", "oop"):
            if isinstance(cfg.get(stage), dict):
                cfg[stage]["enabled"] = False
    return cfg


def load_config(
    path: str | Path = DEFAULT_CONFIG,
    runtime: str = "local",
    overrides: dict[str, Any] | None = None,
    window: str | None = None,
) -> dict[str, Any]:
    """Load the YAML config for one runtime.

    `overrides` maps dotted keys (e.g. "train.max_epochs") to values and is applied
    before paths are resolved, so "paths.raw" can be overridden too.
    Returns a fresh dict (no shared state between calls) with `cfg["runtime"]` replaced
    by the selected profile and `cfg["paths"]` holding absolute Paths.
    """
    if runtime not in RUNTIMES:
        raise ValueError(f"runtime must be one of {RUNTIMES}, got {runtime!r}")
    cfg = read_yaml_tree(path)
    cfg["config_file"] = str(Path(path).resolve())
    for k, v in (overrides or {}).items():
        _set_dotted(cfg, k, v)

    prof = dict(cfg["runtime"][runtime])
    root_s = prof.get("root", ".")       # resolve the raw strings: str(Path) of "/x" is "\x" on Windows
    root = _resolve_root(root_s)
    data_root = _resolve_root(prof.get("data_root", root_s))
    results_root = _resolve_root(prof.get("results_root", root_s))
    export_root = _resolve_root(prof["export_root"]) if prof.get("export_root") else None
    cfg["runtime"] = {"name": runtime, "root": root, "data_root": data_root,
                      "results_root": results_root, "export_root": export_root}
    cfg["paths"] = {
        k: (data_root if k in DATA_KEYS else results_root) / v
        for k, v in cfg["paths"].items()
    }
    return apply_window(cfg, window)


def add_config_args(parser: argparse.ArgumentParser) -> None:
    """Standard flags every script accepts."""
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--runtime", choices=RUNTIMES, default="local")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override a config value, e.g. --set train.max_epochs=1 (YAML-parsed)")
    parser.add_argument("--window", default=None,
                        help="rolling window from `windows:` (e.g. W2): its days, results in <plan>/<window>/")


def config_from_args(args: argparse.Namespace) -> dict[str, Any]:
    overrides = {}
    for item in args.set:
        key, sep, val = item.partition("=")
        if not sep:
            raise ValueError(f"--set expects KEY=VALUE, got {item!r}")
        overrides[key] = yaml.safe_load(val)
    return load_config(args.config, runtime=args.runtime, overrides=overrides,
                       window=getattr(args, "window", None))
