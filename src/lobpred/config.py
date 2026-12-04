"""Config loading: YAML defaults + runtime profile (local|box|colab) + CLI overrides.

Paths in `paths:` are resolved to absolute `pathlib.Path`s so callers never
depend on the current working directory: data paths (raw, books, meta) go under
`data_root` (falls back to `root`); result paths under `results_root`.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

import yaml

RUNTIMES = ("local", "box", "colab")
DATA_KEYS = {"raw", "msgs", "books", "meta", "pilot"}
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


def _set_dotted(cfg: dict, key: str, value: Any) -> None:
    node = cfg
    *parents, last = key.split(".")
    for p in parents:
        node = node.setdefault(p, {})
    node[last] = value


def _resolve_root(value: str) -> Path:
    p = Path(value)
    # "/content/..." has no drive on Windows but is still meant as absolute (Colab/Linux).
    if p.is_absolute() or value.startswith("/"):
        return p
    return (REPO_ROOT / p).resolve()


def load_config(
    path: str | Path = DEFAULT_CONFIG,
    runtime: str = "local",
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load the YAML config for one runtime.

    `overrides` maps dotted keys (e.g. "train.max_epochs") to values and is applied
    before paths are resolved, so "paths.raw" can be overridden too.
    Returns a fresh dict (no shared state between calls) with `cfg["runtime"]` replaced
    by the selected profile and `cfg["paths"]` holding absolute Paths.
    """
    if runtime not in RUNTIMES:
        raise ValueError(f"runtime must be one of {RUNTIMES}, got {runtime!r}")
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)
    for k, v in (overrides or {}).items():
        _set_dotted(cfg, k, v)

    prof = dict(cfg["runtime"][runtime])
    root = _resolve_root(prof.get("root", "."))
    data_root = _resolve_root(prof.get("data_root", str(root)))
    results_root = _resolve_root(prof.get("results_root", str(root)))
    cfg["runtime"] = {"name": runtime, "root": root, "data_root": data_root,
                      "results_root": results_root}
    cfg["paths"] = {
        k: (data_root if k in DATA_KEYS else results_root) / v
        for k, v in cfg["paths"].items()
    }
    return cfg


def add_config_args(parser: argparse.ArgumentParser) -> None:
    """Standard flags every script accepts."""
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--runtime", choices=RUNTIMES, default="local")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override a config value, e.g. --set train.max_epochs=1 (YAML-parsed)")


def config_from_args(args: argparse.Namespace) -> dict[str, Any]:
    overrides = {}
    for item in args.set:
        key, sep, val = item.partition("=")
        if not sep:
            raise ValueError(f"--set expects KEY=VALUE, got {item!r}")
        overrides[key] = yaml.safe_load(val)
    return load_config(args.config, runtime=args.runtime, overrides=overrides)
