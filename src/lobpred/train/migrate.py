"""deepLOB input v2 migration: existing absolute-price deepLOB runs become deepLOB_abs.

A `<runs>/{train,oop}/<STOCK>__deepLOB` directory is an old (v1, absolute prices) run if
its run.json / done.json has no `input_version` "v2_mid_relative_ticks". Such a directory is
renamed to `<STOCK>__deepLOB_abs`, so the v2 run starts from scratch (it never resumes from a
v1 checkpoint) and the old predictions stay available for the comparison column.
Idempotent: v2 runs and directories without any training state are left alone; an existing
`deepLOB_abs` target is never overwritten.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from .loop import INPUT_VERSION

V2 = INPUT_VERSION["deepLOB"]


def run_input_version(d: Path) -> str | None:
    for name in ("done.json", "run.json"):
        f = d / name
        if f.exists():
            try:
                v = json.loads(f.read_text(encoding="utf-8")).get("input_version")
            except (json.JSONDecodeError, OSError):
                continue
            if v:
                return v
    return None


def has_state(d: Path) -> bool:
    return any((d / f).exists() for f in ("done.json", "last.pt", "best.pt", "preds_test.npz"))


def migrate_deeplob_abs(runs_root: Path, dry_run: bool = False,
                        log: Callable[[str], None] = print) -> list[tuple[Path, Path]]:
    moved = []
    for kind in ("train", "oop"):
        for d in sorted((Path(runs_root) / kind).glob("*__deepLOB")):
            if not d.is_dir() or run_input_version(d) == V2:
                continue
            if not has_state(d):
                continue
            if (d / "run.lock").exists():
                log(f"[skip] {d}: run.lock present (a job may be training it)")
                continue
            dest = d.with_name(d.name + "_abs")
            if dest.exists():
                log(f"[skip] {d}: {dest.name} already exists; move one of them by hand")
                continue
            log(f"{'[dry] ' if dry_run else ''}{d} -> {dest.name}")
            if not dry_run:
                d.rename(dest)
            moved.append((d, dest))
    return moved
