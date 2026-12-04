"""Shared constants and helpers: dataset, months, raw-file layout, API client."""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

DATASET = "XNAS.ITCH"
SCHEMA = "mbp-10"
FIRST_DAY = "2025-11-03"
LAST_DAY_EXCL = "2026-05-01"
MONTHS = ("2025-11", "2025-12", "2026-01", "2026-02", "2026-03", "2026-04")


def month_range(month: str) -> tuple[str, str]:
    """[start, end) of a month, clipped to [FIRST_DAY, LAST_DAY_EXCL): '2025-11' -> ('2025-11-03', '2025-12-01')."""
    y, m = map(int, month.split("-"))
    start = date(y, m, 1).isoformat()
    end = date(y + (m == 12), m % 12 + 1, 1).isoformat()
    return max(start, FIRST_DAY), min(end, LAST_DAY_EXCL)


def raw_file(raw_dir: Path, symbol: str, month: str) -> Path:
    return Path(raw_dir) / symbol / f"{month}.dbn.zst"


def tmp_marker(path: Path) -> Path:
    """Written before a download, removed after it: a leftover marker means a partial file."""
    return path.with_name(path.name + ".tmp")


def client():
    """databento.Historical with the key from DATABENTO_API_KEY only (never from a file)."""
    key = os.environ.get("DATABENTO_API_KEY")
    if not key:
        raise RuntimeError("set DATABENTO_API_KEY in the environment (never commit it)")
    import databento as db
    return db.Historical(key)
