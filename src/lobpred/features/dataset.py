"""One stock x representation as device-resident tensors (SPEC §4-5, §7).

All days of the stock are preprocessed, featurised and concatenated into one tensor
`x` (rows = events). A sample is the window of T events ending at row t; windows
never cross days because a window end t (local to its day) must satisfy t >= T, so
rows t-T+1 .. t all lie in the same day and row t-T+1 >= 1 has a previous state
(order flow). Labels never look past the day: horizons whose smoothing window
leaves the day are -1 and ignored. A window end is a sample if its h = 10 label is
valid. Training/validation samples are every 10th window end; test uses all.

Leakage guards: gamma, z-score statistics and class weights use training days only.
Stock-days flagged `halted` in meta/validation.parquet are dropped.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl
import torch

from ..build import session_window
from .inputs import (book_arrays, lob_features, lob_price_columns, mid_price, of_features, preprocess_book,
                     vol_features)
from .labels import class_counts, class_frequencies, class_weights, classify, gamma_from_returns, smoothed_returns
from .normalize import apply_zscore, fit_zscore

REPS = ("deepLOB", "deepOF", "deepVOL", "deepLOB_abs")
SPLITS = ("train", "val", "test")


@dataclass
class Split:
    ends: torch.Tensor          # global row index of each window end (device)
    day: np.ndarray             # day of each sample
    row: np.ndarray             # row of the window end within its preprocessed day
    ts_ns: np.ndarray           # timestamp of the window end


@dataclass
class StockData:
    stock: str
    rep: str
    x: torch.Tensor                     # (n_rows, *feat_shape), normalised (VOL: raw)
    y: torch.Tensor                     # (n_rows, H) int64 labels, -1 = ignore
    splits: dict[str, Split]
    days: dict[str, list[str]]
    gamma: np.ndarray                   # (H,)
    class_weights: np.ndarray           # (H, 3) from training samples
    class_freq: dict[str, np.ndarray]   # split -> (H, 3), over the (downsampled) split windows
    class_count: dict[str, np.ndarray] | None = None   # split -> (H, 3) counts over ALL labelled events
    norm: dict = field(default_factory=dict)
    rows_per_day: dict = field(default_factory=dict)
    dropped_days: list = field(default_factory=list)

    @property
    def feat_shape(self) -> tuple[int, ...]:
        return tuple(self.x.shape[1:])


def halted_days(meta_dir: Path, stock: str) -> list[str]:
    f = Path(meta_dir) / "validation.parquet"
    if not f.exists():
        return []
    v = pl.read_parquet(f)
    if "halted" not in v.columns:
        return []
    return v.filter((pl.col("symbol") == stock) & pl.col("halted"))["day"].to_list()


def load_day(books_dir: Path, stock: str, day: str, session: tuple[int, int], levels: int,
             max_rows: int | None = None) -> dict[str, np.ndarray]:
    df = pl.read_parquet(Path(books_dir) / stock / f"{day}.parquet")
    book = preprocess_book(book_arrays(df, levels), session)
    if max_rows is not None:
        book = {k: v[:max_rows] for k, v in book.items()}
    return book


def featurise(book: dict[str, np.ndarray], rep: str, vol_w: int) -> torch.Tensor:
    if rep == "deepLOB":
        return lob_features(book, relative=True)
    if rep == "deepLOB_abs":
        return lob_features(book, relative=False)
    if rep == "deepOF":
        return of_features(book)
    if rep == "deepVOL":
        return vol_features(book, vol_w)
    raise ValueError(f"unknown representation {rep!r}")


def build_stock_data(cfg: dict, stock: str, rep: str, books_dir: Path, meta_dir: Path | None = None,
                     device: str | torch.device = "cpu", max_rows_per_day: int | None = None,
                     drop_days: list[str] = ()) -> StockData:
    H = cfg["labels"]["horizons"]
    k = cfg["labels"]["smoothing_k"]
    T = cfg["inputs"]["lookback"]
    L = cfg["data"]["levels"]
    ds = {"train": cfg["train"]["train_downsample"], "val": cfg["train"]["val_downsample"],
          "test": 1}
    dropped = sorted(set(drop_days) | set(halted_days(meta_dir, stock) if meta_dir else []))
    days = {s: [d for d in cfg["data"]["days"][s] if d not in dropped] for s in SPLITS}
    for s in ("train", "test"):
        if not days[s]:
            raise ValueError(f"{stock}: no {s} days left after dropping {dropped}")

    per_day = []                                   # (split, day, feat, r)
    for s in SPLITS:
        for d in days[s]:
            book = load_day(books_dir, stock, d, session_window(cfg, d), L, max_rows_per_day)
            r = smoothed_returns(mid_price(book), H, k)
            per_day.append((s, d, featurise(book, rep, cfg["inputs"]["vol_window_ticks"]), r,
                            book["ts_ns"]))

    # ---- statistics from training days only
    gamma = gamma_from_returns(np.concatenate([r for s, _, _, r, _ in per_day if s == "train"]))
    norm = {}
    if rep in ("deepLOB", "deepOF", "deepLOB_abs"):
        skip = 1 if rep == "deepOF" else 0         # OF row 0 has no previous state
        mean, std = fit_zscore(torch.cat([f[skip:] for s, _, f, _, _ in per_day if s == "train"]))
        if rep == "deepLOB":                       # v2: prices stay in ticks from the mid, sizes z-scored
            price = lob_price_columns(mean.numel())
            mean[price], std[price] = 0.0, 1.0
        norm = {"mean": mean, "std": std}

    xs, ys, splits_raw, rows_per_day = [], [], {s: [] for s in SPLITS}, {}
    offset = 0
    counts = {s: np.zeros((len(H), 3), np.int64) for s in SPLITS}
    for s, d, f, r, ts in per_day:
        n = f.shape[0]
        y = classify(r, gamma)
        counts[s] += class_counts(y)    # every labelled event of the day (benchmark, App. A.4.2)
        local = np.arange(T, n)
        local = local[y[local, 0] >= 0][:: ds[s]]
        splits_raw[s].append((local + offset, np.full(local.size, d), local, ts[local]))
        xs.append(apply_zscore(f, norm["mean"], norm["std"]) if norm else f)
        ys.append(torch.as_tensor(y, dtype=torch.int64))
        rows_per_day[d] = n
        offset += n

    x = torch.cat(xs).to(device)
    y_all = torch.cat(ys)
    splits = {}
    for s in SPLITS:
        parts = splits_raw[s]
        if parts:
            ends, day, row, ts = (np.concatenate(z) for z in zip(*parts))
        else:
            ends, day, row, ts = (np.empty(0, np.int64), np.empty(0, str),
                                  np.empty(0, np.int64), np.empty(0, np.int64))
        splits[s] = Split(torch.as_tensor(ends, dtype=torch.int64, device=device), day, row, ts)
    ytr = y_all[splits["train"].ends.cpu()].numpy()
    freq = {s: class_frequencies(y_all[splits[s].ends.cpu()].numpy()) if len(splits[s].day)
            else np.full((len(H), 3), np.nan) for s in SPLITS}
    return StockData(stock=stock, rep=rep, x=x, y=y_all.to(device), splits=splits, days=days,
                     gamma=gamma, class_weights=class_weights(ytr), class_freq=freq, class_count=counts,
                     norm=norm, rows_per_day=rows_per_day, dropped_days=dropped)
