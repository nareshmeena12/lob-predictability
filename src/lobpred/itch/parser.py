"""ITCH 5.0 decoding (A F E C X D U R S H P) and pass 1: split messages by stock.

Pass 1 streams one day, keeps a global order map ref -> (locate, side, price,
shares) across *all* stocks (E/C/X/D/U carry no side/price), and writes resolved
messages for the selected locates. The map is an open-addressing hash table in
numba (linear probing, backward-shift deletion): ~400 M messages/day rule out a
typed Dict.

Output columns per kept message (`COLS`):
  ts_ns, locate, type (ASCII code), ref, new_ref, side (+1 bid / -1 ask),
  shares   A/F/U: displayed shares added; E/C/X: shares removed; D: remaining removed;
           P: trade size
  price    order price (U: new price), x10 000
  old_price, old_shares   U only: the replaced order
  xprice   C: execution price; P: trade price
  flag     C: printable (Y/N); S: event code; H: trading state
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

from .reader import ItchReader, u16, u32, u48, u64

COLS = ("ts_ns", "locate", "type", "ref", "new_ref", "side", "shares", "price",
        "old_price", "old_shares", "xprice", "flag")
C = {c: i for i, c in enumerate(COLS)}
DTYPES = {"ts_ns": np.int64, "locate": np.uint16, "type": np.uint8, "ref": np.int64,
          "new_ref": np.int64, "side": np.int8, "shares": np.int64, "price": np.int64,
          "old_price": np.int64, "old_shares": np.int64, "xprice": np.int64, "flag": np.uint8}
DIR_COLS = ("locate", "symbol", "market_category", "issue_classification", "etp_flag",
            "round_lot")
# per-locate order bookkeeping (lstat rows)
ADDS, REMOVED, UNKNOWN_REF, BAD_EXEC, BAD_CANCEL = range(5)
LSTAT_NAMES = ("adds", "removed", "unknown_ref", "bad_exec", "bad_cancel")
GOLDEN = np.uint64(0x9E3779B97F4A7C15)


# ---------------------------------------------------------------- order map
# One slot = one row of an int64 [capacity, 4] table (key, locate<<8 | side+1, price,
# shares): a lookup touches one cache line instead of five separate arrays.
KEY, LS, PRICE, SHARES = range(4)


@njit(cache=True, inline="always")
def _home(key, shift):
    return np.int64((np.uint64(key) * GOLDEN) >> np.uint64(shift))


@njit(cache=True, inline="always")
def t_find(tab, shift, key):
    mask = tab.shape[0] - 1
    i = _home(key, shift)
    while True:
        k = tab[i, KEY]
        if k == key:
            return i
        if k == 0:
            return -1
        i = (i + 1) & mask


@njit(cache=True, inline="always")
def t_insert(tab, shift, key, loc, side, price, shares):
    mask = tab.shape[0] - 1
    i = _home(key, shift)
    while tab[i, KEY] != 0 and tab[i, KEY] != key:
        i = (i + 1) & mask
    tab[i, KEY] = key
    tab[i, LS] = (loc << 8) | (side + 1)
    tab[i, PRICE] = price
    tab[i, SHARES] = shares


@njit(cache=True, inline="always")
def t_side(tab, i):
    return (tab[i, LS] & 0xFF) - 1


@njit(cache=True, inline="always")
def t_loc(tab, i):
    return tab[i, LS] >> 8


@njit(cache=True)
def t_delete(tab, shift, i):
    """Remove slot i with backward-shift deletion (keeps probe chains intact)."""
    mask = tab.shape[0] - 1
    j = i
    while True:
        j = (j + 1) & mask
        if tab[j, KEY] == 0:
            break
        h = _home(tab[j, KEY], shift)
        # move j into the hole i if j's home is not cyclically in (i, j]
        if (i <= j and (h <= i or h > j)) or (i > j and (h <= i and h > j)):
            for c in range(4):
                tab[i, c] = tab[j, c]
            i = j
    tab[i, KEY] = 0


@njit(cache=True)
def _rehash(old, new, shift):
    for i in range(old.shape[0]):
        if old[i, KEY] != 0:
            t_insert(new, shift, old[i, KEY], old[i, LS] >> 8, (old[i, LS] & 0xFF) - 1,
                     old[i, PRICE], old[i, SHARES])


@njit(cache=True)
def _live_by_locate(tab, out):
    for i in range(tab.shape[0]):
        if tab[i, KEY] != 0:
            out[tab[i, LS] >> 8] += 1


class OrderMap:
    """Numba-backed hash table; keys are ref + 1 so that 0 marks an empty slot."""

    def __init__(self, capacity_log2: int = 22):
        self._alloc(capacity_log2)
        self.count = 0

    def _alloc(self, b: int):
        self.bits = b
        self.shift = 64 - b
        self.tab = np.zeros((1 << b, 4), np.int64)

    def reserve(self, extra: int, max_load: float = 0.6):
        """Grow so that `extra` more inserts keep the load below `max_load`."""
        b = self.bits
        while self.count + extra > max_load * (1 << b):
            b += 1
        if b != self.bits:
            old = self.tab
            self._alloc(b)
            _rehash(old, self.tab, self.shift)

    def live_by_locate(self) -> np.ndarray:
        out = np.zeros(65536, np.int64)
        _live_by_locate(self.tab, out)
        return out


# ---------------------------------------------------------------- decoding
@njit(cache=True, nogil=True)
def parse_chunk(buf, max_msgs, tab, shift, count,
                keep, want, lstat, tcount, lcount, out, dirs):
    """Decode complete messages in `buf`; returns (n_out, n_dir, n_msgs).

    count: int64[1] live orders in the map (updated in place).
    keep: bool[65536] locates to output (R messages for symbols in `want` set it).
    lcount: book-changing messages per locate (activity ranking).
    """
    n = buf.size
    pos = 0
    k = 0
    nd = 0
    nm = 0
    while pos + 2 <= n and nm < max_msgs:
        ln = u16(buf, pos)
        m = pos + 2
        if m + ln > n:
            break
        pos = m + ln
        nm += 1
        t = buf[m]
        loc = u16(buf, m + 1)
        ts = u48(buf, m + 5)
        tcount[t] += 1
        if t == 65 or t == 70:  # A, F
            ref = u64(buf, m + 11)
            side = 1 if buf[m + 19] == 66 else -1
            sh = u32(buf, m + 20)
            px = u32(buf, m + 32)
            t_insert(tab, shift, ref + 1, loc, side, px, sh)
            count[0] += 1
            lstat[ADDS, loc] += 1
            lcount[loc] += 1
            if keep[loc]:
                out[k, 0] = ts; out[k, 1] = loc; out[k, 2] = t; out[k, 3] = ref
                out[k, 4] = 0; out[k, 5] = side; out[k, 6] = sh; out[k, 7] = px
                out[k, 8] = 0; out[k, 9] = 0; out[k, 10] = 0; out[k, 11] = 0
                k += 1
        elif t == 69 or t == 67 or t == 88 or t == 68:  # E, C, X, D
            ref = u64(buf, m + 11)
            lcount[loc] += 1
            i = t_find(tab, shift, ref + 1)
            if i < 0:
                lstat[UNKNOWN_REF, loc] += 1
                continue
            side = t_side(tab, i)
            px = tab[i, PRICE]
            rem = tab[i, SHARES]
            if t == 68:
                sh = rem
            else:
                sh = u32(buf, m + 19)
                if sh > rem:
                    lstat[BAD_CANCEL if t == 88 else BAD_EXEC, loc] += 1
                    sh = rem
            rem -= sh
            if rem == 0:
                t_delete(tab, shift, i)
                count[0] -= 1
                lstat[REMOVED, loc] += 1
            else:
                tab[i, SHARES] = rem
            if keep[loc]:
                xpx = 0
                flag = 0
                if t == 67:
                    flag = buf[m + 31]
                    xpx = u32(buf, m + 32)
                out[k, 0] = ts; out[k, 1] = loc; out[k, 2] = t; out[k, 3] = ref
                out[k, 4] = 0; out[k, 5] = side; out[k, 6] = sh; out[k, 7] = px
                out[k, 8] = 0; out[k, 9] = 0; out[k, 10] = xpx; out[k, 11] = flag
                k += 1
        elif t == 85:  # U
            ref = u64(buf, m + 11)
            nref = u64(buf, m + 19)
            sh = u32(buf, m + 27)
            px = u32(buf, m + 31)
            lcount[loc] += 1
            i = t_find(tab, shift, ref + 1)
            if i < 0:
                lstat[UNKNOWN_REF, loc] += 1
                continue
            side = t_side(tab, i)
            opx = tab[i, PRICE]
            osh = tab[i, SHARES]
            t_delete(tab, shift, i)
            lstat[REMOVED, loc] += 1
            t_insert(tab, shift, nref + 1, loc, side, px, sh)
            lstat[ADDS, loc] += 1
            if keep[loc]:
                out[k, 0] = ts; out[k, 1] = loc; out[k, 2] = t; out[k, 3] = ref
                out[k, 4] = nref; out[k, 5] = side; out[k, 6] = sh; out[k, 7] = px
                out[k, 8] = opx; out[k, 9] = osh; out[k, 10] = 0; out[k, 11] = 0
                k += 1
        elif t == 82:  # R stock directory
            stock = u64(buf, m + 11)
            dirs[nd, 0] = loc; dirs[nd, 1] = stock; dirs[nd, 2] = buf[m + 19]
            dirs[nd, 3] = buf[m + 26]; dirs[nd, 4] = buf[m + 33]; dirs[nd, 5] = u32(buf, m + 21)
            nd += 1
            for j in range(want.size):
                if want[j] == stock:
                    keep[loc] = True
        elif t == 83 or ((t == 72 or t == 80) and keep[loc]):  # S always; H, P if kept
            out[k, 0] = ts; out[k, 1] = loc; out[k, 2] = t; out[k, 3] = 0
            out[k, 4] = 0; out[k, 5] = 0; out[k, 6] = 0; out[k, 7] = 0
            out[k, 8] = 0; out[k, 9] = 0; out[k, 10] = 0; out[k, 11] = 0
            if t == 83:
                out[k, 11] = buf[m + 11]
            elif t == 72:
                out[k, 11] = buf[m + 19]
            else:
                out[k, 3] = u64(buf, m + 11)
                out[k, 5] = 1 if buf[m + 19] == 66 else -1
                out[k, 6] = u32(buf, m + 20)
                out[k, 10] = u32(buf, m + 32)
            k += 1
    return k, nd, nm


# ---------------------------------------------------------------- pass 1
def encode_symbol(sym: str) -> int:
    return int.from_bytes(sym.ljust(8).encode("ascii"), "big", signed=True)


def decode_symbol(code: int) -> str:
    return int(code).to_bytes(8, "big", signed=True).decode("ascii").strip()


@dataclass
class Pass1Result:
    directory: pl.DataFrame                       # one row per R message
    msgs: dict[str, dict[str, np.ndarray]]        # symbol -> columns (book msgs, P, H)
    system: dict[str, np.ndarray]                 # S messages (ts_ns, flag)
    order_checks: dict[str, dict[str, int]]       # symbol -> adds/removed/... + live
    locate_counts: np.ndarray                     # book-changing msgs per locate
    type_counts: dict[str, int]
    n_messages: int
    seconds: float
    truncated: bool
    extra: dict = field(default_factory=dict)


def run_pass1(path: str | Path, symbols: list[str] | None = None,
              limit_messages: int | None = None, capacity_log2: int = 22,
              chunk_bytes: int = 16 << 20) -> Pass1Result:
    """Stream one ITCH day; keep resolved messages for `symbols` (None: only count)."""
    t0 = time.time()
    om = OrderMap(capacity_log2)
    count = np.zeros(1, np.int64)
    keep = np.zeros(65536, np.bool_)
    want = np.array([encode_symbol(s) for s in (symbols or [])], np.int64)
    lstat = np.zeros((5, 65536), np.int64)
    tcount = np.zeros(256, np.int64)
    lcount = np.zeros(65536, np.int64)
    outs, dirs_all = [], []
    out = np.empty((0, len(COLS)), np.int64)
    budget = limit_messages if limit_messages is not None else np.iinfo(np.int64).max
    n_msgs = 0
    reader = ItchReader(path, chunk_bytes=chunk_bytes, prefetch=True)
    for buf in reader:
        if budget - n_msgs <= 0:
            break
        rows = buf.size // 14 + 1                 # S (12 B + 2) is the shortest message
        if out.shape[0] < rows:
            out = np.empty((rows, len(COLS)), np.int64)
        dirs = np.empty((buf.size // 41 + 1, len(DIR_COLS)), np.int64)
        om.count = int(count[0])
        om.reserve(buf.size // 38)                # A is the shortest add (36 B + 2)
        k, nd, nm = parse_chunk(buf, budget - n_msgs, om.tab, om.shift, count, keep, want, lstat, tcount,
                                lcount, out, dirs)
        n_msgs += nm
        if k:
            outs.append(out[:k].copy())
        if nd:
            dirs_all.append(dirs[:nd].copy())
    om.count = int(count[0])

    d = np.concatenate(dirs_all) if dirs_all else np.empty((0, len(DIR_COLS)), np.int64)
    directory = pl.DataFrame({
        "locate": d[:, 0].astype(np.uint16),
        "symbol": [decode_symbol(x) for x in d[:, 1]],
        "market_category": [chr(x) for x in d[:, 2]],
        "issue_classification": [chr(x) for x in d[:, 3]],
        "etp_flag": [chr(x) for x in d[:, 4]],
        "round_lot": d[:, 5],
    })
    allm = np.concatenate(outs) if outs else np.empty((0, len(COLS)), np.int64)
    loc_sym = dict(zip(directory["locate"].to_list(), directory["symbol"].to_list()))

    sysmask = allm[:, C["type"]] == ord("S")
    system = {"ts_ns": allm[sysmask, 0].copy(), "flag": allm[sysmask, 11].astype(np.uint8)}
    rest = allm[~sysmask]
    order = np.argsort(rest[:, 1], kind="stable")
    rest = rest[order]
    locs, starts = np.unique(rest[:, 1], return_index=True)
    bounds = list(starts[1:]) + [len(rest)]
    live = om.live_by_locate()
    msgs, checks = {}, {}
    for loc, a, b in zip(locs, starts, bounds):
        sym = loc_sym.get(int(loc), f"LOC{int(loc)}")
        msgs[sym] = {c: rest[a:b, i].astype(DTYPES[c]) for i, c in enumerate(COLS)}
    for loc in np.flatnonzero(keep):
        sym = loc_sym.get(int(loc), f"LOC{int(loc)}")
        checks[sym] = {nm_: int(lstat[i, loc]) for i, nm_ in enumerate(LSTAT_NAMES)}
        checks[sym]["live_actual"] = int(live[loc])
        msgs.setdefault(sym, {c: np.empty(0, DTYPES[c]) for c in COLS})
    return Pass1Result(
        directory=directory, msgs=msgs, system=system, order_checks=checks,
        locate_counts=lcount, n_messages=n_msgs, seconds=time.time() - t0,
        truncated=reader.truncated,
        type_counts={chr(i): int(v) for i, v in enumerate(tcount) if v},
        extra={"live_orders_total": om.count, "map_capacity": 1 << om.bits},
    )


def save_msgs(cols: dict[str, np.ndarray], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **cols)


def load_msgs(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {c: z[c] for c in z.files}
