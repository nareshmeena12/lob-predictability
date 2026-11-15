"""Streaming reader for gzipped ITCH 5.0 files.

ITCH frames every message with a 2-byte big-endian length. We decompress in
chunks (never writing the decompressed day to disk) and yield uint8 buffers that
contain only *complete* messages; a partial message at a chunk edge is carried
into the next chunk. A truncated .gz (e.g. a Range-downloaded slice) ends
cleanly at the last complete message and sets `truncated`.
"""

from __future__ import annotations

import queue
import threading
import zlib
from pathlib import Path
from typing import Iterator

import numpy as np
from numba import njit


@njit(cache=True, inline="always")
def u16(b, i):
    return (np.int64(b[i]) << 8) | np.int64(b[i + 1])


@njit(cache=True, inline="always")
def u32(b, i):
    return ((np.int64(b[i]) << 24) | (np.int64(b[i + 1]) << 16)
            | (np.int64(b[i + 2]) << 8) | np.int64(b[i + 3]))


@njit(cache=True, inline="always")
def u48(b, i):
    return (u16(b, i) << 32) | u32(b, i + 2)


@njit(cache=True, inline="always")
def u64(b, i):
    """Big-endian 8 bytes as int64 (order refs < 2**63; symbols are reinterpreted)."""
    return (u32(b, i) << 32) | u32(b, i + 4)


@njit(cache=True)
def complete_prefix(buf) -> int:
    """Number of leading bytes of `buf` that form complete length-prefixed messages."""
    n = buf.size
    pos = 0
    while pos + 2 <= n:
        ln = u16(buf, pos)
        if pos + 2 + ln > n:
            break
        pos += 2 + ln
    return pos


class ItchReader:
    """Iterate over complete-message uint8 buffers of a (possibly truncated) ITCH .gz.

    After iteration: `truncated` (stream ended mid-gzip or mid-message),
    `dropped_bytes` (partial tail discarded), `bytes_out` (decompressed bytes yielded).
    """

    def __init__(self, path: str | Path, chunk_bytes: int = 16 << 20,
                 read_bytes: int = 4 << 20, limit_bytes: int | None = None,
                 prefetch: bool = False):
        self.path = Path(path)
        self.chunk_bytes = chunk_bytes
        self.read_bytes = read_bytes
        self.limit_bytes = limit_bytes
        self.prefetch = prefetch
        self.truncated = False
        self.dropped_bytes = 0
        self.bytes_out = 0

    def _decompress(self, d, comp: bytes):
        parts = [d.decompress(comp)]
        while d.eof and d.unused_data:          # multi-member gzip
            rest = d.unused_data
            d = zlib.decompressobj(31)
            parts.append(d.decompress(rest))
        return d, b"".join(parts)

    def __iter__(self) -> Iterator[np.ndarray]:
        return self._threaded() if self.prefetch else self._chunks()

    def _threaded(self) -> Iterator[np.ndarray]:
        """Decompress in a background thread (zlib releases the GIL) so it overlaps
        with the numba parser (nogil). Queue depth 2 bounds memory."""
        q: queue.Queue = queue.Queue(maxsize=2)
        stop = threading.Event()
        done = object()

        def work():
            try:
                for buf in self._chunks():
                    if stop.is_set():
                        return
                    q.put(buf)
                q.put(done)
            except BaseException as e:  # surface errors in the consumer
                q.put(e)

        th = threading.Thread(target=work, daemon=True)
        th.start()
        try:
            while (item := q.get()) is not done:
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            stop.set()
            while th.is_alive():          # unblock a producer waiting on a full queue
                try:
                    q.get_nowait()
                except queue.Empty:
                    th.join(0.05)

    def _chunks(self) -> Iterator[np.ndarray]:
        d = zlib.decompressobj(31)
        tail = b""
        pending: list[bytes] = []
        size = 0
        limited = False
        with open(self.path, "rb") as f:
            while True:
                comp = f.read(self.read_bytes)
                if not comp:
                    break
                d, data = self._decompress(d, comp)
                pending.append(data)
                size += len(data)
                if self.limit_bytes is not None and self.bytes_out + size >= self.limit_bytes:
                    limited = True
                    break
                if size >= self.chunk_bytes:
                    buf, tail = self._split(tail, pending)
                    pending, size = [], 0
                    if buf.size:
                        yield buf
            if not limited:
                pending.append(d.flush())
        before = self.bytes_out
        buf, tail = self._split(tail, pending)
        if limited:
            buf = buf[: int(complete_prefix(buf[: self.limit_bytes - before]))]
            self.bytes_out = before + buf.size
            tail = b""
        if buf.size:
            yield buf
        self.dropped_bytes = len(tail)
        self.truncated = (not limited) and (not d.eof or len(tail) > 0)

    def _split(self, tail: bytes, pending: list[bytes]) -> tuple[np.ndarray, bytes]:
        raw = tail + b"".join(pending)
        arr = np.frombuffer(raw, dtype=np.uint8)
        k = int(complete_prefix(arr))
        self.bytes_out += k
        return arr[:k], raw[k:]
