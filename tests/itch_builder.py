"""Encode hand-written ITCH 5.0 messages (framed with the 2-byte length) for tests."""

from __future__ import annotations

import gzip
import struct

_ts = [0]


def _hdr(t: str, loc: int, ts: int | None) -> bytes:
    if ts is None:
        _ts[0] += 1000
        ts = _ts[0]
    return t.encode() + struct.pack(">HH", loc, 0) + ts.to_bytes(6, "big")


def _frame(body: bytes) -> bytes:
    return struct.pack(">H", len(body)) + body


def _sym(s: str) -> bytes:
    return s.ljust(8).encode()


def R(loc, sym, cls="C", cat="Q", etp="N", auth="P", ts=None):
    b = (_hdr("R", loc, ts) + _sym(sym) + cat.encode() + b"N" + struct.pack(">I", 100)
         + b"N" + cls.encode() + b"Z " + auth.encode() + b"N" + b"N" + b"1" + etp.encode()
         + struct.pack(">I", 0) + b"N")
    assert len(b) == 39
    return _frame(b)


def A(loc, ref, side, shares, price, sym="X", ts=None):
    b = (_hdr("A", loc, ts) + struct.pack(">Q", ref) + side.encode()
         + struct.pack(">I", shares) + _sym(sym) + struct.pack(">I", price))
    assert len(b) == 36
    return _frame(b)


def F(loc, ref, side, shares, price, sym="X", mpid="ABCD", ts=None):
    return _frame(A(loc, ref, side, shares, price, sym, ts)[2:].replace(b"A", b"F", 1)
                  + mpid.encode())


def E(loc, ref, shares, match=1, ts=None):
    return _frame(_hdr("E", loc, ts) + struct.pack(">QIQ", ref, shares, match))


def C(loc, ref, shares, price, printable="Y", match=1, ts=None):
    return _frame(_hdr("C", loc, ts) + struct.pack(">QIQ", ref, shares, match)
                  + printable.encode() + struct.pack(">I", price))


def X(loc, ref, shares, ts=None):
    return _frame(_hdr("X", loc, ts) + struct.pack(">QI", ref, shares))


def D(loc, ref, ts=None):
    return _frame(_hdr("D", loc, ts) + struct.pack(">Q", ref))


def U(loc, ref, new_ref, shares, price, ts=None):
    return _frame(_hdr("U", loc, ts) + struct.pack(">QQII", ref, new_ref, shares, price))


def S(code="O", ts=None):
    return _frame(_hdr("S", 0, ts) + code.encode())


def H(loc, sym, state="T", ts=None):
    return _frame(_hdr("H", loc, ts) + _sym(sym) + state.encode() + b" " + b"    ")


def P(loc, ref, side, shares, price, sym="X", ts=None):
    return _frame(_hdr("P", loc, ts) + struct.pack(">Q", ref) + side.encode()
                  + struct.pack(">I", shares) + _sym(sym) + struct.pack(">IQ", price, 1))


def Q(loc, shares, price, ctype="O", sym="X", match=1, ts=None):
    b = (_hdr("Q", loc, ts) + struct.pack(">Q", shares) + _sym(sym)
         + struct.pack(">IQ", price, match) + ctype.encode())
    assert len(b) == 40
    return _frame(b)


def gz(data: bytes) -> bytes:
    return gzip.compress(data, compresslevel=6)


def write_gz(tmp_path, *msgs: bytes, name="day.gz"):
    p = tmp_path / name
    p.write_bytes(gz(b"".join(msgs)))
    return p
