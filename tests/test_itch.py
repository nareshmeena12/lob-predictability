"""Reader, parser, book and validation tests on hand-written ITCH sequences."""

import random

import numpy as np
import pytest

from lobpred.itch.book import rebuild_book, snapshots_to_frame
from lobpred.itch.parser import OrderMap, run_pass1, t_delete, t_find, t_insert
from lobpred.itch.reader import ItchReader
from lobpred.itch.validate import BookValidationError, assert_ok, validate
from tests.itch_builder import A, C, D, E, F, H, P, R, S, U, X, gz, write_gz

D10 = 100_000  # $10.00 in ITCH units
T = 1          # locate of AAA
HDR = (S("O"), R(1, "AAA"), R(2, "BBB"))


def run(tmp_path, *msgs, session=(0, 24 * 3600 * 10**9)):
    p = write_gz(tmp_path, *HDR, *msgs)
    res = run_pass1(p, ["AAA"], capacity_log2=4)
    snap, cnt = rebuild_book(res.msgs["AAA"], session=session)
    return res, snap, cnt


def top(snap, i=-1):
    """(bid_p1, bid_q1, ask_p1, ask_q1) of snapshot i."""
    return (int(snap["bid_p"][i, 0]), int(snap["bid_q"][i, 0]),
            int(snap["ask_p"][i, 0]), int(snap["ask_q"][i, 0]))


# ------------------------------------------------------------------ reader
def test_reader_roundtrip_and_chunk_edges(tmp_path):
    msgs = [A(T, i, "B", 100, D10 - i * 100) for i in range(1, 500)]
    raw = b"".join(msgs)
    p = tmp_path / "x.gz"
    p.write_bytes(gz(raw))
    r = ItchReader(p, chunk_bytes=1000, read_bytes=97)   # forces split messages
    out = b"".join(bytes(b) for b in r)
    assert out == raw and not r.truncated and r.dropped_bytes == 0


@pytest.mark.parametrize("frac", [0.3, 0.6, 0.9, 0.99])
def test_reader_truncated_gzip(tmp_path, frac):
    raw = b"".join(A(T, i, "B", 100, D10) for i in range(1, 3000))
    comp = gz(raw)
    p = tmp_path / "t.gz"
    p.write_bytes(comp[: int(len(comp) * frac)])
    for prefetch in (False, True):
        r = ItchReader(p, chunk_bytes=4096, read_bytes=1024, prefetch=prefetch)
        out = b"".join(bytes(b) for b in r)
        assert r.truncated
        assert len(out) % 38 == 0 and raw.startswith(out) and len(out) > 0


def test_reader_limit_bytes(tmp_path):
    raw = b"".join(A(T, i, "B", 100, D10) for i in range(1, 100))
    p = tmp_path / "l.gz"
    p.write_bytes(gz(raw))
    out = b"".join(bytes(b) for b in ItchReader(p, limit_bytes=38 * 10 + 5))
    assert out == raw[: 38 * 10]


# ------------------------------------------------------------------ order map
def test_order_map_matches_dict():
    om = OrderMap(4)
    ref_dict = {}
    rng = random.Random(0)
    live = []
    for step in range(100_000):
        if live and rng.random() < 0.45:
            ref = live.pop(rng.randrange(len(live)))
            i = t_find(om.tab, om.shift, ref + 1)
            assert i >= 0 and om.tab[i, 2] == ref_dict.pop(ref)
            t_delete(om.tab, om.shift, i)
            om.count -= 1
        else:
            ref = step * 7 + 3
            om.reserve(1)
            t_insert(om.tab, om.shift, ref + 1, 1, 1, ref * 2, 5)
            om.count += 1
            ref_dict[ref] = ref * 2
            live.append(ref)
    for ref, px in ref_dict.items():
        i = t_find(om.tab, om.shift, ref + 1)
        assert i >= 0 and om.tab[i, 2] == px
    assert (om.tab[:, 0] != 0).sum() == len(ref_dict)
    assert t_find(om.tab, om.shift, 10**12) == -1


# ------------------------------------------------------------------ parser
def test_parser_resolves_and_filters(tmp_path):
    res, _, _ = run(tmp_path,
                    A(T, 1, "S", 300, D10 + 100),
                    A(2, 2, "B", 50, 5 * D10),          # BBB: map only
                    E(T, 1, 100),
                    X(2, 2, 10),
                    U(T, 1, 3, 150, D10 + 200),
                    P(T, 99, "B", 7, D10 + 50),
                    H(T, "AAA", "T"))
    m = res.msgs["AAA"]
    assert "BBB" not in res.msgs
    assert [chr(t) for t in m["type"]] == ["A", "E", "U", "P", "H"]
    e = 1
    assert m["side"][e] == -1 and m["price"][e] == D10 + 100 and m["shares"][e] == 100
    u = 2
    assert m["old_price"][u] == D10 + 100 and m["old_shares"][u] == 200
    assert m["price"][u] == D10 + 200 and m["shares"][u] == 150 and m["new_ref"][u] == 3
    assert m["xprice"][3] == D10 + 50 and m["shares"][3] == 7
    assert chr(m["flag"][4]) == "T"
    assert res.directory.height == 2 and res.directory["symbol"].to_list() == ["AAA", "BBB"]
    assert res.directory["issue_classification"][0] == "C"
    oc = res.order_checks["AAA"]
    assert oc["adds"] - oc["removed"] == oc["live_actual"] == 1
    assert res.system["flag"].tolist() == [ord("O")]
    assert res.locate_counts[2] == 2 and res.type_counts["A"] == 2


def test_parser_limit_messages(tmp_path):
    p = write_gz(tmp_path, *HDR, *[A(T, i, "B", 1, D10) for i in range(1, 50)])
    assert run_pass1(p, ["AAA"], limit_messages=10).n_messages == 10


# ------------------------------------------------------------------ book
def test_add_partial_execute_cancel_delete(tmp_path):
    _, snap, cnt = run(tmp_path,
                       A(T, 1, "B", 100, D10),            # bid 10.00 x100
                       A(T, 2, "S", 200, D10 + 100),      # ask 10.01 x200
                       F(T, 3, "B", 50, D10),             # bid 10.00 x150
                       E(T, 1, 30),                       # partial exec -> 120
                       X(T, 2, 50),                       # cancel -> ask 150
                       D(T, 3))                           # delete -> bid 70
    expect = [(D10, 100, 0, 0), (D10, 100, D10 + 100, 200), (D10, 150, D10 + 100, 200),
              (D10, 120, D10 + 100, 200), (D10, 120, D10 + 100, 150), (D10, 70, D10 + 100, 150)]
    assert [top(snap, i) for i in range(len(snap["ts_ns"]))] == expect
    assert snap["etype"].tolist() == [1, 1, 1, 2, 3, 4]
    assert snap["eside"].tolist() == [1, -1, 1, 1, -1, 1]
    assert cnt["all_day"]["exec_not_best"] == 0 and cnt["all_day"]["neg_level"] == 0


def test_level_emptying_and_new_best(tmp_path):
    _, snap, _ = run(tmp_path,
                     A(T, 1, "B", 100, D10),
                     A(T, 2, "B", 100, D10 - 300),        # 9.97
                     A(T, 3, "S", 100, D10 + 500),
                     A(T, 4, "B", 10, D10 + 100),         # new best bid 10.01
                     E(T, 4, 10),                         # level empties -> 10.00
                     E(T, 1, 100))                        # empties -> 9.97 (gap skipped)
    assert top(snap, 3)[0] == D10 + 100
    assert top(snap, 4)[:2] == (D10, 100)
    assert top(snap, 5)[:2] == (D10 - 300, 100)
    assert snap["bid_p"][5, 1] == 0 and snap["bid_q"][5, 1] == 0


def test_replace_and_execution_with_price(tmp_path):
    _, snap, cnt = run(tmp_path,
                       A(T, 1, "S", 100, D10 + 200),
                       A(T, 2, "S", 100, D10 + 300),
                       U(T, 1, 5, 40, D10 + 100),         # ask moves 10.02 -> 10.01, 40 sh
                       C(T, 5, 15, D10 + 100, "Y"),       # exec with price -> 25
                       A(T, 6, "B", 100, D10))
    assert top(snap, 2)[2:] == (D10 + 100, 40)
    assert snap["ask_p"][2, 1] == D10 + 300                # old 10.02 level emptied
    assert snap["etype"][2] == 5 and snap["eprice"][2] == D10 + 100
    assert top(snap, 3)[2:] == (D10 + 100, 25) and snap["etype"][3] == 2
    assert cnt["all_day"]["exec_not_best"] == 0


def test_only_top10_changes_emit(tmp_path):
    adds = [A(T, i, "B", 10, D10 - i * 100) for i in range(1, 12)]  # 11 levels
    _, snap, _ = run(tmp_path, *adds, X(T, 11, 5), X(T, 1, 5))
    # 10 adds inside top 10 emit, the 11th level and its cancel do not, last cancel does
    assert len(snap["ts_ns"]) == 11
    assert snap["bid_p"][-1, 9] == D10 - 1000 and snap["bid_q"][-1, 0] == 5
    df = snapshots_to_frame(snap)
    assert "bid_q_10" in df.columns and df.height == 11


def test_session_filter_applies_but_does_not_emit(tmp_path):
    _, snap, cnt = run(tmp_path,
                       A(T, 1, "B", 100, D10, ts=100),
                       A(T, 2, "B", 50, D10, ts=5000),
                       session=(1000, 10**6))
    assert len(snap["ts_ns"]) == 1 and top(snap)[:2] == (D10, 150)
    assert cnt["session"]["events"] == 1 and cnt["all_day"]["events"] == 2


# ------------------------------------------------------------------ validation
def _rows(tmp_path, *msgs):
    res, snap, cnt = run(tmp_path, *msgs)
    return [validate("AAA", "d", cnt, res.order_checks["AAA"])]


def test_validate_ok(tmp_path):
    rows = _rows(tmp_path, A(T, 1, "B", 100, D10), A(T, 2, "S", 100, D10 + 100), E(T, 1, 100))
    assert rows[0]["ok"]
    assert_ok(rows)


@pytest.mark.parametrize("bad, key", [
    ((A(T, 1, "B", 100, D10), A(T, 2, "B", 100, D10 - 100), E(T, 2, 10)), "exec_not_best"),
    ((A(T, 1, "B", 100, D10), X(T, 1, 500)), "bad_cancel"),
    ((A(T, 1, "B", 100, D10), E(T, 1, 500)), "bad_exec"),
    ((D(T, 77),), "unknown_ref"),
    ((A(T, 1, "B", 100, D10 + 100), A(T, 2, "S", 100, D10)), "crossed"),
])
def test_validate_catches(tmp_path, bad, key):
    rows = _rows(tmp_path, *bad)
    assert key in rows[0]["failed"]
    with pytest.raises(BookValidationError):
        assert_ok(rows)
