"""Gate 2, G2c (study/protocol.md, Section 8.2): the fluid model's toy cases,
worked by hand."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis" / "load"))

import model as M  # noqa: E402
import routing as RT  # noqa: E402


class Tr:
    def __init__(self, links, sids=None, end="delivered", cycle=(), hops=0):
        self.links, self.end, self.cycle, self.hops = tuple(links), end, tuple(cycle), hops
        self.sids = tuple(sids) if sids else (0,) * len(self.links)


def go(traces_by_interval, r, C, B, t_end, L=None, size=None):
    L = L or len(C)
    iv = [(a, b, M.build(tr, L)) for a, b, tr in traces_by_interval]
    init = M.build([Tr([]) for _ in r], L)
    size = np.full(len(r), 1000.0) if size is None else size
    res = M.run(iv, np.asarray(r, float), size, np.asarray(C, float), np.asarray(B, float), init, (), t_end)
    return res, res["tally"]


def balance(res):
    T = res["tally"]
    lhs = (res["offered"] + res["initial"]).sum()
    rhs = (T.delivered + T.instant + T.loop + T.cong + res["queued"]).sum()
    return abs(lhs - rhs) / lhs


def test_one_link_at_110_percent_behind_50ms():
    C = 1e9
    res, T = go([(0, 1, [Tr([0])])], [1.1 * C], [C], [0.05 * C], 1.0)
    assert T.cong.sum() / res["offered"].sum() == pytest.approx(0.05 / 1.1, rel=1e-12)   # 4.55%
    assert res["queued"].sum() == pytest.approx(0.05 * C, rel=1e-12)
    assert T.delivered.sum() == pytest.approx(1.0 * C, rel=1e-12)
    assert T.peak[0] / C == pytest.approx(0.05)
    assert balance(res) < 1e-12


def test_two_router_loop_open_for_1ms():
    C, rate = 1e9, 1e6
    loop = Tr([0], end="loop", cycle=(1, 2), hops=1)
    res, T = go([(0, 0.010, [Tr([0, 1])]), (0.010, 0.011, [loop]), (0.011, 0.1, [Tr([0, 1])])],
                [rate], [C, C, C], [0.01 * C] * 3, 0.1)
    assert T.loop.sum() == pytest.approx(rate * 0.001, rel=1e-12)
    assert T.loop_s[0] == pytest.approx(0.001)
    assert T.cong.sum() == 0
    # the circulating load: (64 - 1) / 2 times the rate on each of the cycle's links, for 1 ms
    assert T.sent[2] == pytest.approx(rate * 63 / 2 * 0.001, rel=1e-12)
    assert balance(res) < 1e-12


def test_a_loop_congests_a_link_another_flow_shares():
    C = 1e9
    # flow 0 loops over links 1 and 2 at 0.1 C (63/2 x 0.1 C circulating = 3.15 C);
    # flow 1 crosses link 1 at 0.5 C and loses its share of the overflow once the buffer is full
    loop = Tr([0], end="loop", cycle=(1, 2), hops=1)
    res, T = go([(0, 0.005, [loop, Tr([1])])], [0.1 * C, 0.5 * C], [C, C, C], [0.001 * C] * 3, 0.005)
    lin = 0.5 * C + 0.1 * C * 31.5
    fill = 0.001 * C / (lin - C)
    lost1 = 0.5 * C * (1 - C / lin) * (0.005 - fill)
    assert T.cong[1] == pytest.approx(lost1, rel=1e-9)
    assert balance(res) < 1e-12


def test_tandem_upstream_congestion_throttles_downstream():
    C = 1e9
    # flow 0: links 0 then 1; flow 1: link 1 only. Link 0 at 150% caps flow 0 at C,
    # so link 1 carries C + 0.2 C and overflows by 0.2 C once its buffer fills.
    res, T = go([(0, 1, [Tr([0, 1]), Tr([1])])], [1.5 * C, 0.2 * C], [C, C], [0.01 * C, 0.01 * C], 1.0)
    assert T.sent[0] == pytest.approx(1.0 * C, rel=1e-9)
    assert T.sent[1] == pytest.approx(1.0 * C, rel=1e-9)
    assert T.delivered.sum() == pytest.approx(1.0 * C, rel=1e-9)
    assert balance(res) < 1e-12


def test_queue_drains_after_the_overload_ends():
    C = 1e9
    res, T = go([(0, 0.1, [Tr([0])]), (0.1, 0.3, [Tr([])])], [1.2 * C], [C], [0.05 * C], 0.3)
    # 0.1 s at 120%: 0.02 C queued (fills to 0.02 C < B), then the flow stops (no input) and it drains
    assert T.cong.sum() == 0
    assert res["queued"].sum() == pytest.approx(0, abs=1e-6)
    assert T.peak[0] == pytest.approx(0.02 * C, rel=1e-12)
    assert balance(res) < 1e-12


def test_encapsulation_adds_its_header_on_the_wire():
    C = 1e9
    size = np.array([400.0])
    res, T = go([(0, 1, [Tr([0, 1], sids=(2, 0))])], [0.5 * C], [C, C], [0.01 * C] * 2, 1.0, size=size)
    assert T.sent[0] == pytest.approx(0.5 * C * (400 + 80) / 400, rel=1e-12)
    assert T.header[0] == pytest.approx(0.5 * C * 80 / 400, rel=1e-12)
    assert T.sent[1] == pytest.approx(0.5 * C, rel=1e-12)
    assert balance(res) < 1e-12


def test_header_overhead_alone_can_overload_a_link():
    C = 1e9
    size = np.array([400.0])
    # 0.9 C of 400-byte packets with 2 SIDs is 1.08 C on the wire
    res, T = go([(0, 1, [Tr([0], sids=(2,))])], [0.9 * C], [C], [0.01 * C], 1.0, size=size)
    lin = 0.9 * C * 480 / 400
    fill = 0.01 * C / (lin - C)
    assert T.cong.sum() == pytest.approx(0.9 * C * (1 - C / lin) * (1 - fill), rel=1e-9)
    assert balance(res) < 1e-12


def test_header_sizes():
    assert [RT.header_bytes(n) for n in (1, 2)] == [64, 80]
