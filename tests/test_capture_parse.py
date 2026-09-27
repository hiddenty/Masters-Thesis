"""Golden-excerpt tests for capture_parse.

The two excerpts are lines transcribed from the DNVR-KSCY pilot captures
(000.log and 001.log), limited to the lines already checked by hand. The
full logs contain more lines; these tests pin the rules, not the full counts.
"""
import ipaddress

import networkx as nx
import pytest

from capture_parse import (carryover, failed_subnet, find_t0, first_locator_times,
                           fmt_ms, installs, next_hops, parse_lines, segment_exposure)

TAIL = "proto isis metric 20 pref medium"
D6 = "via fe80::a8c1:abff:fe22:f3ba dev eth6"   # DNVR -> KSCY (failed link)
D7 = "via fe80::a8c1:abff:fee9:34bd dev eth7"   # DNVR -> SNVA
K9 = "via fe80::a8c1:abff:fe47:989b dev eth9"
S12 = "via fe80::a8c1:abff:fef3:7048 dev eth12"  # SNVA -> LOSA
L10 = "via fe80::a8c1:abff:fe0d:d0d2 dev eth10"  # LOSA -> HSTN
A1 = "via fe80::a8c1:abff:fe4b:1e70 dev eth1"

TRIAL_000 = f"""\
DNVR    [2026-09-25T18:44:27.169343] Deleted fc00:bbbb:12::/64 nhid 32 {D6} {TAIL}
DNVR    [2026-09-25T18:44:27.169706] Deleted fc00:aaaa::6 nhid 32 {D6} {TAIL}
DNVR    [2026-09-25T18:44:27.169715] Deleted fc00:0:6::/48 nhid 32 {D6} {TAIL}
DNVR    [2026-09-25T18:44:27.169740] Deleted fc00:0:3:3:: nhid 28  encap seg6local action End.X nh6 fe80::a8c1:abff:fe22:f3ba dev eth6 {TAIL}
DNVR    [2026-09-25T18:44:27.169754] Deleted fc00:bbbb:5::/64 dev eth6 proto kernel metric 256 pref medium
DNVR    [2026-09-25T18:44:27.169779] Deleted fe80::/64 dev eth6 proto kernel metric 256 pref medium
DNVR    [2026-09-25T18:44:27.169788] Deleted anycast fc00:bbbb:5:: dev eth6 table local proto kernel metric 0 pref medium
DNVR    [2026-09-25T18:44:27.181436] Deleted local fc00:bbbb:5::1 dev eth6 table local proto kernel metric 0 pref medium
DNVR    [2026-09-25T18:44:27.181464] Deleted multicast ff00::/8 dev eth6 table local proto kernel metric 256 pref medium
DNVR    [2026-09-25T18:44:27.298121] fc00:0:5::/48 nhid 31 {D7} {TAIL}
DNVR    [2026-09-25T18:44:27.298139] fc00:0:6::/48 nhid 31 {D7} {TAIL}
DNVR    [2026-09-25T18:44:27.298244] fc00:aaaa::5 nhid 31 {D7} {TAIL}
DNVR    [2026-09-25T18:44:27.298261] fc00:aaaa::6 nhid 31 {D7} {TAIL}
KSCY    [2026-09-25T18:44:27.298937] fc00:0:9::/48 nhid 31 {K9} {TAIL}
KSCY    [2026-09-25T18:44:27.298983] fc00:aaaa::9 nhid 31 {K9} {TAIL}
SNVA    [2026-09-25T18:44:27.296178] fc00:0:5::/48 nhid 32 {S12} {TAIL}
SNVA    [2026-09-25T18:44:27.296196] fc00:0:6::/48 nhid 32 {S12} {TAIL}
SNVA    [2026-09-25T18:44:27.296288] fc00:aaaa::5 nhid 32 {S12} {TAIL}
SNVA    [2026-09-25T18:44:27.296305] fc00:aaaa::6 nhid 32 {S12} {TAIL}
LOSA    [2026-09-25T18:44:27.293702] fc00:0:5::/48 nhid 21 {L10} {TAIL}
LOSA    [2026-09-25T18:44:27.293844] fc00:0:6::/48 nhid 21 {L10} {TAIL}
LOSA    [2026-09-25T18:44:27.297059] fc00:aaaa::5 nhid 21 {L10} {TAIL}
LOSA    [2026-09-25T18:44:27.297535] fc00:aaaa::6 nhid 21 {L10} {TAIL}
ATLA    [2026-09-25T18:44:27.301606] fc00:0:3::/48 nhid 31 {A1} {TAIL}
ATLA    [2026-09-25T18:44:27.301728] fc00:bbbb:5::/64 nhid 31 {A1} {TAIL}
ATLA    [2026-09-25T18:44:27.313454] Deleted fc00:bbbb:5::/64 nhid 31 {A1} {TAIL}
"""

TRIAL_001 = f"""\
DNVR    [2026-09-25T18:44:44.321428] Deleted fc00:bbbb:12::/64 nhid 242 {D6} {TAIL}
DNVR    [2026-09-25T18:44:44.332099] fc00:bbbb:5::/64 nhid 31 {D7} {TAIL}
DNVR    [2026-09-25T18:44:44.446680] fc00:0:1::/48 nhid 31 {D7} {TAIL}
DNVR    [2026-09-25T18:44:44.446856] fc00:0:2::/48 nhid 31 {D7} {TAIL}
DNVR    [2026-09-25T18:44:44.447117] fc00:0:5::/48 nhid 31 {D7} {TAIL}
DNVR    [2026-09-25T18:44:44.447161] fc00:0:6::/48 nhid 31 {D7} {TAIL}
DNVR    [2026-09-25T18:44:44.448000] fc00:aaaa::5 nhid 31 {D7} {TAIL}
DNVR    [2026-09-25T18:44:44.448044] fc00:aaaa::6 nhid 31 {D7} {TAIL}
KSCY    [2026-09-25T18:44:44.442709] fc00:0:9::/48 nhid 31 {K9} {TAIL}
KSCY    [2026-09-25T18:44:44.442777] fc00:aaaa::9 nhid 31 {K9} {TAIL}
SNVA    [2026-09-25T18:44:44.449465] fc00:0:5::/48 nhid 32 {S12} {TAIL}
SNVA    [2026-09-25T18:44:44.449502] fc00:0:6::/48 nhid 32 {S12} {TAIL}
SNVA    [2026-09-25T18:44:44.450055] fc00:aaaa::5 nhid 32 {S12} {TAIL}
SNVA    [2026-09-25T18:44:44.450093] fc00:aaaa::6 nhid 32 {S12} {TAIL}
LOSA    [2026-09-25T18:44:44.450040] fc00:0:5::/48 nhid 21 {L10} {TAIL}
LOSA    [2026-09-25T18:44:44.450063] fc00:0:6::/48 nhid 21 {L10} {TAIL}
LOSA    [2026-09-25T18:44:44.450094] fc00:aaaa::5 nhid 21 {L10} {TAIL}
LOSA    [2026-09-25T18:44:44.450111] fc00:aaaa::6 nhid 21 {L10} {TAIL}
"""

KSCY_LOC = ipaddress.IPv6Network("fc00:0:6::/48")
IPLS_LOC = ipaddress.IPv6Network("fc00:0:5::/48")
FAILED = ("DNVR", "KSCY")

# Next hops read off the traces and LOSA's steady-state route; in the full
# pipeline they come from next_hops() on the frozen spec's graph.
PRE_KSCY = {"SNVA": "DNVR", "DNVR": "KSCY", "LOSA": "SNVA", "HSTN": "KSCY", "KSCY": None}
POST_KSCY = {"SNVA": "LOSA", "DNVR": "SNVA", "LOSA": "HSTN", "HSTN": "KSCY", "KSCY": None}
PRE_IPLS = {**PRE_KSCY, "KSCY": "IPLS", "IPLS": None}
POST_IPLS = {**POST_KSCY, "KSCY": "IPLS", "IPLS": None}


def load(text):
    return parse_lines(text.splitlines(keepends=True))


def pipeline(text, subnet=None):
    p = load(text)
    t0 = find_t0(p.events, "DNVR", "eth6")
    subnet = subnet or failed_subnet(p.events, t0, "DNVR", "eth6")
    inst = installs(p.events, t0.t_us, exclude=[subnet])
    return p, t0, subnet, inst


def t_install(inst, prefix):
    return {node: evs[0].t_us for (node, pfx), evs in inst.items() if pfx == prefix}


def test_accounting_counts_every_line():
    text = TRIAL_000 + "DNVR    \tnexthop via fe80::1 dev eth7 weight 1\n\nnot a monitor line\n"
    p = load(text)
    assert p.balanced()
    assert (len(p.events), len(p.continuations), len(p.blanks), len(p.unparsed)) == (26, 1, 1, 1)


def test_t0_subnet_and_line_types():
    p, t0, subnet, _ = pipeline(TRIAL_000)
    assert (t0.node, t0.dev, t0.lineno) == ("DNVR", "eth6", 1)
    assert subnet == ipaddress.IPv6Network("fc00:bbbb:5::/64")
    endx = next(e for e in p.events if e.attrs.get("encap"))
    assert endx.attrs["encap"].startswith("seg6local action End.X")
    assert endx.prefix == ipaddress.IPv6Network("fc00:0:3:3::/128")
    assert {e.rtype for e in p.events} == {None, "anycast", "local", "multicast"}


def test_first_locator_ignores_the_failed_subnet():
    _, _, subnet, _ = pipeline(TRIAL_000)
    p, t0, _, inst = pipeline(TRIAL_001, subnet=subnet)
    first = first_locator_times(inst)
    assert fmt_ms(first["DNVR"] - t0.t_us) == "125.252"   # .446680, not .332099
    [ev] = carryover(p.events, t0.t_us, subnet)
    assert (ev.node, fmt_ms(ev.t_us - t0.t_us)) == ("DNVR", "10.671")


def test_atla_readd_after_its_own_spf_is_not_carryover():
    p, t0, subnet, inst = pipeline(TRIAL_000)
    assert carryover(p.events, t0.t_us, subnet) == []


@pytest.mark.parametrize("trial, prefix, pre, post, loop_us, drop_us", [
    ("000", KSCY_LOC, PRE_KSCY, POST_KSCY, 0, 126_853),
    ("000", IPLS_LOC, PRE_IPLS, POST_IPLS, 0, 126_835),
    ("001", KSCY_LOC, PRE_KSCY, POST_KSCY, 2_902, 125_733),
    ("001", IPLS_LOC, PRE_IPLS, POST_IPLS, 2_923, 125_689),
])
def test_dpi_to_nat_exposure(trial, prefix, pre, post, loop_us, drop_us):
    subnet = pipeline(TRIAL_000)[2]
    _, t0, _, inst = pipeline(TRIAL_000 if trial == "000" else TRIAL_001, subnet=subnet)
    dst = "KSCY" if prefix == KSCY_LOC else "IPLS"
    x = segment_exposure("SNVA", dst, pre, post, t_install(inst, prefix),
                         FAILED, t0.t_us, t0.t_us + 400_000)
    assert (x["loop_us"], x["drop_us"]) == (loop_us, drop_us)


def test_trial_001_loop_walks_from_dnvr_to_losa():
    subnet = pipeline(TRIAL_000)[2]
    _, t0, _, inst = pipeline(TRIAL_001, subnet=subnet)
    x = segment_exposure("SNVA", "KSCY", PRE_KSCY, POST_KSCY, t_install(inst, KSCY_LOC),
                         FAILED, t0.t_us, t0.t_us + 400_000)
    assert [(k, d) for k, d, _, _ in x["spans"]] == [
        ("drop", "DNVR"), ("loop", ("SNVA", "DNVR")), ("loop", ("SNVA", "LOSA")),
        ("delivered", None)]


def test_missing_install_is_an_error():
    with pytest.raises(ValueError, match="no install"):
        segment_exposure("SNVA", "KSCY", PRE_KSCY, POST_KSCY, {"DNVR": 1}, FAILED, 0, 10)


def test_next_hops_line_and_tie():
    line = nx.Graph([("A", "B", {"w": 1}), ("B", "C", {"w": 1})])
    assert next_hops(line, "C", "w") == {"C": None, "B": "C", "A": "B"}
    square = nx.Graph([("A", "B", {"w": 1}), ("B", "C", {"w": 1}),
                       ("C", "D", {"w": 1}), ("D", "A", {"w": 1})])
    with pytest.raises(ValueError, match="tie"):
        next_hops(square, "C", "w")


# Reconstructed from the LOSA-SNVA shakedown report (trial 0): offsets are
# exact, the absolute clock and link-local addresses are placeholders.
LOSA_SNVA = f"""\
LOSA    [2026-09-27T12:00:00.000000] Deleted fc00:bbbb:2::/64 nhid 40 via fe80::1 dev eth12 {TAIL}
LOSA    [2026-09-27T12:00:00.000300] Deleted fc00:bbbb:11::/64 dev eth12 proto kernel metric 256 pref medium
LOSA    [2026-09-27T12:00:00.012065] fc00:bbbb:11::/64 nhid 21 via fe80::2 dev eth10 {TAIL}
LOSA    [2026-09-27T12:00:00.132112] fc00:0:9::/48 nhid 21 via fe80::2 dev eth10 {TAIL}
ATLA    [2026-09-27T12:00:00.151592] fc00:bbbb:11::/64 nhid 31 via fe80::3 dev eth2 {TAIL}
"""


def test_spf_readd_at_a_node_without_locator_change_is_not_carryover():
    p = load(LOSA_SNVA)
    t0 = find_t0(p.events, "LOSA", "eth12")
    subnet = failed_subnet(p.events, t0, "LOSA", "eth12")
    assert subnet == ipaddress.IPv6Network("fc00:bbbb:11::/64")
    flagged = [(e.node, fmt_ms(e.t_us - t0.t_us)) for e in carryover(p.events, t0.t_us, subnet)]
    assert flagged == [("LOSA", "12.065")]   # ATLA at +151.592 is its own SPF output
