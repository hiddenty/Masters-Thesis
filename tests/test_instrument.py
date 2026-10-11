"""
Objective 3 Phase 2 acceptance tests.

The parsers and the probe plan are testable offline; the capture is not. An
unparsed monitor line must be reported rather than dropped, since a format
mismatch would otherwise halve the capture silently.
"""

import networkx as nx
import pytest

import chains as CH
import deterministic as DT
import instrument as I
import testbed as TB
import topology as T


@pytest.fixture(scope="module")
def G():
    return T.load_graph()


# --- Step 15: the parser ---------------------------------------------------

def test_parses_iso_timestamp_form():
    ev = I.parse_monitor(
        "[2026-09-03T10:15:32.123456] fc00:aaaa::2 via fe80::1 dev eth3 "
        "proto isis metric 20")
    assert len(ev) == 1 and ev[0]["ok"]
    assert ev[0]["prefix"] == "fc00:aaaa::2"
    assert ev[0]["via"] == "fe80::1"
    assert ev[0]["dev"] == "eth3"
    assert ev[0]["proto"] == "isis"
    assert ev[0]["ts"] is not None


def test_parses_ctime_with_usec_form():
    ev = I.parse_monitor(
        "Wed Sep  3 10:15:32 2026 123456 usec fc00:aaaa::2 via fe80::1 "
        "dev eth3 proto isis")
    assert ev[0]["ok"] and ev[0]["ts"] is not None


def test_deletions_are_flagged():
    ev = I.parse_monitor(
        "[2026-09-03T10:15:32.100000] deleted fc00:aaaa::2 via fe80::1 "
        "dev eth3 proto isis")
    assert ev[0]["deleted"] is True


def test_unparsed_lines_are_reported_not_dropped():
    """A format mismatch must be visible, not silently halve the capture."""
    ev = I.parse_monitor("some unexpected iproute2 output\n")
    assert len(ev) == 1 and ev[0]["ok"] is False and ev[0]["raw"]


def test_a_multipath_next_hop_line_is_a_continuation_not_unparsed():
    """In the second pilot (11 October 2026) NYCM printed its route to the
    LOSA-SNVA link subnet, which it reaches at equal cost through CHIN and
    WASH, as the route's line and one line per next hop."""
    ev = I.parse_monitor("\tnexthop via fe80::a8c1:abff:fe27:cbc0 dev eth13 weight 1 \n")
    assert len(ev) == 1 and ev[0]["ok"] is False and ev[0]["continuation"] is True


def test_the_monitors_first_line_names_its_scheduling():
    ev = I.parse_monitor("#!monitor sched=fifo50\n"
                         "[2026-10-11T08:58:01.100000] fc00:0:6::/48 nhid 30 via fe80::1 dev eth7 proto isis\n")
    assert ev[0]["continuation"] is True and ev[0]["monitor"] == "fifo50"
    assert ev[1]["ok"] is True


def test_the_monitor_runs_python_which_becomes_ip(G):
    """BusyBox in the image has no chrt (third pilot: "sh: chrt: not found"),
    so the monitor raises its own priority before it becomes ip."""
    cmd = I.monitor_command("ATLA")
    assert cmd[:6] == ["docker", "exec", "-e", "TZ=UTC", "clab-abilene-srv6-atla", "python3"]
    assert cmd[6] == "-c" and cmd[7] == I.PY_MONITOR
    compile(I.PY_MONITOR, "<monitor>", "exec")
    assert "os.execvp('ip',['ip','-6','-ts','monitor','route'])" in I.PY_MONITOR
    assert I.MONITOR_MARK in I.PY_MONITOR


def test_timestamps_are_ordered_and_monotone():
    text = "\n".join(
        f"[2026-09-03T10:15:3{i}.000000] fc00:aaaa::{i} via fe80::1 "
        f"dev eth1 proto isis" for i in range(1, 6))
    ts = [e["ts"] for e in I.parse_monitor(text)]
    assert all(a < b for a, b in zip(ts, ts[1:]))


# --- Step 18 ---------------------------------------------------------------

def test_hop_annotation_covers_six_failures(G):
    rows = I.hop_annotation(G)
    assert {r["failure"] for r in rows} == set(I.SIX)
    assert len(rows) == len(I.SIX) * G.number_of_nodes()


def test_seeds_are_at_hop_zero(G):
    for r in I.hop_annotation(G):
        assert (r["hop"] == 0) == r["is_seed"]


def test_hop_annotation_matches_the_model(G):
    for r in I.hop_annotation(G):
        assert r["hop"] == DT.hop_distance(r["failure"])[r["router"]]


# --- Step 19 ---------------------------------------------------------------

def test_inclusion_rule_accepts_an_isis_loopback_install(G):
    lb = I.loopback_set(G)
    ev = I.parse_monitor(
        f"[2026-09-03T10:15:32.0] {sorted(lb)[0]} via fe80::1 dev eth1 "
        f"proto isis")[0]
    assert I.include_event(ev, lb)


def test_inclusion_rule_rejects_deletions(G):
    lb = I.loopback_set(G)
    ev = I.parse_monitor(
        f"[2026-09-03T10:15:32.0] deleted {sorted(lb)[0]} via fe80::1 "
        f"dev eth1 proto isis")[0]
    assert not I.include_event(ev, lb)


def test_inclusion_rule_rejects_connected_and_link_local(G):
    lb = I.loopback_set(G)
    for line in ("[2026-09-03T10:15:32.0] fc00:bbbb:0::/64 dev eth1 proto kernel",
                 "[2026-09-03T10:15:32.0] fe80::/64 dev eth1 proto kernel"):
        assert not I.include_event(I.parse_monitor(line)[0], lb)


def test_inclusion_rule_rejects_unparsed(G):
    assert not I.include_event({"ok": False, "raw": "x"}, I.loopback_set(G))


# --- Steps 20-21 -----------------------------------------------------------

def test_probe_plan_covers_every_segment(G):
    plan = I.probe_plan(G)
    assert len(plan) == len(I.SIX) * 2 * len(CH.segments("A"))


def test_hop_limit_is_the_max_of_both_paths(G):
    for r in I.probe_plan(G):
        assert r["hop_limit"] >= r["hops_pre"]
        if r["hops_post"] is not None:
            assert r["hop_limit"] >= r["hops_post"]


def test_some_segment_lengthens_after_failure(G):
    """If none did, sizing to the pre-failure path would be harmless and the
    max() would be unnecessary."""
    plan = I.probe_plan(G)
    assert any(r["hops_post"] and r["hops_post"] > r["hops_pre"] for r in plan)


def test_pre_failure_hop_counts_match_the_graph(G):
    for r in I.probe_plan(G):
        assert r["hops_pre"] == nx.shortest_path_length(G, r["src"], r["dst"])


def test_probe_targets_are_resolvable_loopbacks(G):
    lb = I.loopback_set(G)
    for r in I.probe_plan(G):
        assert r["dst_addr"] in lb


def test_probe_command_carries_the_hop_limit(G):
    """The hop limit reaches traceroute6 as both -f and -m.

    This test once asserted that the hop limit travelled as -t. BusyBox
    ping6 reads -t as a TOS value, so every probe it approved ran to its
    destination and none could expire.
    """
    import shlex
    r = I.probe_plan(G)[0]
    cmd = I.probe_command(r, 10, I.PROBE_INTERVAL_MS)
    assert cmd[:3] == ["docker", "exec", f"clab-{I.LAB}-{r['src'].lower()}"]
    stamp, trace = cmd[-1].split("; exec ", 1)
    argv = shlex.split(trace)
    h = str(r["hop_limit"])
    assert argv[0] == "traceroute6" and "-I" in argv and "-t" not in argv
    assert argv[argv.index("-f") + 1] == h
    assert argv[argv.index("-m") + 1] == h
    assert argv[-1] == r["dst_addr"]
    assert f"#!probe={r['failure']},{r['tenant']},{r['segment']}" in stamp


def test_probes_are_sent_from_the_source_loopback(G):
    """BusyBox traceroute fixes its source address when it starts. Left to
    the kernel, a probe whose first hop is the failed link keeps that link's
    address, and no reply can reach it after the failure (LOSA-SNVA in the
    pilot of 11 October 2026)."""
    import shlex
    idx = TB.node_index(G)
    for r in I.probe_plan(G):
        argv = shlex.split(I.probe_command(r, 10, I.PROBE_INTERVAL_MS)[-1].split("; exec ", 1)[1])
        assert argv[argv.index("-s") + 1] == r["src_addr"] == TB.loopback(idx[r["src"]]).split("/")[0]


def test_a_probe_crosses_the_failed_link_from_its_first_hop(G):
    """The case the -s binding is for exists in the plan."""
    crossing = []
    for r in I.probe_plan(G):
        a, b = r["failure"].split("-")
        if r["src"] in (a, b) and r["dst"] != r["src"]:
            first = nx.shortest_path(G, r["src"], r["dst"], weight="weight")[1]
            if {r["src"], first} == {a, b}:
                crossing.append((r["failure"], r["src"], r["dst"]))
    assert ("LOSA-SNVA", "LOSA", "SNVA") in crossing
