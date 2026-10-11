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
import repairs as R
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
    """Objective 1's seven failures: Selection B and DNVR-SNVA."""
    plan = I.probe_plan(G)
    assert len(plan) == len(I.O1) * 2 * len(CH.segments("A")) == 42
    assert set(I.O1) == set(I.SIX) | {"DNVR-SNVA"}
    assert {r["failure"] for r in plan} == set(I.O1)


def test_hop_limit_is_the_max_of_both_paths(G):
    for r in I.probe_plan(G):
        assert r["hop_limit"] >= r["hops_pre"]
        assert r["hop_limit"] >= r["hops_transient"]
        if r["hops_post"] is not None:
            assert r["hop_limit"] >= r["hops_post"]


def test_the_hop_limit_covers_the_repair_tunnel(G):
    """Pilot of 11 October 2026 at DNVR-KSCY: SNVA->KSCY at hop limit 3
    lost every probe while DNVR was on its repair, SNVA->IPLS at 4 lost
    none. DNVR encapsulates towards HSTN's decapsulation SID and the
    tunnel runs DNVR, SNVA, LOSA, HSTN; the outer header inherits the
    probe's hop limit, so it needs 4 to reach HSTN. After the post-failure
    routes are in, 3 is enough (SNVA, LOSA, HSTN, KSCY)."""
    rows = {(r["failure"], r["src"], r["dst"]): r for r in I.probe_plan(G)}
    r = rows[("DNVR-KSCY", "SNVA", "KSCY")]
    assert (r["hops_pre"], r["hops_post"], r["hops_transient"], r["hop_limit"]) == (2, 3, 4, 4)
    assert R.repairs(G)[("DNVR", "KSCY")]["segments"] == ["HSTN"]
    assert rows[("DNVR-KSCY", "SNVA", "IPLS")]["hops_transient"] <= 4
    assert rows[("CHIN-IPLS", "KSCY", "CHIN")]["hops_transient"] <= 5


def test_the_need_is_never_below_the_post_failure_path(G):
    """The state with every post-failure route installed is one of the
    states walked, so the need is never below that path. The upper bound
    is a sanity check: no path here that does not loop comes near eleven
    hops."""
    for f in I.O1:
        s, t = f.split("-")
        for a, b, _ in CH.segments("A") + CH.segments("B"):
            if a == b:
                continue
            need = I.transient_hops(G, f, a, b)
            assert need >= I.metric_hops(T.post_failure(G, s, t), a, b)
            assert need <= G.number_of_nodes()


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


def test_probe_command_runs_the_prober_at_the_hop_limit(G):
    """The prober's own text runs under the container's python3, with the
    plan row as its tag and the hop limit as its own argument.

    The first form of this check asserted that the hop limit travelled as
    -t to BusyBox ping6, which reads -t as a TOS value, so no probe it
    approved could expire."""
    import prober
    r = I.probe_plan(G)[0]
    cmd = I.probe_command(r, 10, I.PROBE_INTERVAL_MS)
    assert cmd[:6] == ["docker", "exec", f"clab-{I.LAB}-{r['src'].lower()}", "python3", "-c",
                       I.prober_source()]
    tag, src, dst, hop, count, interval_us, ident = cmd[6:]
    assert tag == ",".join([r["failure"], r["tenant"], r["segment"], r["src"], r["dst"],
                            str(r["hop_limit"])])
    assert (dst, hop, count, interval_us) == (r["dst_addr"], str(r["hop_limit"]), "10", "5000")
    assert 0 < int(ident) < 65536
    assert "def main(argv)" in cmd[5] and cmd[5] == open(prober.__file__).read()


def test_probes_are_sent_from_the_source_loopback(G):
    """A probe sent from the address of the failed link's interface gets
    no reply after the failure (LOSA-SNVA in the pilot of 11 October 2026)."""
    idx = TB.node_index(G)
    for r in I.probe_plan(G):
        src = I.probe_command(r, 10, I.PROBE_INTERVAL_MS)[7]
        assert src == r["src_addr"] == TB.loopback(idx[r["src"]]).split("/")[0]


def test_two_runs_from_one_router_have_different_identifiers(G):
    """SNVA probes for tenants A and B at once; each prober keeps only the
    replies carrying its own identifier."""
    for f in I.O1:
        rows = [r for r in I.probe_plan(G) if r["failure"] == f]
        by_src = {}
        for r in rows:
            by_src.setdefault(r["src"], []).append(I.probe_command(r, 10, 5)[-1])
        for src, ids in by_src.items():
            assert len(set(ids)) == len(ids), (f, src)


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


def fake_prober(G, src, dst, hop_limit_outcome):
    """subprocess.run for instrument.probe_check: reads the hop limit from
    the prober's arguments and answers every probe as `hop_limit_outcome`
    says, (outcome, responder) by hop limit."""
    import types
    idx = TB.node_index(G)

    def run(cmd, **kw):
        hop = int(cmd[9])
        o, who = hop_limit_outcome[hop]
        addr = TB.loopback(idx[who]).split("/")[0]
        lines = [f"#!probe=check,A,check,{src},{dst},{hop} t0_ns=1000 prober=icmp6 "
                 f"interval_us=5000 count=40 id=9"]
        for k in range(40):
            send = 2_000_000_000 + k * 5_000_000
            lines.append(f"{k} {send} {o} {addr} {send + 250_000}")
        lines.append("#!probe-end t_ns=3000000000 sent=40 errors=0")
        return types.SimpleNamespace(stdout="\n".join(lines) + "\n", stderr="", returncode=0)
    return run


def test_the_probe_check_passes_when_the_lab_answers(G, monkeypatch, capsys):
    hops = I.metric_hops(G, "KSCY", "CHIN")
    nb = next(iter(G.neighbors("KSCY")))
    monkeypatch.setattr(I.subprocess, "run",
                        fake_prober(G, "KSCY", "CHIN", {hops: ("R", "CHIN"), 1: ("TE", nb)}))
    assert I.probe_check(G, "KSCY", "CHIN") == 0
    out = capsys.readouterr().out
    assert f"hop limit {hops}: 40 probes: CHIN x40" in out
    assert f"hop limit 1: 40 probes: {nb} TE x40" in out
    assert "round trip median 0.250 ms" in out and "gap between sends 5.000..5.000 ms" in out


def test_the_probe_check_fails_when_probes_expire_beyond_the_first_hop(G, monkeypatch, capsys):
    hops = I.metric_hops(G, "KSCY", "CHIN")
    far = next(v for v in G if v != "KSCY" and not G.has_edge("KSCY", v))
    monkeypatch.setattr(I.subprocess, "run",
                        fake_prober(G, "KSCY", "CHIN", {hops: ("R", "CHIN"), 1: ("TE", far)}))
    assert I.probe_check(G, "KSCY", "CHIN") == 1
    assert "FAIL: expected every probe to expire at a neighbour of KSCY" in capsys.readouterr().out

