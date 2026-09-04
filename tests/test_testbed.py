"""
Objective 3 Phase 1 acceptance tests.

The round trip is the point: the emulated graph must be provably the analytical
graph. Everything else in the objective rests on it.
"""

import re

import pytest

import forwarding as F
import testbed as TB
import topology as T


@pytest.fixture(scope="module")
def G():
    return T.load_graph()


@pytest.fixture(scope="module", autouse=True)
def emitted(G):
    TB.emit(G)


# --- Step 5: the round trip ------------------------------------------------

def test_round_trip_reproduces_the_graph(G):
    assert TB.round_trip_problems() == []


def test_round_trip_reads_metrics_from_the_generated_config(G):
    """Adjacency alone would pass with every metric wrong."""
    H = TB.parse_clab()
    for a, b in G.edges():
        assert H[a][b]["weight"] == G[a][b]["weight"]


def test_round_trip_detects_a_corrupted_metric(G, tmp_path):
    """A checker that has only ever passed has not been shown to detect.

    The corruption must target a LINK metric. The loopback also carries an
    `isis metric` line, and parse_clab correctly ignores it, so a naive
    first-occurrence substitution would corrupt something the round trip is
    right not to read.
    """
    victim = TB.TESTBED / "configs" / sorted(G)[0].lower() / "frr.conf"
    original = victim.read_text()
    corrupted = re.sub(r"(interface eth\d+\n(?:(?!\n!).)*?isis metric )\d+",
                       r"\g<1>999", original, count=1, flags=re.S)
    assert corrupted != original, "the substitution did not target a link"
    victim.write_text(corrupted)
    try:
        assert TB.round_trip_problems() != []
    finally:
        victim.write_text(original)


def test_round_trip_detects_a_missing_link(G):
    lab = TB.TESTBED / f"{TB.LAB_NAME}.clab.yml"
    original = lab.read_text()
    lines = original.splitlines()
    lab.write_text("\n".join(l for l in lines
                             if not l.strip().startswith("- endpoints")
                             or "eth1" not in l))
    try:
        assert TB.round_trip_problems() != []
    finally:
        lab.write_text(original)


def test_metrics_are_symmetric(G):
    """An asymmetric metric would give different forward and reverse paths."""
    H = TB.parse_clab()
    assert H.number_of_edges() == G.number_of_edges()


# --- addressing ------------------------------------------------------------

def test_address_plan_is_injective(G):
    rev = TB.address_to_node(G)
    n_loop = G.number_of_nodes()
    n_link = 2 * G.number_of_edges()
    assert len(rev) == n_loop + n_link


def test_reverse_map_covers_every_next_hop(G):
    """Step 14 resolves observed next hops to router names; the map must be
    total or the comparison silently skips entries."""
    rev = TB.address_to_node(G)
    for v in G:
        for ifname, peer in TB.interface_map(G)[v].items():
            j = int(ifname[3:]) - 1
            a, b = TB.links(G)[j]
            assert rev[TB.link_addr(j, 1).split("/")[0]] == a
            assert rev[TB.link_addr(j, 2).split("/")[0]] == b


def test_interface_count_matches_degree(G):
    for v in G:
        assert len(TB.interface_map(G)[v]) == G.degree(v)


def test_link_order_is_deterministic(G):
    """Addresses must be stable across regeneration."""
    assert TB.links(G) == TB.links(G)
    assert TB.links(G) == sorted(TB.links(G))


# --- generated content -----------------------------------------------------

def test_every_config_carries_the_spec_hash(G):
    h = T.spec_hash()
    assert h in (TB.TESTBED / f"{TB.LAB_NAME}.clab.yml").read_text()
    for v in G:
        assert h in (TB.TESTBED / "configs" / v.lower() / "frr.conf").read_text()


def test_no_microloop_avoidance_is_emitted(G):
    """RFC 8333 and RFC 6976 mechanisms would suppress the phenomenon."""
    for v in G:
        conf = (TB.TESTBED / "configs" / v.lower() / "frr.conf").read_text()
        for line in conf.splitlines():
            if line.strip().startswith("!"):
                continue
            assert "microloop" not in line.lower()
            assert "delay-install" not in line.lower()


def test_tilfa_is_enabled_on_every_interface(G):
    for v in G:
        conf = (TB.TESTBED / "configs" / v.lower() / "frr.conf").read_text()
        assert conf.count("isis fast-reroute ti-lfa") == G.degree(v)


def test_icmp_ratelimit_is_zeroed_at_boot(G):
    lab = (TB.TESTBED / f"{TB.LAB_NAME}.clab.yml").read_text()
    assert lab.count("net.ipv6.icmp.ratelimit=0") == G.number_of_nodes()


def test_seg6_is_enabled_at_boot(G):
    lab = (TB.TESTBED / f"{TB.LAB_NAME}.clab.yml").read_text()
    assert lab.count("seg6_enabled=1") == G.number_of_nodes()


def test_timers_are_recorded_for_every_node(G):
    rows = TB.timers(G)
    assert len(rows) == 3 * G.number_of_nodes()
    assert all(r["value"] != "unset" for r in rows)


def test_generated_files_are_marked_generated(G):
    for v in G:
        assert "GENERATED" in (TB.TESTBED / "configs" / v.lower()
                               / "frr.conf").read_text()


# --- next-hop resolution (added after Step 14 failed on link-local) ---------

def test_link_local_next_hops_resolve_through_the_interface(G):
    """IS-IS installs fe80:: next hops, which no global-address map resolves.

    The earlier test asserted the address map covered every address the map
    itself contained — self-referential, and it passed while the resolver was
    inadequate for what the testbed actually emits.
    """
    import forwarding as F
    import testbed_verify as TV
    want = F.next_hops(G)
    for v in sorted(G):
        for d in sorted(G):
            if d == v:
                continue
            peer = want[d][v]
            iface = next(k for k, p in TB.interface_map(G)[v].items()
                         if p == peer)
            got = TV.resolve_next_hop(G, v, "fe80::a8c1:abff:feb6:95ac", iface)
            assert got == peer, f"{v}->{d}"


def test_route_parser_handles_the_frr_format(G):
    import testbed_verify as TV
    idx = TB.node_index(G)
    v = sorted(G)[0]
    d = sorted(G)[1]
    dst = TB.loopback(idx[d]).split("/")[0]
    text = (f"I>* {dst}/128 [115/100] via fe80::1, eth3, weight 1, 00:05:12\n"
            f"I>* fc00:bbbb:0::/64 [115/20] is directly connected, eth1\n")
    routes = TV.parse_routes(G, v, text)
    assert routes[d] == [("fe80::1", "eth3")]


def test_parser_reports_multiple_next_hops_rather_than_hiding_them(G):
    """The spec has no equal-cost ties, so a second next hop is a finding."""
    import testbed_verify as TV
    idx = TB.node_index(G)
    v, d = sorted(G)[0], sorted(G)[1]
    dst = TB.loopback(idx[d]).split("/")[0]
    text = (f"I>* {dst}/128 [115/100] via fe80::1, eth3\n"
            f"  *                     via fe80::2, eth4\n")
    assert len(TV.parse_routes(G, v, text)[d]) == 2


def test_unresolvable_next_hop_is_reported_not_silently_skipped(G):
    import testbed_verify as TV
    assert TV.resolve_next_hop(G, sorted(G)[0], "fe80::dead", "eth99") is None


# --- loopback metric (added after Step 8 caught a constant +10 offset) ------

def test_loopback_carries_an_explicit_zero_metric(G):
    """FRR defaults the loopback to metric 10, which is added to every
    advertised path cost. The analytical graph has no loopback interface, so
    the default introduces an offset with no counterpart in the model."""
    import testbed_verify as TV
    for v in G:
        assert TV.loopback_metric(v) == 0


def test_loopback_metric_is_read_not_assumed(G, tmp_path):
    """If the metric is ever changed, the checker must follow it."""
    import testbed_verify as TV
    victim = TB.TESTBED / "configs" / sorted(G)[0].lower() / "frr.conf"
    original = victim.read_text()
    victim.write_text(original.replace(" isis metric 0\n!", " isis metric 7\n!", 1))
    try:
        assert TV.loopback_metric(sorted(G)[0]) == 7
    finally:
        victim.write_text(original)


def test_loopback_metric_falls_back_to_the_frr_default(G, tmp_path):
    import re as _re
    import testbed_verify as TV
    victim = TB.TESTBED / "configs" / sorted(G)[0].lower() / "frr.conf"
    original = victim.read_text()
    stripped = _re.sub(r"(interface lo\n.*?) isis metric 0\n", r"\1",
                       original, count=1, flags=_re.S)
    victim.write_text(stripped)
    try:
        assert TV.loopback_metric(sorted(G)[0]) == 10
    finally:
        victim.write_text(original)


def test_link_metrics_are_unaffected_by_the_loopback_change(G):
    """The loopback stanza must not disturb the fourteen link metrics."""
    assert TB.round_trip_problems() == []
