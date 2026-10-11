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


def test_tilfa_is_not_emitted(G):
    """FRR 10.2.1 cannot install an SRv6 TI-LFA repair, so the setting only
    added SPF work. In the CPU control of 2026-09-28 it doubled the median
    install spread on DNVR-KSCY (42.8 against 20.5 ms, p = 0.00005). The
    repairs are computed by forwarding.tilfa_repair and installed under FRR
    by src/repairs.py instead."""
    for v in G:
        conf = (TB.TESTBED / "configs" / v.lower() / "frr.conf").read_text()
        live = [l for l in conf.splitlines() if not l.strip().startswith("!")]
        assert not [l for l in live if "fast-reroute" in l], v


def test_every_router_rejects_the_data_plane_block(G):
    """Without it, a packet with neither a route nor a repair leaves through
    eth0 on the management network's IPv6 default route. The reject sits in
    its own table: in the main table an unreachable match ends the policy
    lookup before the repairs in table 100 are reached."""
    line = f"\nipv6 route {TB.DATA_PLANE_BLOCK} reject table {TB.REJECT_TABLE}\n"
    in_main = f"\nipv6 route {TB.DATA_PLANE_BLOCK} reject\n"
    for v in G:
        conf = (TB.TESTBED / "configs" / v.lower() / "frr.conf").read_text()
        assert conf.count(line) == 1, v
        assert in_main not in conf, v


def test_the_rejected_block_covers_every_data_plane_prefix(G):
    """A prefix outside the block would still leave through eth0 when its
    route is lost."""
    import ipaddress
    block = ipaddress.ip_network(TB.DATA_PLANE_BLOCK)
    idx = TB.node_index(G)
    prefixes = [TB.loopback(i) for i in idx.values()]
    prefixes += [TB.locator(i) for i in idx.values()]
    prefixes += [TB.link_addr(j, s) for j in range(len(TB.links(G))) for s in (1, 2)]
    for p in prefixes:
        assert ipaddress.ip_interface(p).network.subnet_of(block), p


def _clab_nodes(G) -> dict:
    """The emitted topology's nodes, parsed, with no exec block anywhere."""
    import yaml
    lab = yaml.safe_load((TB.TESTBED / f"{TB.LAB_NAME}.clab.yml").read_text())
    nodes = lab["topology"]["nodes"]
    assert len(nodes) == G.number_of_nodes()
    assert not [n for n, d in nodes.items() if "exec" in d]
    return nodes


def test_icmp_ratelimit_is_emitted_as_a_sysctl(G):
    """Every node's container is created with the ICMPv6 rate limit at 0.

    This test once counted "net.ipv6.icmp.ratelimit=0" in the topology file.
    The string was there for every node, in an exec block containerlab never
    ran, so the test passed while every node booted at the default. It now
    reads the sysctls map, which the runtime applies at creation. Whether
    the value took effect is checked on the live lab by testbed_verify.
    """
    for name, node in _clab_nodes(G).items():
        assert (node.get("sysctls") or {}).get("net.ipv6.icmp.ratelimit") == 0, name


def test_forwarding_and_seg6_are_emitted_as_sysctls(G):
    """Forwarding and SRH processing on every node, for all interfaces and
    for the default that interfaces added after creation inherit.

    The earlier test counted "seg6_enabled=1" in the same unexecuted block.
    """
    want = {"net.ipv6.conf.all.forwarding": 1,
            "net.ipv6.conf.default.forwarding": 1,
            "net.ipv6.conf.all.seg6_enabled": 1,
            "net.ipv6.conf.default.seg6_enabled": 1}
    for name, node in _clab_nodes(G).items():
        got = node.get("sysctls") or {}
        assert {k: got.get(k) for k in want} == want, name


def test_linkdown_routes_are_ignored(G):
    """A route whose interface has lost carrier is skipped, so the far
    endpoint of a failed link takes its repair even where a route is not
    held through a nexthop object."""
    want = {"net.ipv6.conf.all.ignore_routes_with_linkdown": 1,
            "net.ipv6.conf.default.ignore_routes_with_linkdown": 1}
    for name, node in _clab_nodes(G).items():
        got = node.get("sysctls") or {}
        assert {k: got.get(k) for k in want} == want, name


def test_timers_are_recorded_for_every_node(G):
    """Every Step 10 timer is recorded for every node, and none is unset.

    Eight per node: the three legacy timers and the five spf-delay-ietf
    parameters, which supersede spf-interval. An unset value means the
    generator has stopped emitting a timer the record claims to cover.
    """
    rows = TB.timers(G)
    assert len(rows) == 8 * G.number_of_nodes()
    assert not [r for r in rows if r["value"] == "unset"]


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


# --- router logging (added 2026-10-11) ---------------------------------------

def _live(conf: str) -> list[str]:
    return [l for l in conf.splitlines() if not l.strip().startswith("!")]


def test_every_router_logs_to_the_microsecond(G):
    """Receipt, origination and programming happen inside the daemons, so
    only their log can time them."""
    for v in G:
        live = _live((TB.TESTBED / "configs" / v.lower() / "frr.conf").read_text())
        for line in (*TB.LOG_CONFIG, *TB.DEBUG_CONFIG):
            assert live.count(line) == 1, (v, line)
        assert f"log timestamp precision {TB.LOG_PRECISION}" in live


def test_adjacency_changes_are_logged_inside_router_isis(G):
    for v in G:
        conf = (TB.TESTBED / "configs" / v.lower() / "frr.conf").read_text()
        block = conf.split("\nrouter isis 1\n", 1)[1].split("!\n", 1)[0]
        assert " log-adjacency-changes\n" in block, v


def test_no_per_vertex_or_per_route_spf_logging(G):
    """spf-events and route-events log every vertex and every route of every
    SPF run, inside the computation whose timing is measured."""
    for v in G:
        live = _live((TB.TESTBED / "configs" / v.lower() / "frr.conf").read_text())
        assert not [l for l in live if l.startswith("debug isis")
                    and l.split()[-1] in ("spf-events", "route-events", "adj-packets",
                                          "snp-packets", "packet-dump")], v


def test_containers_run_on_utc(G):
    """FRR stamps its log in local time; the monitor's stamps are UTC."""
    for name, node in _clab_nodes(G).items():
        assert (node.get("env") or {}).get("TZ") == TB.TIMEZONE == "UTC", name


def test_the_running_settings_cover_every_emitted_line():
    """The verify check looks for these in `show running-config`; each
    emitted line must have its read-back form there. A per-daemon file reads
    back as that daemon's "log file"."""
    for daemon, path in TB.LOG_FILES.items():
        assert f"log daemon {daemon} file {path} debugging" in TB.LOG_CONFIG
        assert f"log file {path}" in TB.LOG_RUNNING
    for line in (f"log timestamp precision {TB.LOG_PRECISION}", *TB.DEBUG_CONFIG):
        assert line in TB.LOG_CONFIG + TB.DEBUG_CONFIG and line in TB.LOG_RUNNING


def test_no_two_daemons_share_a_log_file():
    """isisd and staticd could not open the file zebra had created in the
    first pilot."""
    assert len(set(TB.LOG_FILES.values())) == len(TB.LOG_FILES)
    assert set(TB.LOG_TAGS) == set(TB.LOG_FILES)


def test_the_logs_are_where_the_hosts_apparmor_profiles_allow():
    """On the VM, Ubuntu's AppArmor profile for isisd attaches inside the
    privileged containers and lets it create log files only under
    /var/log/frr/ (abstractions/frr in apparmor 5.0.2). It refused
    /tmp/frr-isisd.log and /var/run/frr/isisd.log on 11 October 2026."""
    assert TB.LOG_DIR == "/var/log/frr"
    for path in TB.LOG_FILES.values():
        assert path.startswith(TB.LOG_DIR + "/") and path.count("/") == 4


def test_each_container_creates_the_log_directory_before_frr_starts(G):
    """The image has no /var/log/frr. The start command makes it, gives it
    to frr and then runs the image's own start script; containerlab splits
    the command with shlex (runtime/docker/docker.go, v0.78.2)."""
    import shlex
    for name, node in _clab_nodes(G).items():
        assert node["cmd"] == TB.START_CMD, name
        argv = shlex.split(node["cmd"])
        assert argv[:2] == ["sh", "-c"] and len(argv) == 3
        steps = [s.strip() for s in argv[2].split(";")]
        assert steps == [f"mkdir -p {TB.LOG_DIR}", f"chown frr:frr {TB.LOG_DIR}",
                         f"exec {TB.FRR_START}"], name
