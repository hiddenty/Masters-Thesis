"""
Objective 3, Phase 1 — generate the testbed from the frozen specification.

The single most serious threat to this objective is that the emulated network
and the analytical network are not the same graph. A metric typed by hand, a
link omitted, an interface attached to the wrong node: each produces a testbed
that runs perfectly and measures something else. The superseded 21.4% figure
came from exactly this kind of divergence, in metrics rather than adjacency.

Nothing here is hand-written. The Containerlab topology, the FRR
configurations, the addressing plan and the IS-IS metrics are all emitted from
spec/topology.yaml, and `parse_clab` reads the generated files back and rebuilds
the graph so that equality with load_graph() can be asserted rather than
assumed.

    python src/testbed.py            emit into testbed/
    python src/testbed.py --check    round-trip only

Addressing plan, derived from the sorted node order so that the reverse mapping
from a next-hop address to a router name is total:

    loopback        fc00:aaaa::<i>/128        i = 1..11
    SRv6 locator    fc00:0:<i>::/48
    link j, side s  fc00:bbbb:<j>::<s>/64     j = 0..13, s in {1,2}
    IS-IS NET       49.0001.0000.0000.<i>.00

Every data-plane address lies inside DATA_PLANE_BLOCK (fc00::/16), and every
router rejects that block from REJECT_TABLE, which its policy rules consult
after the TI-LFA repairs (src/repairs.py) and before the main table's
default route. A router that loses its route to a data-plane prefix, as a PLR
does when its link fails, takes the repair; a packet with no repair dies at
the router with an ICMPv6 Destination Unreachable instead of following the
management network's IPv6 default route out eth0.

    testbed/repairs/<node>.sh    each router's repairs, emitted here and
                                 installed by `python src/repairs.py --install`

Every router's zebra and isisd log to their own files (LOG_FILES) with
microsecond timestamps: isisd's LSP receipt, transmission and regeneration,
its regeneration scheduling and adjacency changes, and zebra's dataplane
requests and results. These are the receipt, origination and programming
events the kernel capture cannot see. The containers run with TZ=UTC, so
the logs' local-time stamps are UTC like the monitor's. src/campaign.py
copies each episode's part of every log to capture/<failure>/<trial>.frr and
src/router_log.py parses it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import networkx as nx

import topology as T

ROOT = Path(__file__).resolve().parent.parent
TESTBED = ROOT / "testbed"

FRR_IMAGE = "quay.io/frrouting/frr:10.2.1"
LAB_NAME = "abilene-srv6"

# Every data-plane address in the plan above lies inside this block, and each
# router rejects it, so no data-plane packet can leave through eth0. The reject
# sits in its own table: a lookup that lands on an unreachable route ends rule
# processing, so in the main table it would hide the repairs (src/repairs.py).
DATA_PLANE_BLOCK = "fc00::/16"
REJECT_TABLE = 200

# Router logging, one file per daemon, in /var/log/frr. The VM (Ubuntu
# 26.04, apparmor 5.0.2-0ubuntu1~26.04.1) loads AppArmor profiles for isisd,
# staticd and other FRR daemons, though not for zebra, mgmtd or watchfrr. The
# containers run privileged, so Docker applies no profile of its own, and the
# host's profile attaches to /usr/lib/frr/isisd by path inside every
# container (isisd's label: "isisd (enforce)"; zebra's: "unconfined"). The
# profiles' shared FRR rules (abstractions/frr) let a daemon create log
# files only under /var/log/frr/; under /run/frr they allow just the pid
# file, the vty socket and two sockets. So isisd's log opens in /tmp and
# /var/run/frr were refused (dmesg, 11 October 2026: apparmor="DENIED"
# operation="mknod" profile="isisd" name="/tmp/frr-isisd.log") while zebra's
# succeeded. The image has no /var/log/frr, so each container's start
# command creates it for frr before FRR starts (START_CMD). The debug set is
# the smallest that records receipt, origination and programming:
# spf-events and route-events stay off, since they log every vertex and
# every route of every SPF run, inside the computation whose timing is being
# measured.
LOG_DIR = "/var/log/frr"
LOG_FILES = {"zebra": f"{LOG_DIR}/zebra.log", "isisd": f"{LOG_DIR}/isisd.log"}
# The image's own command (CMD of quay.io/frrouting/frr, docker/alpine in the
# FRR tree), run after the log directory exists. A failed mkdir or chown
# must not keep FRR from starting, hence ';' rather than '&&'.
FRR_START = "/usr/lib/frr/docker-start"
START_CMD = f"sh -c 'mkdir -p {LOG_DIR}; chown frr:frr {LOG_DIR}; exec {FRR_START}'"
LOG_TAGS = {"zebra": "ZEBRA", "isisd": "ISIS"}     # each daemon's line prefix
LOG_PRECISION = 6
LOG_CONFIG = (*(f"log daemon {d} file {f} debugging" for d, f in LOG_FILES.items()),
              f"log timestamp precision {LOG_PRECISION}")
DEBUG_CONFIG = ("debug isis update-packets",   # Rcvd / Sending / Refreshed our LSP
                "debug isis lsp-sched",        # regeneration scheduling, instability timer
                "debug isis events",           # circuit and adjacency events
                "debug zebra dplane detailed")  # route requests to the kernel, results
# How the same settings read back from `show running-config`: each daemon
# shows its own file as "log file", without the level when it is the default
# (debugging).
LOG_RUNNING = (*(f"log file {f}" for f in LOG_FILES.values()),
               f"log timestamp precision {LOG_PRECISION}",
               *DEBUG_CONFIG, " log-adjacency-changes")
TIMEZONE = "UTC"


# --- addressing ------------------------------------------------------------

def node_index(G) -> dict[str, int]:
    return {v: i for i, v in enumerate(sorted(G.nodes()), start=1)}


def links(G) -> list[tuple[str, str]]:
    """Deterministic link order, so addresses are stable across regeneration."""
    return sorted(tuple(sorted(e)) for e in G.edges())


def loopback(i: int) -> str:
    return f"fc00:aaaa::{i}/128"


def locator(i: int) -> str:
    return f"fc00:0:{i}::/48"


def link_addr(j: int, side: int) -> str:
    return f"fc00:bbbb:{j}::{side}/64"


def isis_net(i: int) -> str:
    return f"49.0001.0000.0000.{i:04d}.00"


def interface_map(G) -> dict[str, dict[str, str]]:
    """Per node: interface name -> peer node name."""
    out: dict[str, dict[str, str]] = {v: {} for v in G}
    for j, (a, b) in enumerate(links(G)):
        out[a][f"eth{j + 1}"] = b
        out[b][f"eth{j + 1}"] = a
    return out


def address_to_node(G) -> dict[str, str]:
    """Reverse map for Step 14: a next-hop address to the router that owns it."""
    idx = node_index(G)
    out = {}
    for v, i in idx.items():
        out[loopback(i).split("/")[0]] = v
    for j, (a, b) in enumerate(links(G)):
        out[link_addr(j, 1).split("/")[0]] = a
        out[link_addr(j, 2).split("/")[0]] = b
    return out


# --- emission --------------------------------------------------------------

def clab_topology(G) -> str:
    idx = node_index(G)
    lines = [f"# GENERATED from spec/topology.yaml — do not edit by hand.",
             f"# spec_sha256: {T.spec_hash()}",
             f"name: {LAB_NAME}", "",
             "topology:", "  nodes:"]
    for v in sorted(G):
        lines += [f"    {v.lower()}:",
                  f"      kind: linux",
                  f"      image: {FRR_IMAGE}",
                  f"      # the log directory the host's AppArmor profiles allow, then FRR",
                  f"      cmd: \"{START_CMD}\"",
                  f"      binds:",
                  f"        - configs/{v.lower()}/daemons:/etc/frr/daemons",
                  f"        - configs/{v.lower()}/frr.conf:/etc/frr/frr.conf",
                  f"      env:",
                  f"        TZ: {TIMEZONE}",
                  f"      sysctls:",
                  f"        net.ipv6.conf.all.forwarding: 1",
                  f"        net.ipv6.conf.default.forwarding: 1",
                  f"        net.ipv6.conf.all.seg6_enabled: 1",
                  f"        net.ipv6.conf.default.seg6_enabled: 1",
                  f"        net.ipv6.conf.all.ignore_routes_with_linkdown: 1",
                  f"        net.ipv6.conf.default.ignore_routes_with_linkdown: 1",
                  f"        net.ipv6.icmp.ratelimit: 0"]
    lines += ["", "  links:"]
    for j, (a, b) in enumerate(links(G)):
        lines.append(f"    - endpoints: [\"{a.lower()}:eth{j + 1}\", "
                     f"\"{b.lower()}:eth{j + 1}\"]"
                     f"   # {a}-{b} metric {G[a][b]['weight']}")
    return "\n".join(lines) + "\n"


def frr_config(G, v: str) -> str:
    idx = node_index(G)
    i = idx[v]
    ifaces = interface_map(G)[v]
    lk = {tuple(sorted(e)): j for j, e in enumerate(links(G))}

    out = [f"! GENERATED from spec/topology.yaml — do not edit by hand.",
           f"! spec_sha256: {T.spec_hash()}",
           f"! node {v}, index {i}",
           "frr defaults traditional",
           f"hostname {v.lower()}",
           "!",
           "! Router logging: receipt, transmission and regeneration of LSPs,",
           "! regeneration scheduling and adjacency changes from isisd, and",
           "! zebra's requests to the kernel and their results, stamped to the",
           "! microsecond. Copied per episode by src/campaign.py and parsed by",
           "! src/router_log.py.",
           *LOG_CONFIG,
           *DEBUG_CONFIG,
           "!",
           "interface lo",
           f" ipv6 address {loopback(i)}",
           " ipv6 router isis 1",
           " isis passive",
           " ! Zero so that the observed path cost to a loopback equals the",
           " ! model's router-to-router cost. FRR's default of 10 would add a",
           " ! constant offset the analytical graph has no counterpart for.",
           " isis metric 0",
           "!"]

    for ifname, peer in sorted(ifaces.items()):
        j = lk[tuple(sorted((v, peer)))]
        side = 1 if sorted((v, peer))[0] == v else 2
        metric = G[v][peer]["weight"]
        out += [f"interface {ifname}",
                f" description to {peer}",
                f" ipv6 address {link_addr(j, side)}",
                f" ipv6 router isis 1",
                f" isis circuit-type level-2-only",
                f" isis network point-to-point",
                f" isis metric {metric}",
                "!"]

    out += ["! Data-plane catch-all, in its own table. Policy rules installed by",
            "! src/repairs.py consult the main table, then the TI-LFA repairs,",
            "! then this table, so a packet with neither a route nor a repair",
            "! dies here instead of leaving through eth0 on the management",
            "! network's IPv6 default route. In the main table it would end the",
            "! lookup before the repairs were reached.",
            f"ipv6 route {DATA_PLANE_BLOCK} reject table {REJECT_TABLE}",
            "!"]

    out += ["segment-routing",
            " srv6",
            "  locators",
            f"   locator MAIN",
            f"    prefix {locator(i)} block-len 32 node-len 16 func-bits 16",
            "  exit",
            " exit",
            "exit",
            "!",
            "router isis 1",
            f" net {isis_net(i)}",
            " is-type level-2-only",
            " metric-style wide",
            " log-adjacency-changes",
            " segment-routing srv6",
            "  locator MAIN",
            " exit",
            "!",
            "! Timers minimised so that batching does not dominate the measured",
            "! gap. Recorded by src/testbed.py --timers; see Step 10.",
            " lsp-gen-interval 1",
            " lsp-refresh-interval 900",
            " spf-interval 1",
            " spf-delay-ietf init-delay 0 short-delay 0 long-delay 0 holddown 0 time-to-learn 0",
            "!",
            "! Microloop avoidance MUST remain disabled: RFC 8333 local delay",
            "! and RFC 6976 ordered FIB both suppress the phenomenon under study.",
            "! No 'microloop avoidance' or 'delay' stanza is emitted here, and",
            "! Step 11 verifies absence on the running daemon.",
            "!",
            "line vty",
            "!"]
    return "\n".join(out) + "\n"


DAEMONS = """zebra=yes
isisd=yes
staticd=yes
bgpd=no
ospfd=no
ospf6d=no
ripd=no
ripngd=no
pimd=no
"""


def emit(G) -> list[Path]:
    TESTBED.mkdir(exist_ok=True)
    written = []
    p = TESTBED / f"{LAB_NAME}.clab.yml"
    p.write_text(clab_topology(G))
    written.append(p)
    for v in sorted(G):
        d = TESTBED / "configs" / v.lower()
        d.mkdir(parents=True, exist_ok=True)
        (d / "frr.conf").write_text(frr_config(G, v))
        (d / "daemons").write_text(DAEMONS)
        written += [d / "frr.conf", d / "daemons"]
    import repairs as R                 # here: repairs imports this module
    written += R.emit(G)
    return written


# --- Step 5: the round trip ------------------------------------------------

def parse_clab() -> nx.Graph:
    """Rebuild the graph from the GENERATED files, not from the spec.

    Adjacency comes from the Containerlab link list; metrics come from the FRR
    interface stanzas. Both must be read back, because a generator that emitted
    a correct topology and wrong metrics would otherwise pass.
    """
    import re
    import yaml

    lab = yaml.safe_load((TESTBED / f"{LAB_NAME}.clab.yml").read_text())
    G = nx.Graph()
    endpoints = []
    for link in lab["topology"]["links"]:
        (a, ai), (b, bi) = (e.split(":") for e in link["endpoints"])
        endpoints.append((a, ai, b, bi))
        G.add_edge(a.upper(), b.upper())

    for a, ai, b, bi in endpoints:
        conf = (TESTBED / "configs" / a / "frr.conf").read_text()
        block = re.search(rf"interface {ai}\n(.*?)\n!", conf, re.S)
        if not block:
            raise ValueError(f"no interface {ai} stanza in {a}/frr.conf")
        m = re.search(r"isis metric (\d+)", block.group(1))
        if not m:
            raise ValueError(f"no metric on {a}:{ai}")
        metric = int(m.group(1))

        peer_conf = (TESTBED / "configs" / b / "frr.conf").read_text()
        peer_block = re.search(rf"interface {bi}\n(.*?)\n!", peer_conf, re.S)
        peer_metric = int(re.search(r"isis metric (\d+)",
                                    peer_block.group(1)).group(1))
        if metric != peer_metric:
            raise ValueError(f"asymmetric metric on {a}-{b}: "
                             f"{metric} vs {peer_metric}")
        G[a.upper()][b.upper()]["weight"] = metric
    return G


def round_trip_problems() -> list[str]:
    """Always returns a list. A checker that raises on the condition it exists
    to detect is harder to use than one that reports it."""
    G = T.load_graph()
    try:
        H = parse_clab()
    except (ValueError, KeyError, OSError) as exc:
        return [f"generated files unreadable or inconsistent: {exc}"]
    out = []
    if set(G) != set(H):
        out.append(f"node sets differ: {set(G) ^ set(H)}")
    if set(map(frozenset, G.edges())) != set(map(frozenset, H.edges())):
        out.append("edge sets differ")
    for a, b in G.edges():
        if H.has_edge(a, b) and G[a][b]["weight"] != H[a][b]["weight"]:
            out.append(f"metric {a}-{b}: {G[a][b]['weight']} != {H[a][b]['weight']}")
    return out


def timers(G) -> list[dict]:
    """Step 10: every timer that affects the measured gap, recorded."""
    import re
    rows = []
    for v in sorted(G):
        conf = (TESTBED / "configs" / v.lower() / "frr.conf").read_text()
        for name in ("lsp-gen-interval", "lsp-refresh-interval", "spf-interval"):
            m = re.search(rf"{name} (\S+)", conf)
            rows.append({"node": v, "timer": name,
                         "value": m.group(1) if m else "unset"})
        for name in ("init-delay", "short-delay", "long-delay", "holddown",
                     "time-to-learn"):
            m = re.search(rf"spf-delay-ietf\b.*?\b{name} (\S+)", conf)
            rows.append({"node": v, "timer": f"spf-delay-ietf {name}",
                         "value": m.group(1) if m else "unset"})
    return rows


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(
        prog="testbed.py",
        description="Emit the testbed from the frozen specification into testbed/, "
                    "then check the round trip.")
    ap.add_argument("--check", action="store_true",
                    help="round-trip check only; write nothing")
    check_only = ap.parse_args().check
    G = T.load_graph()

    if not check_only:
        written = emit(G)
        print(f"\n  emitted {len(written)} files into testbed/")
        print(f"    {LAB_NAME}.clab.yml   {G.number_of_nodes()} nodes, "
              f"{G.number_of_edges()} links")
        print(f"    configs/<node>/frr.conf, daemons")
        print(f"    repairs/<node>.sh   TI-LFA repairs, installed with "
              f"src/repairs.py --install")

    print(f"\n  Step 5 — round trip against the frozen specification\n")
    problems = round_trip_problems()
    H = parse_clab()
    print(f"    nodes    {H.number_of_nodes()}  match: "
          f"{set(H) == set(G)}")
    print(f"    links    {H.number_of_edges()}  match: "
          f"{set(map(frozenset, H.edges())) == set(map(frozenset, G.edges()))}")
    print(f"    metrics  read back from the FRR interface stanzas, "
          f"symmetric on every link")
    print(f"    verdict  {'the emulated graph IS the analytical graph' if not problems else 'DIVERGENT'}")

    if not check_only:
        print(f"\n  Step 10 — timers recorded\n")
        for r in timers(G)[:3]:
            print(f"    {r['node']:6}{r['timer']:24}{r['value']}")
        print(f"    ... {len(timers(G))} entries, all nodes")

    for p in problems:
        print(f"  FAIL  {p}")
    print()
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
