"""Parse ip-monitor captures (capture/<failure>/<trial>.log) into events,
t0 and per-(node, prefix) install times, and compute trace-derived exposure.

Line format (one netlink message per line, node-prefixed by the harness):

  DNVR    [2026-09-25T18:44:27.298139] fc00:0:6::/48 nhid 31 via fe80::a8c1:abff:fee9:34bd dev eth7 proto isis metric 20 pref medium
  DNVR    [2026-09-25T18:44:27.169754] Deleted fc00:bbbb:5::/64 dev eth6 proto kernel metric 256 pref medium

Parse contract
  R1  Every line is classified: event, continuation (node prefix but no
      timestamp: a multipath route's next hops, or the monitor's first line,
      "#!monitor sched=<how>", which is also kept per node in
      Parse.monitor), blank, or unparsed. lines == the sum of the four.
  R2  Timestamps are the container's UTC wall clock at print time (iproute2
      print_timestamp calls gettimeofday). Stored as integer microseconds
      since the epoch; only differences are used.
  R3  t0 is the first Deleted event at the failing node on the failed iface.
  R4  A programming event for prefix p at node v is a post-t0 event at v
      that is not a deletion, sits in the main table and has proto isis.
      (Until 2026-10-11 every such event counted as an install.)
  R4a The installation of chain locator p at v, theta_{v,d}, is v's first
      programming event for p whose interface is v's interface to its
      post-failure next hop towards d (specification, Table 1 and A9). Other
      programming events for p at v are reported, not counted: through the
      pre-failure interface they re-program the old next hop; through any
      third interface they are a next hop the model does not have. Only
      routers whose next hop towards d changes are expected to install.
  R5  The failed link's own subnet is never an install. An IS-IS re-add of
      it within 100 ms of t0 is reported as carryover: isisd holds LSP
      regeneration for 100 ms after a topology change (the instability
      timer in isis_lsp.c), so no SPF reflecting the failure can have run
      that early, and the route must predate t0.
  R6  (revised 2026-10-11) A router's installation time theta_v is its
      earliest R4a installation over the chain locators whose next hop
      changes at it; the spread of its R4a times is the per-route test of
      A8. The earlier first-locator time, the earliest R4 event anywhere in
      the locator block, is kept for the September scripts as
      first_locator_times.
  R7  Repeat installs of one prefix at one node are kept and reported.

Exposure (segment_exposure) walks the mixed forwarding state between
consecutive installs: a router uses its post-failure next hop from its
install time onward and its pre-failure one before that; a pre-failure hop
across the failed link is a drop. It is deliberately independent of the O2
loop-map code so that each can check the other.

Usage:
  python capture_parse.py capture/DNVR-KSCY/000.log --failing-node DNVR --failed-iface eth6
"""
from __future__ import annotations

import argparse
import ipaddress
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
ONE_US = timedelta(microseconds=1)

LINE_RE = re.compile(
    r"^(?P<node>[A-Z]{4})\s+"
    r"(?:\[(?P<ts>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6})\]\s*)?"
    r"(?P<body>.*)$"
)
ROUTE_TYPES = {"unicast", "local", "anycast", "multicast", "broadcast",
               "unreachable", "blackhole", "prohibit", "throw", "nat"}
KEYS = {"nhid", "via", "dev", "proto", "table", "metric", "pref", "src"}


@dataclass
class Event:
    lineno: int
    node: str
    t_us: int
    deleted: bool
    rtype: str | None
    prefix: ipaddress.IPv6Network
    attrs: dict = field(default_factory=dict)
    raw: str = ""

    @property
    def dev(self):
        return self.attrs.get("dev")

    @property
    def proto(self):
        return self.attrs.get("proto")

    @property
    def table(self):
        return self.attrs.get("table", "main")


@dataclass
class Parse:
    n_lines: int
    events: list
    continuations: list
    blanks: list
    unparsed: list
    monitor: dict = field(default_factory=dict)    # node -> its monitor's scheduling

    def balanced(self):
        return self.n_lines == (len(self.events) + len(self.continuations)
                                + len(self.blanks) + len(self.unparsed))


def ts_to_us(ts):
    dt = datetime.strptime(ts, "%Y-%m-%dT%H:%M:%S.%f").replace(tzinfo=timezone.utc)
    return (dt - EPOCH) // ONE_US


def fmt_ms(us):
    """Exact integer microseconds rendered as milliseconds with 3 decimals."""
    sign = "-" if us < 0 else ""
    us = abs(us)
    return f"{sign}{us // 1000}.{us % 1000:03d}"


def _parse_body(lineno, node, t_us, body, raw):
    tokens = body.split()
    if not tokens:
        return None
    deleted = tokens[0] == "Deleted"
    if deleted:
        tokens = tokens[1:]
    rtype = None
    if tokens and tokens[0] in ROUTE_TYPES:
        rtype = tokens.pop(0)
    if not tokens:
        return None
    ptok = tokens.pop(0)
    try:
        prefix = ipaddress.IPv6Network("::/0" if ptok == "default" else ptok, strict=False)
    except ValueError:
        return None
    attrs, extra, i = {}, [], 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "encap":
            j = i + 1
            while j < len(tokens) and tokens[j] not in KEYS:
                j += 1
            attrs["encap"] = " ".join(tokens[i + 1:j])
            i = j
        elif tok in KEYS and i + 1 < len(tokens):
            attrs[tok] = tokens[i + 1]
            i += 2
        else:
            extra.append(tok)
            i += 1
    if extra:
        attrs["extra"] = " ".join(extra)
    return Event(lineno, node, t_us, deleted, rtype, prefix, attrs, raw)


MONITOR_MARK = "#!monitor sched="       # instrument.PY_MONITOR's first line


def parse_lines(lines):
    events, conts, blanks, bad = [], [], [], []
    monitor = {}
    n = 0
    for n, raw in enumerate(lines, 1):
        line = raw.rstrip("\n")
        if not line.strip():
            blanks.append((n, line))
            continue
        m = LINE_RE.match(line)
        if m is None:
            bad.append((n, line))
            continue
        if m["ts"] is None:
            conts.append((n, line))
            if m["body"].startswith(MONITOR_MARK):
                monitor[m["node"]] = m["body"][len(MONITOR_MARK):].strip()
            continue
        ev = _parse_body(n, m["node"], ts_to_us(m["ts"]), m["body"], line)
        if ev is None:
            bad.append((n, line))
        else:
            events.append(ev)
    return Parse(n, events, conts, blanks, bad, monitor)


def by_time(events):
    return sorted(events, key=lambda e: (e.t_us, e.lineno))


def find_t0(events, failing_node, failed_iface):
    for ev in by_time(events):
        if ev.node == failing_node and ev.deleted and ev.dev == failed_iface:
            return ev
    raise ValueError(f"no deletion on {failing_node} {failed_iface}")


def failed_subnet(events, t0, failing_node, failed_iface, window_us=50_000):
    """The connected, non-link-local prefix deleted on the failed iface at t0."""
    for ev in by_time(events):
        if (ev.node == failing_node and ev.deleted and ev.dev == failed_iface
                and ev.proto == "kernel" and ev.table == "main"
                and not ev.prefix.is_link_local
                and t0.t_us <= ev.t_us <= t0.t_us + window_us):
            return ev.prefix
    return None


def installs(events, t0_us, exclude=()):
    """(node, prefix) -> post-t0 installs in time order (R4, R5)."""
    excluded = set(exclude)
    out = {}
    for ev in by_time(events):
        if (ev.t_us <= t0_us or ev.deleted or ev.table != "main"
                or ev.proto != "isis" or ev.prefix in excluded):
            continue
        out.setdefault((ev.node, ev.prefix), []).append(ev)
    return out


def chain_installs(events, t0_us, expected, pre_dev=None):
    """R4a: theta_{v,d} for every expected (node, prefix).

    expected maps (node, prefix) to the interface towards the node's
    post-failure next hop; pre_dev, when given, to the one towards its
    pre-failure next hop. Returns, per expected pair, the installing event
    (None if the trace has none) and the other programming events for that
    prefix at that node, split into re-programming of the old next hop,
    transient next hops, and repeats after the installation.
    """
    pre_dev = pre_dev or {}
    out = {}
    for key, dev in expected.items():
        node, prefix = key
        prefix = ipaddress.IPv6Network(prefix)
        evs = [ev for ev in by_time(events)
               if ev.node == node and ev.prefix == prefix and ev.t_us > t0_us
               and not ev.deleted and ev.table == "main" and ev.proto == "isis"]
        inst = next((ev for ev in evs if ev.dev == dev), None)
        rec = {"install": inst, "old": [], "transient": [], "after": []}
        for ev in evs:
            if ev is inst:
                continue
            if inst is not None and ev.t_us >= inst.t_us:
                rec["after"].append(ev)
            elif pre_dev.get(key) is not None and ev.dev == pre_dev[key]:
                rec["old"].append(ev)
            else:
                rec["transient"].append(ev)
        out[(node, prefix)] = rec
    return out


def installation_times(found):
    """R6: node -> (theta_v, spread in us, routes installed, routes expected)."""
    per = {}
    for (node, _), rec in found.items():
        per.setdefault(node, []).append(rec["install"].t_us if rec["install"] else None)
    out = {}
    for node, ts in per.items():
        got = [t for t in ts if t is not None]
        out[node] = (min(got) if got else None, max(got) - min(got) if got else None,
                     len(got), len(ts))
    return out


def first_locator_times(inst, locator_block="fc00:0::/32"):
    block = ipaddress.IPv6Network(locator_block)
    first = {}
    for (node, pfx), evs in inst.items():
        if pfx.subnet_of(block):
            t = evs[0].t_us
            if node not in first or t < first[node]:
                first[node] = t
    return first


def carryover(events, t0_us, subnet, horizon_us=100_000):
    """IS-IS re-adds of the failed subnet too early to be SPF output (R5)."""
    if subnet is None:
        return []
    return [ev for ev in by_time(events)
            if ev.prefix == subnet and t0_us < ev.t_us < t0_us + horizon_us
            and not ev.deleted and ev.proto == "isis" and ev.table == "main"]


def repeats(inst):
    return {k: v for k, v in inst.items() if len(v) > 1}


# --- exposure ------------------------------------------------------------

def next_hops(G, dst, weight):
    """Next hop of every node toward dst; raises on an equal-cost tie."""
    import networkx as nx
    dist, paths = nx.single_source_dijkstra(G, dst, weight=weight)
    nh = {dst: None}
    for v, path in paths.items():
        if v == dst:
            continue
        best = [u for u in G.neighbors(v) if dist[u] + G[v][u][weight] == dist[v]]
        if len(best) != 1:
            raise ValueError(f"equal-cost tie at {v} toward {dst}: {best}")
        nh[v] = path[-2]
    return nh


def _walk(src, dst, t, pre_nh, post_nh, t_install, failed):
    seen, v = [], src
    while v != dst:
        if v in seen:
            return "loop", tuple(seen[seen.index(v):])
        seen.append(v)
        ti = t_install.get(v)
        updated = ti is not None and ti <= t
        nh = post_nh[v] if updated else pre_nh[v]
        if not updated and frozenset((v, nh)) == failed:
            return "drop", v
        v = nh
    return "delivered", None


def segment_exposure(src, dst, pre_nh, post_nh, t_install, failed_edge, t0_us, t_end_us):
    """Loop and drop time for traffic src -> dst over [t0, t_end).

    t_install maps router -> install time (us) of the dst prefix. Every
    router whose pre and post next hops differ must have one.
    """
    failed = frozenset(failed_edge)
    changed = {v for v in pre_nh if v != dst and pre_nh[v] != post_nh[v]}
    missing = sorted(v for v in changed if t_install.get(v) is None)
    if missing:
        raise ValueError(f"next hop changes but no install in the trace: {missing}")
    cuts = sorted({t0_us, t_end_us}
                  | {t_install[v] for v in changed if t0_us < t_install[v] < t_end_us})
    spans = []
    for ta, tb in zip(cuts, cuts[1:]):
        kind, detail = _walk(src, dst, ta, pre_nh, post_nh, t_install, failed)
        if spans and spans[-1][0] == kind and spans[-1][1] == detail:
            spans[-1][3] = tb
        else:
            spans.append([kind, detail, ta, tb])
    loop_us = sum(tb - ta for k, _, ta, tb in spans if k == "loop")
    drop_us = sum(tb - ta for k, _, ta, tb in spans if k == "drop")
    return {"loop_us": loop_us, "drop_us": drop_us, "spans": [tuple(s) for s in spans]}


# --- CLI ------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("log")
    ap.add_argument("--failing-node", required=True)
    ap.add_argument("--failed-iface", required=True)
    ap.add_argument("--locator-block", default="fc00:0::/32")
    args = ap.parse_args(argv)

    with open(args.log) as fh:
        p = parse_lines(fh.readlines())
    print(f"lines {p.n_lines}  events {len(p.events)}  continuations {len(p.continuations)}"
          f"  blank {len(p.blanks)}  unparsed {len(p.unparsed)}  balanced {p.balanced()}")
    for n, line in p.continuations + p.unparsed:
        print(f"  line {n}: {line}")

    t0 = find_t0(p.events, args.failing_node, args.failed_iface)
    subnet = failed_subnet(p.events, t0, args.failing_node, args.failed_iface)
    inst = installs(p.events, t0.t_us, exclude=[subnet] if subnet else [])
    first = first_locator_times(inst, args.locator_block)
    print(f"t0 {t0.node} line {t0.lineno}  failed subnet {subnet}")

    print("first programming event in the locator block (R6 before 2026-10-11;"
          " theta_v is in src/episode_events.py), ms after t0:")
    for node, t in sorted(first.items(), key=lambda kv: kv[1]):
        print(f"  {node}  +{fmt_ms(t - t0.t_us)}")
    silent = sorted({e.node for e in p.events} - set(first))
    if silent:
        print(f"no locator install: {', '.join(silent)}")
    for ev in carryover(p.events, t0.t_us, subnet):
        print(f"carryover: {ev.node} +{fmt_ms(ev.t_us - t0.t_us)} {ev.prefix} dev {ev.dev}")
    for (node, pfx), evs in sorted(repeats(inst).items(), key=lambda kv: kv[0][0]):
        stamps = ", ".join(f"+{fmt_ms(e.t_us - t0.t_us)} {e.dev}" for e in evs)
        print(f"repeat: {node} {pfx}: {stamps}")
    return 0 if p.balanced() and not p.unparsed else 1


if __name__ == "__main__":
    sys.exit(main())
