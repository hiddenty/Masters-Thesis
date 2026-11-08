"""
TI-LFA repairs for the testbed, computed here and installed in each router's
kernel, because FRR cannot install SRv6 TI-LFA repairs.

FRR 10.2.1 computes TI-LFA only with SR-MPLS enabled, and builds the repair as
an MPLS label stack (isisd/isis_lfa.c: isis_tilfa_check returns early unless
area->srdb.enabled; tilfa_compute_label_stack). The testbed runs SRv6 only. So
FRR keeps detection, flooding, SPF and route installation, and the repair is
supplied underneath it:

  table 100   each router's repairs, one per destination router, for the loss
              of the link it uses to reach that destination. The repair is the
              RFC 9855 post-convergence path from forwarding.tilfa_repair:
              a plain next hop when no segment is needed, otherwise an SRv6
              encapsulation towards the PQ node's decapsulation SID.
  End.DT6     each router's decapsulation SID, fc00:0:<i>:fff0::, on a dummy
              interface. It unwraps a repaired packet and forwards it on the
              main table. (A route through the loopback device would not do:
              Linux turns it into a reject route, fib6_is_reject.)
  End         each router's End SID, fc00:0:<i>:fff1::, on the same dummy
              interface (added 7 Nov 2026 for campaign 7): the middle SID of
              SR avoidance's two-SID temporary paths (src/srpaths.py). No
              repair uses it.
  rules       pref 100  main, ignoring a match on the default route
              pref 200  table 100, the repairs
              pref 300  table 200, the fc00::/16 reject FRR installs there
              pref 32766 main, as before, for management traffic

When a link fails, the kernel removes the routes over it at both ends (FRR
installs routes through nexthop objects, which Linux flushes on an
administrative down and on carrier loss), the next lookup misses in main, and
the packet takes the repair until IS-IS installs the post-convergence route in
main. Only the decapsulation SID is added to the main table.

Why not simpler. A repair in the main table: zebra treats it as a kernel
route, distance 0 against IS-IS's 115, selects it and withdraws its own route
from the kernel (lib/frrdistance.h, zebra/rt_netlink.c). The reject in the
main table: a lookup that lands on an unreachable route ends rule processing
(net/core/fib_rules.c), so table 100 would never be reached.

A link taken administratively down takes every route through it with it,
repairs included, so `install` is idempotent and runs before every episode.

    python src/repairs.py --install          install on the running lab
    python src/repairs.py --check            verify every router
    python src/repairs.py --show NODE        print a router's install script
    python src/repairs.py --demo LOSA-SNVA [--at SNVA]   live repair test
    python src/repairs.py --demo all         both endpoints of every failure
                                             chain traffic can reach (A5, A13);
                                             writes outputs/repair_demos.csv
"""

from __future__ import annotations

import ipaddress
import re
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

import forwarding as F
import testbed as TB
import topology as T

LAB = TB.LAB_NAME
REPAIR_TABLE = 100
REJECT_TABLE = TB.REJECT_TABLE
# (preference, table, extra selector), in lookup order
RULES = ((100, "main", "suppress_prefixlength 0"),
         (200, str(REPAIR_TABLE), ""),
         (300, str(REJECT_TABLE), ""))
# FRR allocates SID functions from the bottom (DNVR's End.X was fc00:0:3:3::
# in the 25 September pilot capture), so the top of the range stays clear.
DECAP_FUNCTION = "fff0"
END_FUNCTION = "fff1"
DUMMY = "rep0"
REPAIRS_DIR = TB.TESTBED / "repairs"
SUPPORTED = ("implicit", "pq_node")


# --- the repairs -----------------------------------------------------------

def decap_sid(i: int) -> str:
    """Router i's decapsulation SID, inside its own locator fc00:0:<i>::/48."""
    return f"fc00:0:{i}:{DECAP_FUNCTION}::"


def end_sid(i: int) -> str:
    """Router i's End SID, inside its own locator fc00:0:<i>::/48."""
    return f"fc00:0:{i}:{END_FUNCTION}::"


@lru_cache(maxsize=None)
def _repairs(spec_hash: str) -> dict[tuple[str, str], dict]:
    G = T.load_graph()
    pre = F.next_hops(G)
    out = {}
    for v in sorted(G):
        for d in sorted(G):
            if d == v:
                continue
            far = pre[d][v]
            s, t = sorted((v, far))
            r = F.tilfa_repair(G, T.post_failure(G, s, t), v, far, d)
            out[(v, d)] = {"failure": f"{s}-{t}", "protects": far,
                           "first_hop": r["first_hop"],
                           "segments": list(r["segments"]), "kind": r["kind"]}
    return out


def repairs(G=None) -> dict[tuple[str, str], dict]:
    """(router, destination) -> the repair for the loss of the router's link
    towards that destination. Computed for the frozen topology."""
    return _repairs(T.spec_hash())


def interface_to(G, v: str, peer: str) -> str:
    for ifname, p in TB.interface_map(G)[v].items():
        if p == peer:
            return ifname
    raise KeyError(f"{v} has no link to {peer}")


def peer_address(G, v: str, peer: str) -> str:
    """The peer's address on the link it shares with v, in the canonical form
    the kernel prints: link 0's fc00:bbbb:0::2 comes back as fc00:bbbb::2."""
    j = TB.links(G).index(tuple(sorted((v, peer))))
    side = 1 if sorted((v, peer))[0] == peer else 2
    return str(ipaddress.ip_address(TB.link_addr(j, side).split("/")[0]))


def _addr(text: str):
    try:
        return ipaddress.ip_address(text)
    except ValueError:
        return None


def route_via(line: str):
    m = re.search(r"\bvia (\S+)", line)
    return _addr(m.group(1)) if m else None


def route_segs(line: str) -> list:
    m = re.search(r"\bsegs \d+ \[ ([^\]]*?) \]", line)
    return [_addr(a) for a in m.group(1).split()] if m else []


def expected_routes(G, v: str) -> dict[str, dict]:
    """Prefix -> what table 100 must hold for it on router v."""
    idx = TB.node_index(G)
    out = {}
    for (u, d), r in sorted(repairs(G).items()):
        if u != v:
            continue
        if r["kind"] not in SUPPORTED:
            raise ValueError(f"{v} -> {d}: a {r['kind']} repair needs adjacency "
                             f"SIDs, which this installer does not build")
        want = {"dev": interface_to(G, v, r["first_hop"]),
                "first_hop": r["first_hop"], "destination": d}
        if r["segments"]:
            want["segs"] = decap_sid(idx[r["segments"][0]])
        else:
            want["via"] = peer_address(G, v, r["first_hop"])
        for prefix in (TB.locator(idx[d]), TB.loopback(idx[d])):
            out[str(ipaddress.ip_network(prefix))] = want
    return out


def route_command(prefix: str, want: dict) -> str:
    how = (f"encap seg6 mode encap segs {want['segs']} dev {want['dev']}"
           if "segs" in want else
           f"via {want['via']} dev {want['dev']} onlink")
    return f"ip -6 route replace {prefix} table {REPAIR_TABLE} {how}"


def install_script(G, v: str) -> str:
    """Idempotent: running it twice leaves the same state as running it once."""
    i = TB.node_index(G)[v]
    sid = decap_sid(i)
    decap = f"ip -6 route replace {sid}/128 encap seg6local action End.DT6 table 254"
    end = f"ip -6 route replace {end_sid(i)}/128 encap seg6local action End"
    lines = [
        "#!/bin/sh",
        "# GENERATED by src/repairs.py from spec/topology.yaml and",
        "# forwarding.tilfa_repair - do not edit by hand.",
        f"# spec_sha256: {T.spec_hash()}",
        f"# node {v}, index {i}: TI-LFA repairs (RFC 9855) installed under FRR,",
        "# which cannot install SRv6 repairs itself.",
        "set -e",
        f"ip link show {DUMMY} >/dev/null 2>&1 || ip link add {DUMMY} type dummy",
        f"ip link set {DUMMY} up",
        "# decapsulation SID, with per-SID counters where the kernel has them",
        f"{decap} count dev {DUMMY} 2>/dev/null || {decap} dev {DUMMY}",
        "# End SID, for SR avoidance's two-SID temporary paths (campaign 7)",
        f"{end} count dev {DUMMY} 2>/dev/null || {end} dev {DUMMY}",
        f"ip sr tunsrc set {TB.loopback(i).split('/')[0]}",
        "# lookup order: main without its default route, repairs, reject, main",
    ]
    lines += [f"while ip -6 rule del pref {p} 2>/dev/null; do :; done"
              for p, _, _ in RULES]
    lines += [f"ip -6 rule add pref {p} lookup {tbl}" + (f" {extra}" if extra else "")
              for p, tbl, extra in RULES]
    lines.append(f"# repairs: {len(expected_routes(G, v)) // 2} destinations, "
                 f"locator and loopback each")
    lines += [route_command(prefix, want)
              for prefix, want in expected_routes(G, v).items()]
    return "\n".join(lines) + "\n"


def emit(G) -> list[Path]:
    REPAIRS_DIR.mkdir(parents=True, exist_ok=True)
    written = []
    for v in sorted(G):
        p = REPAIRS_DIR / f"{v.lower()}.sh"
        p.write_text(install_script(G, v))
        written.append(p)
    return written


def csv_problems(G) -> list[str]:
    """The repairs installed must be the ones outputs/repair_paths.csv records."""
    import provenance as P
    _, rows = P.read_csv(F.OUT / "repair_paths.csv")
    recorded = {(r["plr"], r["destination"], r["failure"]): r for r in rows}
    out = []
    for (v, d), r in repairs(G).items():
        row = recorded.get((v, d, r["failure"]))
        if row is None:
            out.append(f"{v} -> {d}: no row for {r['failure']} in repair_paths.csv")
            continue
        segs = [] if row["segments"] in ("", "-") else row["segments"].split()
        if row["first_hop"] != r["first_hop"] or segs != r["segments"]:
            out.append(f"{v} -> {d}: computed {r['first_hop']} {r['segments']}, "
                       f"recorded {row['first_hop']} {segs}")
    return out


# --- the running lab -------------------------------------------------------

def shell(node: str, cmd: str, stdin: str | None = None) -> subprocess.CompletedProcess:
    args = ["docker", "exec"] + (["-i"] if stdin is not None else []) + \
           [f"clab-{LAB}-{node.lower()}", "sh", "-c" if stdin is None else "-s"]
    if stdin is None:
        args.append(cmd)
    return subprocess.run(args, input=stdin, capture_output=True, text=True,
                          timeout=60)


def install(G, nodes=None) -> list[str]:
    problems = []
    for v in nodes or sorted(G):
        r = shell(v, "", stdin=install_script(G, v))
        if r.returncode != 0:
            problems.append(f"{v}: install failed: "
                            f"{(r.stderr or r.stdout).strip()[:200]}")
    return problems


def state_command(G, v: str) -> str:
    sid = decap_sid(TB.node_index(G)[v])
    return "; ".join([
        "echo @@rules", "ip -6 rule show",
        "echo @@repairs", f"ip -6 route show table {REPAIR_TABLE}",
        "echo @@decap", f"ip -6 route show {sid}/128",
        "echo @@end", f"ip -6 route show {end_sid(TB.node_index(G)[v])}/128",
        "echo @@reject", f"ip -6 route show table {REJECT_TABLE}",
        "echo @@mainreject", f"ip -6 route show {TB.DATA_PLANE_BLOCK}",
        "echo @@linkdown",
        "for f in /proc/sys/net/ipv6/conf/eth*/ignore_routes_with_linkdown; "
        "do echo \"$f $(cat $f)\"; done",
        "echo @@nhid", "ip -6 route show proto isis | grep -c nhid || true",
    ])


def sections(text: str) -> dict[str, list[str]]:
    out, key = {}, None
    for line in text.splitlines():
        if line.startswith("@@"):
            key = line[2:].strip()
            out[key] = []
        elif key is not None and line.strip():
            out[key].append(line.strip())
    return out


def parse_table(lines: list[str]) -> dict[str, str]:
    """Prefix -> route line. `ip route` prints host routes without /128."""
    out = {}
    for line in lines:
        first = line.split()[0]
        if first in ("unreachable", "blackhole", "prohibit", "throw"):
            first = line.split()[1]
        try:
            out[str(ipaddress.ip_network(first if "/" in first else first + "/128"))] = line
        except ValueError:
            continue
    return out


def node_problems(G, v: str, text: str) -> list[str]:
    """Everything wrong with router v's repair state, from state_command output."""
    s = sections(text)
    out = []

    rules = s.get("rules", [])
    for p, tbl, extra in RULES:
        found = [l for l in rules if l.startswith(f"{p}:")]
        want = f"lookup {tbl}" + (f" {extra}" if extra else "")
        if len(found) != 1 or not re.search(rf"\b{re.escape(want)}(\s|$)", found[0]):
            out.append(f"{v}: rule {p} is {found or 'missing'}, want '{want}'")

    got = parse_table(s.get("repairs", []))
    want = expected_routes(G, v)
    for prefix in sorted(set(want) - set(got)):
        out.append(f"{v}: no repair for {prefix} in table {REPAIR_TABLE}")
    for prefix in sorted(set(got) - set(want)):
        out.append(f"{v}: unexpected table {REPAIR_TABLE} route {prefix}")
    for prefix in sorted(set(want) & set(got)):
        line, w = got[prefix], want[prefix]
        if not re.search(rf"\bdev {re.escape(w['dev'])}(\s|$)", line):
            out.append(f"{v}: {prefix} repair not on {w['dev']}: {line}")
        # compared as addresses, never as text: the kernel prints the
        # canonical form, so a string match fails on equal addresses
        if "segs" in w and route_segs(line) != [_addr(w["segs"])]:
            out.append(f"{v}: {prefix} repair not wrapped to {w['segs']}: {line}")
        if "via" in w and route_via(line) != _addr(w["via"]):
            out.append(f"{v}: {prefix} repair not via {w['via']}: {line}")

    decap = s.get("decap", [])
    if len(decap) != 1 or "End.DT6" not in decap[0]:
        out.append(f"{v}: decapsulation SID {decap_sid(TB.node_index(G)[v])} "
                   f"is {decap or 'missing'}")
    end = s.get("end", [])
    if len(end) != 1 or not re.search(r"\bEnd(\s|$)", end[0]):
        out.append(f"{v}: End SID {end_sid(TB.node_index(G)[v])} is {end or 'missing'}")
    if not any(l.startswith(f"unreachable {TB.DATA_PLANE_BLOCK}")
               for l in s.get("reject", [])):
        out.append(f"{v}: no unreachable {TB.DATA_PLANE_BLOCK} in table {REJECT_TABLE}")
    if any("unreachable" in l for l in s.get("mainreject", [])):
        out.append(f"{v}: {TB.DATA_PLANE_BLOCK} reject still in the main table")
    data = set(TB.interface_map(G)[v])
    seen = set()
    for line in s.get("linkdown", []):
        path, _, value = line.rpartition(" ")
        iface = path.split("/")[-2] if path.count("/") >= 2 else ""
        if iface not in data:
            continue                    # eth0 is management, not data plane
        seen.add(iface)
        if value != "1":
            out.append(f"{v}: {iface} ignore_routes_with_linkdown is {value}, want 1")
    for iface in sorted(data - seen):
        out.append(f"{v}: {iface} ignore_routes_with_linkdown unreadable")
    return out


def problems(G) -> list[str]:
    out = csv_problems(G)
    for v in sorted(G):
        r = shell(v, state_command(G, v))
        out += node_problems(G, v, r.stdout)
    return out


def nhid_counts(G) -> dict[str, int]:
    """IS-IS routes installed through nexthop objects, per router. Linux
    flushes those on carrier loss, which is what makes the far endpoint
    switch to its repair without waiting for zebra."""
    out = {}
    for v in sorted(G):
        lines = sections(shell(v, state_command(G, v)).stdout).get("nhid", ["0"])
        out[v] = int(lines[0]) if lines and lines[0].isdigit() else 0
    return out


# --- the live test ---------------------------------------------------------

def _vtysh(node: str, *cmds: str) -> str:
    args = ["docker", "exec", f"clab-{LAB}-{node.lower()}", "vtysh"]
    for c in cmds:
        args += ["-c", c]
    return subprocess.run(args, capture_output=True, text=True, timeout=30).stdout


def _spf_delay(node: str, ms: int) -> None:
    _vtysh(node, "configure terminal", "router isis 1",
           f"spf-delay-ietf init-delay {ms} short-delay {ms} long-delay {ms} "
           f"holddown {ms} time-to-learn {ms}")


def on_repair(route: str) -> bool:
    return f"table {REPAIR_TABLE}" in route


def on_plain_route(route: str) -> bool:
    """A usable route from the main table: not the repair, not the reject,
    and not the empty answer `ip route get` gives when nothing matches."""
    return (" dev " in f" {route} " and not on_repair(route)
            and "unreachable" not in route)


def _counter(node: str, sid: str) -> int | None:
    m = re.search(r"packets (\d+)", shell(node, f"ip -s -6 route show {sid}/128").stdout)
    return int(m.group(1)) if m else None


# Every failure at which chain traffic can reach a changed route (U_f_chain
# non-empty in outputs/install_race.csv). A5 asks for the repair at both
# endpoints of each.
CHAIN_FAILURES = ("CHIN-IPLS", "DNVR-KSCY", "DNVR-SNVA", "IPLS-KSCY", "LOSA-SNVA")
DEMOS = F.OUT / "repair_demos.csv"


def demo_plan(G, failure: str, at: str | None = None) -> dict:
    """What one live test does. The link is taken down from its alphabetically
    first endpoint, as the campaign does; the router watched is either
    endpoint, so the far one sees carrier loss instead of an administrative
    down. It pings a destination whose route crosses the failed link: the
    other endpoint when the direct link is its route there."""
    s, t = sorted(failure.upper().split("-"))
    if not G.has_edge(s, t):
        raise ValueError(f"{failure} is not a link")
    at = (at or s).upper()
    if at not in (s, t):
        raise ValueError(f"{at} is not an endpoint of {s}-{t}")
    other = t if at == s else s
    pre = F.next_hops(G)
    dest = next(d for d in [other] + sorted(set(G) - {at, other})
                if pre[d][at] == other)
    r = repairs(G)[(at, dest)]
    return {"failure": f"{s}-{t}", "acting": s, "iface": interface_to(G, s, t),
            "at": at, "detection": "admin down" if at == s else "carrier loss",
            "destination": dest, "kind": r["kind"], "first_hop": r["first_hop"],
            "pq": r["segments"][0] if r["segments"] else ""}


def _ready(G, tries: int = 6) -> list[str]:
    """Wait for a converged lab with its repairs in place."""
    import testbed_verify as TV         # here: testbed_verify imports this module
    bad = []
    for _ in range(tries):
        bad = install(G) + TV.forwarding_matches_model(G) + problems(G)
        if not bad:
            return []
        time.sleep(5)
    return bad


def demo(G, failure: str, at: str | None = None, hold_ms: int = 10_000) -> dict:
    """Fail one link with the watched router's SPF held back, so it stays on
    its repair long enough to see: the lookup lands in table 100, pings get
    through, the PQ node unwraps them, and the plain route returns when the
    SPF runs. The lab is restored afterwards. Returns the record."""
    plan = demo_plan(G, failure, at)
    idx = TB.node_index(G)
    at, acting, pq = plan["at"], plan["acting"], plan["pq"]
    target = TB.loopback(idx[plan["destination"]]).split("/")[0]
    row = dict(plan, route_during="", lookup_on_repair=False, sent=5, received=0,
               decap_before="", decap_after="", seconds_to_plain="", route_after="",
               restored=False, passed=False, reason="")
    print(f"\n  {plan['failure']}, repair at {at} ({plan['detection']}): {at} reaches "
          f"{plan['destination']} via {plan['first_hop']}"
          + (f", wrapped to {pq} ({decap_sid(idx[pq])})" if pq else ", unwrapped"))

    bad = _ready(G)
    if bad:
        row["reason"] = "lab not ready: " + bad[0][:100]
        print(f"  {row['reason']}")
        return row

    before = _counter(pq, decap_sid(idx[pq])) if pq else None
    ok = {}
    _spf_delay(at, hold_ms)
    t0 = time.time()
    try:
        shell(acting, f"ip link set {plan['iface']} down")
        time.sleep(0.3)
        route = shell(at, f"ip -6 route get {target}").stdout.strip()
        row["route_during"] = route
        print(f"\n  route at {at} 0.3 s after the failure:\n    {route}")
        ok["lookup reaches the repair"] = row["lookup_on_repair"] = on_repair(route)
        ping = shell(at, f"ping6 -c 5 -W 1 {target} 2>&1 | tail -2").stdout.strip()
        print(f"\n  ping {target} while repairing:\n    " + ping.replace("\n", "\n    "))
        m = re.search(r"(\d+) (?:packets )?received", ping)
        row["received"] = int(m.group(1)) if m else 0
        ok["pings delivered on the repair"] = row["received"] >= 3
        if pq:
            after = _counter(pq, decap_sid(idx[pq]))
            row["decap_before"] = "" if before is None else before
            row["decap_after"] = "" if after is None else after
            print(f"\n  {pq} decapsulation counter: {before} -> {after}")
            if before is not None and after is not None:
                ok[f"{pq} unwrapped the repaired packets"] = after - before >= 3
        deadline = t0 + hold_ms / 1000 + 10
        while time.time() < deadline:
            route = shell(at, f"ip -6 route get {target}").stdout.strip()
            if on_plain_route(route):
                break
            time.sleep(0.2)
        row["route_after"] = route
        row["seconds_to_plain"] = round(time.time() - t0, 1) if on_plain_route(route) else ""
        print(f"\n  route at {at} {time.time() - t0:.1f} s after the failure:"
              f"\n    {route}")
        ok["plain route back after the SPF"] = on_plain_route(route)
    finally:
        shell(acting, f"ip link set {plan['iface']} up")
        _spf_delay(at, 0)

    time.sleep(8)
    left = install(G) + problems(G)
    row["restored"] = not left
    print()
    for name, passed in ok.items():
        print(f"  {'ok  ' if passed else 'FAIL'}  {name}")
    print(f"  {'ok  ' if not left else 'FAIL'}  lab restored, repairs reinstalled")
    for p in left[:6]:
        print(f"        {p}")
    row["passed"] = all(ok.values()) and not left
    if not row["passed"]:
        row["reason"] = next((n for n, v in ok.items() if not v), "not restored")
    return row


def demo_all(G) -> list[dict]:
    """Both endpoints of every failure chain traffic can reach (A5, A13)."""
    rows = []
    for failure in CHAIN_FAILURES:
        for at in sorted(failure.split("-")):
            rows.append(demo(G, failure, at))
    return rows


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="repairs.py", description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--install", action="store_true")
    g.add_argument("--check", action="store_true")
    g.add_argument("--show", metavar="NODE")
    g.add_argument("--demo", metavar="FAILURE",
                   help="a link such as LOSA-SNVA, or 'all' for both endpoints "
                        "of every failure chain traffic can reach")
    ap.add_argument("--at", metavar="NODE",
                    help="with --demo FAILURE: the endpoint whose repair is "
                         "watched (default: the one that takes the link down)")
    args = ap.parse_args()
    G = T.load_graph()

    if args.show:
        print(install_script(G, args.show.upper()), end="")
        return 0
    if args.demo and args.demo.lower() == "all":
        import provenance as P
        rows = demo_all(G)
        P.write_csv(DEMOS, rows)
        print(f"\n  {'failure':11}{'at':6}{'detection':14}{'to':6}{'repair':16}"
              f"{'pings':7}{'decap':9}{'plain at':10}result")
        for r in rows:
            decap = (f"+{r['decap_after'] - r['decap_before']}"
                     if r["decap_after"] != "" and r["decap_before"] != "" else "-")
            how = f"via {r['first_hop']}" + (f", {r['pq']}" if r["pq"] else "")
            plain = f"{r['seconds_to_plain']} s" if r["seconds_to_plain"] != "" else "-"
            print(f"  {r['failure']:11}{r['at']:6}{r['detection']:14}{r['destination']:6}"
                  f"{how:16}{r['received']}/{r['sent']:<5}{decap:9}{plain:10}"
                  f"{'ok' if r['passed'] else 'FAIL ' + r['reason']}")
        print(f"\n  written  outputs/repair_demos.csv\n"
              f"  Run src/testbed_verify.py before any measurement.\n")
        return 0 if all(r["passed"] for r in rows) else 1
    if args.demo:
        row = demo(G, args.demo, args.at)
        print("\n  Run src/testbed_verify.py before any measurement.\n")
        return 0 if row["passed"] else 1
    if args.install:
        bad = install(G)
        for p in bad:
            print(f"  FAIL  {p}")
        if bad:
            return 1
        print(f"\n  repairs installed on {G.number_of_nodes()} routers")
    bad = problems(G)
    counts = nhid_counts(G)
    print(f"\n  TI-LFA repairs, spec {T.spec_hash()[:12]}\n")
    print(f"  {'ok  ' if not bad else 'FAIL'}  table {REPAIR_TABLE}, decapsulation SIDs, "
          f"rules and reject table on every router")
    for p in bad[:12]:
        print(f"        {p}")
    if len(bad) > 12:
        print(f"        ... and {len(bad) - 12} more")
    thin = [v for v, n in counts.items() if n == 0]
    print(f"  {'ok  ' if not thin else 'note'}  IS-IS routes use nexthop objects"
          + (f" (none on {', '.join(thin)})" if thin else ""))
    print()
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
