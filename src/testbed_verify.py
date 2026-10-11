"""
Objective 3, Phase 1 Steps 11-14 — verify the running testbed.

Runs against live containers. Every check compares the testbed against the
analytical model, not against itself: a testbed that is internally consistent
and different from the model is exactly the failure this phase exists to catch.

    python src/testbed_verify.py            all checks
    python src/testbed_verify.py --step 14  one check

Step 15 (added 2026-10-11) checks the router logging: the logging lines in
each running config; for zebra's and isisd's own log files, that each
exists, holds lines from its daemon and ends on a microsecond stamp; and a
UTC container clock.

Requires containerlab running the lab emitted by src/testbed.py.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import forwarding as F
import repairs as R
import testbed as TB
import topology as T

LAB = TB.LAB_NAME


def vtysh(node: str, cmd: str) -> str:
    return subprocess.run(
        ["docker", "exec", f"clab-{LAB}-{node.lower()}", "vtysh", "-c", cmd],
        capture_output=True, text=True, timeout=30).stdout


def shell(node: str, cmd: str) -> str:
    return subprocess.run(
        ["docker", "exec", f"clab-{LAB}-{node.lower()}", "sh", "-c", cmd],
        capture_output=True, text=True, timeout=30).stdout


# --- Step 7 ----------------------------------------------------------------

def adjacencies_up(G) -> list[str]:
    problems = []
    expected = {v: G.degree(v) for v in G}
    for v in sorted(G):
        out = vtysh(v, "show isis neighbor")
        up = len(re.findall(r"\bUp\b", out))
        if up != expected[v]:
            problems.append(f"{v}: {up} adjacencies Up, expected {expected[v]}")
    return problems


# --- Step 8 ----------------------------------------------------------------

def loopback_metric(node: str) -> int:
    """The IS-IS metric on a router's loopback, from the generated config.

    Read rather than assumed: FRR defaults to 10, and whatever value is
    configured is added to every advertised path cost to that loopback.
    """
    conf = (TB.TESTBED / "configs" / node.lower() / "frr.conf").read_text()
    block = re.search(r"interface lo\n(.*?)\n!", conf, re.S)
    if block:
        m = re.search(r"isis metric (\d+)", block.group(1))
        if m:
            return int(m.group(1))
    return 10          # FRR default when unset


def metrics_match(G) -> list[str]:
    """The link-state database must produce the model's shortest-path costs.

    An earlier version grepped the LSDB dump for each metric value. With DOTALL
    that matches almost any text, so it could not fail. Comparing computed path
    costs instead tests what the metrics are actually for, and compares against
    the model rather than against the dump.
    """
    import networkx as nx
    idx = TB.node_index(G)
    lo_metric = {d: loopback_metric(d) for d in G}
    by_addr = {TB.loopback(idx[d]).split("/")[0]: d for d in G}
    problems = []

    for v in sorted(G):
        text = vtysh(v, "show ipv6 route isis")
        for block in re.split(r"\n(?=\S)", text):
            m = re.search(r"([0-9a-f:]+)/128 \[\d+/(\d+)\]", block, re.I)
            if not m or m.group(1) not in by_addr:
                continue
            d = by_addr[m.group(1)]
            observed = int(m.group(2))
            # The route is to d's loopback, so the advertised cost includes
            # d's loopback interface metric. The analytical graph has no
            # loopback, so that metric is read from the generated config and
            # added rather than assumed to be zero.
            want = (nx.shortest_path_length(G, v, d, weight="weight")
                    + lo_metric[d])
            if observed != want:
                problems.append(f"{v} -> {d}: path cost {observed}, "
                                f"model says {want}"
                                + (f" (incl. {d} lo metric {lo_metric[d]})"
                                   if lo_metric[d] else ""))
    if not problems:
        return []
    return problems[:6] + ([f"... and {len(problems) - 6} more"]
                           if len(problems) > 6 else [])


# --- Step 9 ----------------------------------------------------------------
# FRR cannot install SRv6 TI-LFA repairs, so the repairs are installed by
# src/repairs.py and this step checks that they are in every kernel: table 100,
# the decapsulation SIDs, the policy rules and the reject table. It replaces a
# check on `show isis fast-reroute summary` that could not fail: it accepted
# any output containing "protected", and the summary always prints a row
# headed "Unprotected".


# --- Step 11 ---------------------------------------------------------------

def microloop_avoidance_disabled(G) -> list[str]:
    """RFC 8333 local delay and RFC 6976 ordered FIB must both be inactive.

    With either enabled no loops appear and the cause is not apparent from the
    measurements: the campaign would simply record zero exposure.
    """
    problems = []
    for v in sorted(G):
        cfg = vtysh(v, "show running-config")
        for stanza in ("microloop", "delay-install", "ordered"):
            if re.search(rf"^\s*\S*{stanza}", cfg, re.M | re.I):
                problems.append(f"{v}: '{stanza}' present in running config")
    return problems


# --- Step 12 ---------------------------------------------------------------

def icmp_ratelimit_disabled(G) -> list[str]:
    """Per node, not set once and assumed."""
    problems = []
    for v in sorted(G):
        out = shell(v, "sysctl -n net.ipv6.icmp.ratelimit").strip()
        if out != "0":
            problems.append(f"{v}: net.ipv6.icmp.ratelimit = {out or 'unreadable'}")
    return problems


def srv6_forwarding_enabled(G) -> list[str]:
    """IPv6 forwarding and SRH processing, per node and per data interface.

    The September redeploy found both at 0 on every node, because the
    generator's exec block never ran. seg6_enabled gates SRH processing on
    the interface a packet arrives on, so every data interface is read,
    not only all and default.
    """
    problems = []
    for v in sorted(G):
        out = shell(v, "for k in all default $(ls /sys/class/net | grep -E '^eth[1-9]'); do "
                       "echo $k $(sysctl -n net.ipv6.conf.$k.forwarding) "
                       "$(sysctl -n net.ipv6.conf.$k.seg6_enabled); done")
        rows = [l.split() for l in out.splitlines() if l.strip()]
        data = [r for r in rows if r[0].startswith("eth")]
        if len(data) != G.degree(v):
            problems.append(f"{v}: {len(data)} data interfaces, expected {G.degree(v)}")
        for r in rows:
            if r[1:] != ["1", "1"]:
                problems.append(f"{v}: {r[0]} forwarding, seg6_enabled = "
                                f"{' '.join(r[1:]) or 'unreadable'}")
    return problems


def spf_delay_applied(G) -> list[str]:
    """Step 10's SPF stanza is in each running config, not only in the file.

    FRR skips a line it rejects at startup, so the generated frr.conf alone
    does not show what isisd is running with.
    """
    want = ("spf-delay-ietf init-delay 0 short-delay 0 long-delay 0 "
            "holddown 0 time-to-learn 0")
    return [f"{v}: running config lacks '{want}'" for v in sorted(G)
            if want not in vtysh(v, "show running-config")]


# Run inside each container: per log file, whether it exists, its line
# count, how many lines carry its daemon's tag, and its last line; and the
# container's UTC offset. Arguments: file tag file tag ...
PY_LOG_SUMMARY = ("import json,os,sys,time\n"
                  "out={'zone':time.strftime('%z'),'files':{}}\n"
                  "a=sys.argv[1:]\n"
                  "for p,t in zip(a[0::2],a[1::2]):\n"
                  " d={'exists':os.path.exists(p),'lines':0,'tagged':0,'last':''}\n"
                  " if d['exists']:\n"
                  "  for line in open(p,errors='replace'):\n"
                  "   d['lines']+=1;d['tagged']+=(' %s: '%t) in line;d['last']=line.rstrip('\\n')\n"
                  " out['files'][p]=d\n"
                  "print(json.dumps(out))\n")


def logging_problems(v: str, running: str, summary: dict) -> list[str]:
    """One router's logging, from its running config and the in-container
    summary of its log files (PY_LOG_SUMMARY). Separate from the docker
    calls so it can be tested offline.

    Each daemon's file must exist, hold lines tagged with that daemon, and end
    on a line stamped to the microsecond. In the first pilot (11 October
    2026) every check passed while isisd wrote nothing, because the running
    config and the last line of the shared log came from zebra."""
    import router_log as RL
    lines = [l.rstrip() for l in running.splitlines()]
    out = [f"{v}: running config lacks '{want.strip()}'" for want in TB.LOG_RUNNING
           if not any(l == want or l.startswith(want + " ") for l in lines)]
    files = summary.get("files", {})
    for daemon, path in TB.LOG_FILES.items():
        tag = TB.LOG_TAGS[daemon]
        d = files.get(path)
        if not d or not d.get("exists"):
            out.append(f"{v}: {path} does not exist")
            continue
        if not d.get("tagged"):
            out.append(f"{v}: no {tag} lines in {path}")
            continue
        m = RL.FRR_LINE.match(d.get("last", "").strip())
        if not m:
            out.append(f"{v}: {path} has no FRR line at its end: {d.get('last', '')[:60]!r}")
        elif m["frac"] is None or len(m["frac"]) != TB.LOG_PRECISION:
            out.append(f"{v}: {path} is stamped to {len(m['frac'] or '')} decimals, "
                       f"not {TB.LOG_PRECISION}")
    zone = summary.get("zone", "")
    if zone.strip() != "+0000":
        out.append(f"{v}: container clock is UTC{zone.strip() or '?'}, not UTC")
    return out


def log_summary(node: str) -> dict:
    import json
    args = []
    for daemon, path in TB.LOG_FILES.items():
        args += [path, TB.LOG_TAGS[daemon]]
    out = subprocess.run(["docker", "exec", f"clab-{LAB}-{node.lower()}", "python3", "-c",
                          PY_LOG_SUMMARY, *args], capture_output=True, text=True,
                         timeout=30).stdout
    try:
        return json.loads(out)
    except ValueError:
        return {"files": {}, "zone": "", "error": out.strip()[:120]}


def log_complaints(text: str) -> list[str]:
    """A daemon's refusal of a logging line, as the container's startup
    output records it: the daemon's own "can't open logfile <path>", relayed
    by vtysh -b, and vtysh's "line N: Failure to communicate[13] to <daemon>,
    line: log ..." naming the daemon."""
    return [l.strip() for l in text.splitlines()
            if "can't open logfile" in l
            or ("Failure to communicate" in l and ", line: log " in l)]


def startup_output(node: str) -> str:
    r = subprocess.run(["docker", "logs", f"clab-{LAB}-{node.lower()}"],
                       capture_output=True, text=True, timeout=30)
    return r.stdout + r.stderr


def router_logging(G) -> list[str]:
    """The logging lines took effect: FRR skips a line it rejects at startup,
    and a log written to the second rather than the microsecond would be
    useless for timing receipt and origination. A missing file comes with
    the daemon's own complaint from the startup output, when it made one."""
    problems = []
    for v in sorted(G):
        found = logging_problems(v, vtysh(v, "show running-config"), log_summary(v))
        if any(p.endswith("does not exist") for p in found):
            found += [f"{v}: startup output: {c}"
                      for c in log_complaints(startup_output(v))[:4]]
        problems += found
    return problems


# --- Step 13 ---------------------------------------------------------------

def full_mesh_reachable(G) -> list[str]:
    idx = TB.node_index(G)
    problems = []
    for a in sorted(G):
        for b in sorted(G):
            if a == b:
                continue
            dst = TB.loopback(idx[b]).split("/")[0]
            out = shell(a, f"ping6 -c1 -W2 {dst} 2>&1 | tail -2")
            if " 0% packet loss" not in out:
                problems.append(f"{a} -> {b} unreachable")
    return problems


# --- Step 14 ---------------------------------------------------------------

def resolve_next_hop(G, node: str, addr: str, iface: str) -> str | None:
    """Resolve an observed next hop to a router name.

    IS-IS forms adjacencies over link-local addresses, so FRR installs routes
    with an fe80:: next hop plus an outgoing interface. A global-address map
    alone resolves none of them. The outgoing interface is what carries the
    information, and the generator assigns interfaces deterministically, so
    (node, interface) -> peer is exact.

    Global next hops are still resolved by address, for any route that carries
    one.
    """
    if iface:
        peer = TB.interface_map(G)[node].get(iface)
        if peer:
            return peer
    return TB.address_to_node(G).get(addr)


def parse_routes(G, node: str, text: str) -> dict[str, list[tuple[str, str]]]:
    """Destination router -> [(next-hop address, outgoing interface)].

    Returns a list per destination so that an unexpected equal-cost pair is
    visible rather than silently reduced to its first entry.
    """
    idx = TB.node_index(G)
    by_addr = {TB.loopback(idx[d]).split("/")[0]: d for d in G}
    out: dict[str, list[tuple[str, str]]] = {}

    blocks = re.split(r"\n(?=\S)", text)
    for block in blocks:
        m = re.search(r"([0-9a-f:]+)/128", block, re.I)
        if not m or m.group(1) not in by_addr:
            continue
        d = by_addr[m.group(1)]
        vias = re.findall(r"via ([0-9a-f:]+)[,\s]+([A-Za-z0-9._-]+)",
                          block, re.I)
        if vias:
            out.setdefault(d, []).extend(vias)
    return out


def forwarding_matches_model(G) -> list[str]:
    """The strongest single check that the two networks are the same graph."""
    want = F.next_hops(G)
    problems = []

    for v in sorted(G):
        text = vtysh(v, "show ipv6 route isis")
        routes = parse_routes(G, v, text)
        for d in sorted(G):
            if d == v:
                continue
            vias = routes.get(d)
            if not vias:
                problems.append(f"{v}: no route to {d}")
                continue
            if len(vias) > 1:
                problems.append(f"{v} -> {d}: {len(vias)} next hops; the spec "
                                f"has no equal-cost ties")
                continue
            addr, iface = vias[0]
            observed = resolve_next_hop(G, v, addr, iface)
            if observed is None:
                problems.append(f"{v} -> {d}: next hop {addr} via {iface} "
                                f"unresolvable")
            elif observed != want[d][v]:
                problems.append(f"{v} -> {d}: next hop {observed}, "
                                f"model says {want[d][v]}")
    return problems


CHECKS = [
    (7, "IS-IS adjacencies Up", adjacencies_up),
    (8, "LSDB metrics match the spec", metrics_match),
    (9, "TI-LFA repairs installed", R.problems),
    (11, "microloop avoidance disabled", microloop_avoidance_disabled),
    (12, "ICMPv6 rate limiting disabled", icmp_ratelimit_disabled),
    (7, "SRv6 forwarding and SRH processing", srv6_forwarding_enabled),
    (10, "SPF delay in the running config", spf_delay_applied),
    (15, "router logging to the microsecond", router_logging),
    (13, "full mesh reachable", full_mesh_reachable),
    (14, "forwarding matches the model", forwarding_matches_model),
]


def main() -> int:
    G = T.load_graph()
    only = None
    if "--step" in sys.argv:
        only = int(sys.argv[sys.argv.index("--step") + 1])

    if "--debug" in sys.argv:
        v = sorted(G)[0]
        print(f"\n  raw 'show ipv6 route isis' from {v}, first 25 lines:\n")
        for line in vtysh(v, "show ipv6 route isis").splitlines()[:25]:
            print(f"    {line}")
        print(f"\n  parsed: {parse_routes(G, v, vtysh(v, 'show ipv6 route isis'))}\n")
        return 0

    print(f"\n  Phase 1 verification, spec {T.spec_hash()[:12]}\n")
    failed = 0
    for step, name, fn in CHECKS:
        if only and step != only:
            continue
        try:
            problems = fn(G)
        except Exception as exc:
            print(f"  Step {step:<3}{name:38}ERROR  {exc}")
            failed += 1
            continue
        print(f"  Step {step:<3}{name:38}{'ok' if not problems else 'FAIL'}")
        for p in problems[:4]:
            print(f"  {'':42}{p}")
        if len(problems) > 4:
            print(f"  {'':42}... and {len(problems) - 4} more")
        failed += bool(problems)

    print()
    if failed:
        print(f"  {failed} check(s) failed. Do not begin the campaign.\n")
        return 1
    print(f"  Testbed verified against the model. Phase 2 may proceed.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
