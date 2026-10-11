"""
Objective 3, Phase 2 — instrumentation.

Steps 15-22. Everything the campaign will record is defined here and, where it
can be, tested offline against synthetic captures.

TIMESTAMP COMPARABILITY (Step 16). All eleven containers share one kernel, so
`ip monitor` timestamps come from a single clock and are directly comparable
without synchronisation. That is a property of the emulation, not of a real
network: on separate hardware the same measurement would need clock
synchronisation and would carry its error. It is recorded as such rather than
relied on silently.

    python src/instrument.py                 emit the plan, run offline checks
    python src/instrument.py --capture       start monitors on the running lab
    python src/instrument.py --debug NODE    dump raw monitor output
    python src/instrument.py --probe-check SRC DST
                                             run the chain prober on the lab

Writes outputs/probe_plan.csv and outputs/hop_annotation.csv.
"""

from __future__ import annotations

import re
import subprocess
import sys
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import networkx as nx

import chains as CH
import deterministic as DT
import forwarding as F
import provenance as P
import repairs as R
import testbed as TB
import topology as T

OUT = Path(__file__).resolve().parent.parent / "outputs"
CAPTURE = Path(__file__).resolve().parent.parent / "capture"
LAB = TB.LAB_NAME

SIX = ["DNVR-KSCY", "IPLS-KSCY", "CHIN-IPLS", "ATLA-WASH", "LOSA-SNVA",
       "NYCM-WASH"]

# Objective 1's campaign (trial protocol, agreed 11 October 2026): the four
# failures at which the chain can loop, DNVR-SNVA, which puts the chain on a
# repair without a cycle, and the two Selection B failures whose changed
# chain routes chain traffic never meets. Selection B stays as SIX, and
# o3_freeze.py keeps its own copy of it.
O1 = ["LOSA-SNVA", "DNVR-KSCY", "IPLS-KSCY", "CHIN-IPLS", "DNVR-SNVA",
      "ATLA-WASH", "NYCM-WASH"]
O1_CONTROLS = ("ATLA-WASH", "NYCM-WASH")


# --- Step 15 ---------------------------------------------------------------

# Run inside a container: raise this process to SCHED_FIFO 50, or failing
# that to nice -20, name the result on the first output line, then become
# `ip -6 -ts monitor route`. The image's BusyBox has no chrt, and musl's
# sched_setscheduler() returns ENOSYS by design, so the system call is made
# directly (x86_64 144, aarch64 119; SCHED_FIFO is 1).
MONITOR_MARK = "#!monitor sched="
PY_MONITOR = (
    "import ctypes,os,sys\n"
    "m='normal'\n"
    "try:\n"
    " n={'x86_64':144,'aarch64':119}[os.uname().machine]\n"
    " p=ctypes.c_int(50)\n"
    " if ctypes.CDLL(None,use_errno=True).syscall(n,0,1,ctypes.byref(p))==0:m='fifo50'\n"
    "except Exception:pass\n"
    "if m=='normal':\n"
    " try:\n"
    "  os.nice(-20);m='nice-20'\n"
    " except OSError:pass\n"
    f"sys.stdout.write('{MONITOR_MARK}%s\\n'%m);sys.stdout.flush()\n"
    "os.execvp('ip',['ip','-6','-ts','monitor','route'])\n")


def monitor_command(node: str) -> list[str]:
    """Capture FIB installs, stamped by iproute2 as it reads each message.

    -ts prints iproute2's wall clock at receipt as local time, so TZ=UTC
    pins the zone and the host parses it without guessing. There is no
    unbuffering wrapper: stdbuf is coreutils, which this BusyBox image does
    not carry, and its absence left this command capturing nothing.

    The stamp is taken when ip gets the CPU, not when the kernel acts. In
    the pilots of 11 October 2026 the monitor printed some installations
    after zebra had processed the kernel's acknowledgement of them, by up to
    6.2 ms (ATLA, third pilot, DNVR-KSCY 001), during convergence, when every
    router's isisd and zebra want a CPU at once. So ip runs at real-time
    priority (PY_MONITOR), and its first line says which scheduling it got.
    """
    return ["docker", "exec", "-e", "TZ=UTC", f"clab-{LAB}-{node.lower()}",
            "python3", "-c", PY_MONITOR]


EVENT = re.compile(
    r"^\[?(?P<ts>[\d\-T:.]+|\w{3}\s+\w{3}\s+\d+\s[\d:]+\s\d+(?:\s+\d+\susec)?)\]?"
    r"\s*(?P<op>deleted\s+)?(?P<prefix>[0-9a-f:]+(?:/\d+)?)"
    r"(?:\s+via\s+(?P<via>[0-9a-f:]+))?"
    r"(?:\s+dev\s+(?P<dev>\S+))?"
    r"(?:.*?proto\s+(?P<proto>\S+))?", re.I)


def parse_monitor(text: str) -> list[dict]:
    """Parse `ip -6 -ts monitor route` into events.

    Tolerant of the two timestamp forms iproute2 emits across versions. An
    unparsed line is returned with `ok=False` rather than dropped, so a format
    mismatch is visible instead of silently halving the capture.
    """
    events = []
    for line in text.splitlines():
        if not line.strip():
            continue
        if line.strip().startswith("nexthop "):
            # One next hop of a multipath route, printed under the route's
            # own line (capture_parse rule R1 calls it a continuation).
            events.append({"ok": False, "continuation": True, "raw": line})
            continue
        if line.strip().startswith(MONITOR_MARK):
            events.append({"ok": False, "continuation": True,
                           "monitor": line.strip()[len(MONITOR_MARK):], "raw": line})
            continue
        m = EVENT.match(line.strip())
        if not m:
            events.append({"ok": False, "raw": line})
            continue
        d = m.groupdict()
        events.append({
            "ok": True,
            "ts": _parse_ts(d["ts"]),
            "deleted": bool(d["op"]),
            "prefix": d["prefix"],
            "via": d["via"],
            "dev": d["dev"],
            "proto": (d["proto"] or "").lower(),
            "raw": line,
        })
    return events


_UNIX_EPOCH = datetime(1970, 1, 1)


def _parse_ts(s: str) -> float | None:
    """iproute2 stamp to epoch seconds, read as UTC.

    The monitor runs with TZ=UTC. A naive .timestamp() applies the host's
    zone instead, which put every install an hour early on a WAT host.
    """
    s = s.strip()
    try:
        return (datetime.fromisoformat(s) - _UNIX_EPOCH).total_seconds()
    except ValueError:
        pass
    m = re.match(r"(\w{3}\s+\w{3}\s+\d+\s[\d:]+\s\d{4})(?:\s+(\d+)\susec)?", s)
    if m:
        try:
            base = (datetime.strptime(m.group(1), "%a %b %d %H:%M:%S %Y") - _UNIX_EPOCH).total_seconds()
            return base + (int(m.group(2)) / 1e6 if m.group(2) else 0.0)
        except ValueError:
            return None
    return None


# --- Step 18 ---------------------------------------------------------------

def hop_annotation(G) -> list[dict]:
    """Every router's hop distance from each failed link, computed offline.

    This is the only instrumentation addition the shell-parallelism
    discriminant requires: no extra capture, just an annotation the campaign
    can join against.
    """
    rows = []
    for f in SIX:
        h = DT.hop_distance(f)
        for v in sorted(G):
            rows.append({"failure": f, "router": v, "hop": h[v],
                         "is_seed": v in f.split("-")})
    return rows


# --- Step 19 ---------------------------------------------------------------

def include_event(ev: dict, loopbacks: set[str]) -> bool:
    """The inclusion rule, applied identically to every episode.

    The quantity of interest is the transition from the TI-LFA repair path to
    the post-convergence path, so the measurement counts IS-IS route
    installations for router loopbacks. Deletions, link-local and connected
    routes, and anything not learned from IS-IS are excluded.
    """
    if not ev.get("ok") or ev.get("deleted"):
        return False
    if ev.get("proto") not in ("isis", "187", "ospf", ""):
        return False
    prefix = (ev.get("prefix") or "").split("/")[0]
    return prefix in loopbacks


def loopback_set(G) -> set[str]:
    idx = TB.node_index(G)
    return {TB.loopback(i).split("/")[0] for i in idx.values()}


# --- Steps 20-21 -----------------------------------------------------------

def metric_hops(G, a, b) -> int:
    """Hops on the path IS-IS forwards on.

    The longest of the equal-cost metric-shortest paths, since ECMP may
    hash a probe onto any of them. Without a weight, nx.shortest_path_length
    counts the fewest-hop path, which under km/10 metrics can be shorter
    than the path in use, so a probe sized to it expires on a healthy network.
    """
    return max(len(path) - 1
               for path in nx.all_shortest_paths(G, a, b, weight="weight"))


def transient_hops(G, failure: str, a: str, b: str) -> int:
    """The hop limit a probe from a to b needs in the worst state of
    convergence in which it does not loop; 0 when a is b.

    Every router either still has its pre-failure routes or has installed
    its post-failure ones, in every combination, and an endpoint of the
    failed link that still points across it uses its TI-LFA repair
    (src/repairs.py). A repair through a PQ node encapsulates the probe,
    and Linux copies the probe's hop limit into the outer header
    (net/ipv6/seg6_iptunnel.c, seg6_do_srh_encap: "inherit tc, flowlabel
    and hlim"). A forwarded probe is encapsulated on input, before
    ip6_forward() decrements it, and the outer header is decremented along
    the tunnel; the PQ node's End.DT6 strips it without touching the inner
    header (net/ipv6/seg6_local.c, decap_and_validate). So the hops before
    the PLR count against both headers, the tunnel's only against the outer
    one, and the hops after the PQ node only against the inner one. A
    router passes a packet on only if its hop limit is at least 2, so the
    need is one more than the largest number of decrements any header has
    taken on arrival anywhere.

    Sizing to the routed paths alone gave SNVA->KSCY at DNVR-KSCY hop
    limit 3: DNVR's repair runs DNVR, SNVA, LOSA to HSTN, the tunnel
    expired at LOSA, its time exceeded went to DNVR, and every probe of
    the repair window was lost (pilot of 11 October 2026). SNVA->IPLS,
    through the same tunnel at hop limit 4, got through."""
    if a == b:
        return 0
    return _transient_hops(T.spec_hash(), failure, a, b)


@lru_cache(maxsize=None)
def _transient_hops(spec_hash: str, failure: str, a: str, b: str) -> int:
    from itertools import combinations
    G = T.load_graph()
    s, t = failure.split("-")
    pre, post = F.next_hops(G), F.next_hops(T.post_failure(G, s, t))
    rep = R.repairs(G)

    def repair(u, x):
        r = rep.get((u, x))
        return r if r is not None and r["protects"] == (t if u == s else s) else None

    pqs = {r["segments"][0] for (u, x), r in rep.items()
           if u in (s, t) and r["segments"] and repair(u, x) is r}
    movers = sorted({u for x in {b} | pqs for u in G
                     if u != x and pre[x].get(u) != post[x].get(u)})

    def walk(done: frozenset):
        stack, u, origin, worst, seen = [[b, 0]], a, True, 0, set()
        while True:
            key = (u, tuple(h[0] for h in stack), origin)
            if key in seen:
                return None                      # loops: expiring is what it should do
            seen.add(key)
            x = stack[-1][0]
            if u == x:                           # delivered, or the PQ node strips the tunnel
                stack.pop()
                if not stack:
                    return worst
                continue
            nh = (post if u in done else pre)[x].get(u)
            if nh is None:
                return None
            if {u, nh} == {s, t}:
                r = repair(u, x)
                if r is None:
                    return None
                if r["kind"] == "pq_node":
                    stack.append([r["segments"][0], stack[-1][1]])
                    continue
                nh = r["first_hop"]
            if not origin:
                stack[-1][1] += 1                # ip6_forward() at u
            u, origin = nh, False
            worst = max(worst, stack[-1][1])

    need = 0
    for k in range(len(movers) + 1):
        for done in combinations(movers, k):
            w = walk(frozenset(done))
            if w is not None:
                need = max(need, w + 1)
    return need


def probe_plan(G) -> list[dict]:
    """Per failure of Objective 1's campaign (O1), per tenant, per segment:
    source, destination, hop limit.

    The hop limit is the largest of H_pre, H_post and the need in the worst
    non-looping state of convergence (transient_hops), so that a probe
    expires only when it loops. Sizing it to the pre-failure path alone
    would classify every legitimately lengthened path as a loop, and sizing
    it to the two routed paths lost every probe that went through a repair
    tunnel longer than its hop limit.
    """
    rows = []
    idx = TB.node_index(G)
    for f in O1:
        s, t = f.split("-")
        Gf = T.post_failure(G, s, t)
        for tenant in ("A", "B"):
            for a, b, label in CH.segments(tenant):
                h_pre = metric_hops(G, a, b) if a != b else 0
                try:
                    h_post = metric_hops(Gf, a, b)
                except nx.NetworkXNoPath:
                    h_post = None
                h_tr = transient_hops(G, f, a, b)
                limit = max(h_pre, h_post if h_post is not None else h_pre, h_tr)
                rows.append({
                    "failure": f, "tenant": tenant, "segment": label,
                    "src": a, "dst": b,
                    "src_addr": TB.loopback(idx[a]).split("/")[0],
                    "dst_addr": TB.loopback(idx[b]).split("/")[0],
                    "hops_pre": h_pre, "hops_post": h_post, "hops_transient": h_tr,
                    "hop_limit": limit,
                })
    return rows


PROBE_INTERVAL_MS = 5


def probe_command(row: dict, count: int, interval_ms: int) -> list[str]:
    """One run of src/prober.py in the source router's container: `count`
    ICMPv6 echo requests from the source loopback to the destination's
    loopback, `interval_ms` apart, at the plan's hop limit, each line
    stamped with the probe's send time and its outcome (src/probes.py reads
    them). The prober's text goes to the container's python3 as a program.

    Until the pilots of 11 October 2026 a run was one BusyBox traceroute6
    (-I -f/-m at the hop limit, -s at the source loopback). BusyBox printed
    no send times, waited a full second after any lost probe before sending
    the next, so that one loss blinded it for the rest of convergence
    (DNVR-KSCY 001 of the fourth pilot showed no probe in its 10 ms loop),
    and exited on the first failed send (IPLS-KSCY 000 of step 6: KSCY's
    run to CHIN stopped at probe 239, near the failure). The source address
    is still the source loopback: a probe sent from the address of a failed
    link's interface gets no reply after the failure (LOSA-SNVA, 11 October
    2026).
    """
    import zlib
    h = str(row["hop_limit"])
    tag = ",".join([row["failure"], row["tenant"], row["segment"],
                    row["src"], row["dst"], h])
    ident = zlib.crc32(tag.encode()) & 0xFFFF or 1
    return ["docker", "exec", f"clab-{LAB}-{row['src'].lower()}", "python3", "-c",
            prober_source(), tag, row["src_addr"], row["dst_addr"], h, str(count),
            str(interval_ms * 1000), str(ident)]


def prober_source() -> str:
    import prober
    return Path(prober.__file__).read_text()


# --- Step 22 ---------------------------------------------------------------

def proxy_capture_command(node: str = "SNVA") -> list[str]:
    """Record the segment list and receiving interface at the shared node.

    Captured here because the instrumentation is the same as the campaign's;
    consumed by Objective 4.
    """
    return ["docker", "exec", f"clab-{LAB}-{node.lower()}",
            "sh", "-c",
            "tcpdump -i any -n -tt -s0 'ip6 and (proto 43 or icmp6)' "
            "-w /tmp/snva-proxy.pcap"]


# --- report ----------------------------------------------------------------

def probe_check(G, src: str, dst: str, count: int = 40) -> int:
    """The chain prober on the running lab, outside an episode: `count`
    probes from src to dst at the hop limit of the path in use, all of which
    should be answered by dst, then as many at hop limit 1, all of which
    should expire at a neighbour of src (every router answers each one, as
    the testbed sets net.ipv6.icmp.ratelimit to 0). Prints what came back,
    the round trips and the gaps between sends; returns 1 if either run
    falls short."""
    import statistics as st
    import probes as PR
    idx = TB.node_index(G)
    owner = TB.address_to_node(G)
    src_addr = TB.loopback(idx[src]).split("/")[0]
    dst_addr = TB.loopback(idx[dst]).split("/")[0]
    limit = metric_hops(G, src, dst)
    bad = 0
    for hop in (limit, 1):
        row = {"failure": "check", "tenant": "A", "segment": "check", "src": src, "dst": dst,
               "src_addr": src_addr, "dst_addr": dst_addr, "hop_limit": hop}
        try:
            done = subprocess.run(probe_command(row, count, PROBE_INTERVAL_MS),
                                  capture_output=True, text=True, timeout=30)
        except subprocess.TimeoutExpired:
            print(f"    hop limit {hop}: no output within 30 s")
            bad += 1
            continue
        runs = PR.parse(done.stdout)
        if not runs or runs[0].error or not runs[0].probes:
            why = runs[0].error if runs and runs[0].error else (done.stderr.strip() or "no output")
            print(f"    hop limit {hop}: FAILED {why[:200]}")
            bad += 1
            continue
        r = runs[0]
        seen = PR.labels(r, owner, dst_addr)
        print(f"    hop limit {hop}: {len(seen)} probes: "
              + " | ".join(f"{s} x{n}" for s, _, n in PR.runs_of(seen)))
        back = [(p[4] - p[1]) / 1e6 for p in r.probes if p[4] is not None]
        gaps = [(b[1] - a[1]) / 1e6 for a, b in zip(r.probes, r.probes[1:])]
        if back:
            print(f"      round trip median {st.median(back):.3f} ms, max {max(back):.3f} ms")
        if gaps:
            print(f"      gap between sends {min(gaps):.3f}..{max(gaps):.3f} ms")
        if hop == limit:
            ok = all(x == dst for x in seen)
        else:
            ok = all(x.endswith(" TE") and G.has_edge(src, x.split()[0]) for x in seen)
        if not ok:
            print(f"      FAIL: expected every probe {'answered by ' + dst if hop == limit else 'to expire at a neighbour of ' + src}")
            bad += 1
    return 1 if bad else 0


def main() -> int:
    G = T.load_graph()

    if "--probe-check" in sys.argv:
        i = sys.argv.index("--probe-check")
        return probe_check(G, sys.argv[i + 1], sys.argv[i + 2])

    if "--debug" in sys.argv:
        node = sys.argv[sys.argv.index("--debug") + 1]
        print(f"\n  raw monitor output from {node}, 10 s:\n")
        try:
            out = subprocess.run(monitor_command(node), capture_output=True,
                                 text=True, timeout=10).stdout
        except subprocess.TimeoutExpired as e:
            out = (e.stdout or b"").decode()
        for line in out.splitlines()[:15]:
            print(f"    {line}")
        ev = parse_monitor(out)
        bad = [e for e in ev if not e["ok"] and not e.get("continuation")]
        print(f"\n  parsed {len(ev) - len(bad)}/{len(ev)}; "
              f"{len(bad)} unrecognised")
        for e in bad[:3]:
            print(f"    UNPARSED  {e['raw']}")
        return 1 if bad else 0

    print(f"\n  Step 15 — capture command\n")
    print(f"    {' '.join(monitor_command('ATLA'))}")

    print(f"\n  Step 16 — timestamp comparability\n")
    print(f"    All containers share one kernel, so monitor timestamps come")
    print(f"    from a single clock and need no synchronisation. Recorded as a")
    print(f"    property of the emulation, not of a real deployment.")

    print(f"\n  Step 18 — hop annotation\n")
    ann = hop_annotation(G)
    print(f"    {len(ann)} rows: {len(SIX)} failures x {G.number_of_nodes()} routers")
    for f in SIX[:2]:
        shells = {}
        for r in ann:
            if r["failure"] == f:
                shells.setdefault(r["hop"], []).append(r["router"])
        print(f"    {f:12}" + "  ".join(f"h{k}:{len(v)}" for k, v in sorted(shells.items())))

    print(f"\n  Step 19 — inclusion rule\n")
    lb = loopback_set(G)
    print(f"    IS-IS installs of the {len(lb)} router loopbacks; deletions,")
    print(f"    connected and link-local routes excluded.")

    print(f"\n  Steps 20-21 — probe plan\n")
    plan = probe_plan(G)
    print(f"    {'failure':12}{'ten':>4}{'segment':>12}{'src':>6}{'dst':>6}"
          f"{'pre':>5}{'post':>6}{'worst':>7}{'limit':>7}")
    for r in plan[:6]:
        print(f"    {r['failure']:12}{r['tenant']:>4}{r['segment']:>12}"
              f"{r['src']:>6}{r['dst']:>6}{r['hops_pre']:>5}"
              f"{str(r['hops_post']):>6}{r['hops_transient']:>7}{r['hop_limit']:>7}")
    print(f"    ... {len(plan)} rows")
    lengthened = sum(1 for r in plan if r["hops_post"] and
                     r["hops_post"] > r["hops_pre"])
    print(f"\n    {lengthened} of {len(plan)} segments lengthen after the")
    print(f"    failure. Sizing the hop limit to the pre-failure path alone")
    print(f"    would misreport every one of them as a loop.")
    print(f"    probe interval {PROBE_INTERVAL_MS} ms: loops shorter than this")
    print(f"    are systematically missed, so the loop rate is a LOWER BOUND.")

    P.write_csv(OUT / "probe_plan.csv", plan)
    P.write_csv(OUT / "hop_annotation.csv", ann)
    print(f"\n  written  outputs/probe_plan.csv  hop_annotation.csv\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
