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

Writes outputs/probe_plan.csv and outputs/hop_annotation.csv.
"""

from __future__ import annotations

import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import networkx as nx

import chains as CH
import deterministic as DT
import forwarding as F
import provenance as P
import testbed as TB
import topology as T

OUT = Path(__file__).resolve().parent.parent / "outputs"
CAPTURE = Path(__file__).resolve().parent.parent / "capture"
LAB = TB.LAB_NAME

SIX = ["DNVR-KSCY", "IPLS-KSCY", "CHIN-IPLS", "ATLA-WASH", "LOSA-SNVA",
       "NYCM-WASH"]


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


def probe_plan(G) -> list[dict]:
    """Per failure, per tenant, per segment: source, destination, hop limit.

    The hop limit is max(H_pre, H_post) so that a probe traversing the longer
    post-convergence path is not misreported as looped. Sizing it to the
    pre-failure path alone would classify every legitimately lengthened path as
    a loop.
    """
    rows = []
    idx = TB.node_index(G)
    for f in SIX:
        s, t = f.split("-")
        Gf = T.post_failure(G, s, t)
        for tenant in ("A", "B"):
            for a, b, label in CH.segments(tenant):
                h_pre = metric_hops(G, a, b) if a != b else 0
                try:
                    h_post = metric_hops(Gf, a, b)
                except nx.NetworkXNoPath:
                    h_post = None
                limit = max(h_pre, h_post if h_post is not None else h_pre)
                rows.append({
                    "failure": f, "tenant": tenant, "segment": label,
                    "src": a, "dst": b,
                    "src_addr": TB.loopback(idx[a]).split("/")[0],
                    "dst_addr": TB.loopback(idx[b]).split("/")[0],
                    "hops_pre": h_pre, "hops_post": h_post,
                    "hop_limit": limit,
                })
    return rows


PROBE_INTERVAL_MS = 5


def probe_command(row: dict, count: int, interval_ms: int) -> list[str]:
    """One traceroute6 run at the plan's hop limit, stamped with its start.

    BusyBox ping6 has no hop-limit option; its -t sets TOS, so the old
    ping6 form never expired a probe. traceroute6 -f and -m pin the hop
    limit, and -I sends ICMP echo rather than UDP datagrams. Each probe
    prints the destination's address if it arrived, another node's
    address if its hop limit ran out there, an address with !N or
    similar if unreachable, or * if nothing returned within -w.

    traceroute6 prints no send times, so each run opens with a #!probe
    line carrying the plan row and the kernel clock, read inside the node
    just before traceroute6 starts.

    -s binds the probes to the source router's loopback (added
    2026-10-11). Without it BusyBox traceroute connects its socket once, so
    every probe carries the source address the kernel picked at the start:
    the address of the outgoing interface. When that interface is on the
    failed link (LOSA's eth12 at LOSA-SNVA), the replies are addressed to a
    subnet no router reaches after the failure, every later probe waits out
    -w, and the run hit the 60 s collection limit in the 11 October pilot.
    """
    h = str(row["hop_limit"])
    tag = ",".join([row["failure"], row["tenant"], row["segment"],
                    row["src"], row["dst"], h])
    stamp = ("python3 -c 'import time; "
             f"print(\"#!probe={tag} t0_ns=\" + str(time.time_ns()), flush=True)'")
    trace = ["traceroute6", "-I", "-n", "-f", h, "-m", h, "-q", str(count),
             "-z", str(interval_ms), "-w", "1", "-s", row["src_addr"], row["dst_addr"]]
    return ["docker", "exec", f"clab-{LAB}-{row['src'].lower()}",
            "sh", "-c", "\n".join([stamp, " ".join(trace), PROBE_END])]


# Printed after traceroute6 exits (added 2026-10-12): with the start stamp it
# lets src/probes.py estimate when each probe was sent, which BusyBox does
# not print.
PROBE_END = ("python3 -c 'import time; "
             "print(\"#!probe-end t_ns=\" + str(time.time_ns()), flush=True)'")


def probe_parts(cmd: list[str]) -> tuple[str, list[str], str]:
    """The start stamp, traceroute6's argv and the end stamp of a probe
    command (for the tests)."""
    import shlex
    stamp, trace, end = cmd[-1].split("\n")
    return stamp, shlex.split(trace), end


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

def main() -> int:
    G = T.load_graph()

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
          f"{'pre':>5}{'post':>6}{'limit':>7}")
    for r in plan[:6]:
        print(f"    {r['failure']:12}{r['tenant']:>4}{r['segment']:>12}"
              f"{r['src']:>6}{r['dst']:>6}{r['hops_pre']:>5}"
              f"{str(r['hops_post']):>6}{r['hop_limit']:>7}")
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
