"""
The chain probes of one episode (capture/<failure>/<trial>.probe).

Each probe run is one BusyBox traceroute6 from a segment's source to its
destination at a fixed hop limit (instrument.probe_command): ICMP echo
requests every 5 ms, about 1200 of them, all printed on one line. Per probe
BusyBox prints the responder's address when it differs from the previous
one, then the round trip as "X.XXX ms", then a mark such as !N for an
unreachable destination, or "*" when nothing came back within the wait
(BusyBox traceroute.c, print and print_delta_ms). A probe answered by the
destination arrived; one answered by another router ran out of hops there,
which on a path no longer than the hop limit means it looped or took a
longer path.

File format. Each run opens with the plan row and the kernel clock, read in
the node just before traceroute6 starts, and from 12 October 2026 ends
with the clock read just after it exits:

  #!probe=DNVR-KSCY,A,DPI->NAT,SNVA,KSCY,3 t0_ns=1791742728000000000
  traceroute to fc00:aaaa::6 (fc00:aaaa::6), 3 hops max, 64 byte packets
   3  fc00:aaaa::6  0.334 ms  0.301 ms  *  fc00:aaaa::7  0.401 ms ...
  #!probe-end t_ns=1791742735000000000

BusyBox prints no send times. With both stamps, each probe's send time is
estimated by spreading the run's time not spent waiting for replies evenly
over its probes; probe k is then sent at about
start + k * c + (the waits of probes 0..k-1), where c is that share (the
5 ms pause and the per-probe overhead) and a wait is the round trip, or the
1 s timeout for "*". The estimate drifts with the jitter of the pauses, by
an amount that grows with k; it places a probe within the episode, not to
the millisecond.

    python src/probes.py capture/DNVR-KSCY/001.probe
"""
from __future__ import annotations

import argparse
import ipaddress
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

RUN_HEAD = re.compile(r"^#!probe=(?P<tag>\S+) t0_ns=(?P<t0>\d+)\s*$")
RUN_END = re.compile(r"^#!probe-end t_ns=(?P<t>\d+)\s*$")
HOPS_LINE = re.compile(r"^\s*(?P<ttl>\d+)\s\s(?P<rest>.*)$")
RTT = re.compile(r"^\d+\.\d{3}$")
TIMEOUT_MS = 1000.0          # traceroute6 -w 1


@dataclass
class Run:
    failure: str
    tenant: str
    segment: str
    src: str
    dst: str
    hop_limit: int
    t0_ns: int
    end_ns: int | None = None
    ttl: int | None = None
    results: list = field(default_factory=list)   # (address or None, rtt ms or None, mark)
    other: list = field(default_factory=list)     # lines that are neither stamps nor results
    timed_out: bool = False


def parse_results(rest: str) -> list[tuple]:
    """One traceroute line's results, after its hop count."""
    toks = rest.split()
    out, addr, i = [], None, 0
    while i < len(toks):
        t = toks[i]
        if t == "*":
            out.append((None, None, ""))
            i += 1
        elif t.startswith("!"):
            if out and out[-1][0] is not None:
                out[-1] = (out[-1][0], out[-1][1], t)
            i += 1
        elif RTT.match(t) and i + 1 < len(toks) and toks[i + 1] == "ms":
            out.append((addr, float(t), ""))
            i += 2
        else:
            addr = t
            i += 1
    return out


def parse(text: str) -> list[Run]:
    runs: list[Run] = []
    for line in text.splitlines():
        h = RUN_HEAD.match(line)
        if h:
            f, tenant, seg, src, dst, hop = h["tag"].split(",")
            runs.append(Run(f, tenant, seg, src, dst, int(hop), int(h["t0"])))
            continue
        if not runs or not line.strip():
            continue
        run = runs[-1]
        e = RUN_END.match(line)
        if e:
            run.end_ns = int(e["t"])
        elif line.strip() == "#!probe-timeout":
            run.timed_out = True
        else:
            m = HOPS_LINE.match(line)
            if m and run.ttl is None:
                run.ttl = int(m["ttl"])
                run.results = parse_results(m["rest"])
            else:
                run.other.append(line)
    return runs


def send_times_ns(run: Run) -> list[int] | None:
    """Estimated send time of each probe, or None without the end stamp."""
    n = len(run.results)
    if run.end_ns is None or n == 0:
        return None
    waits = [TIMEOUT_MS if a is None else rtt for a, rtt, _ in run.results]
    share_ns = (run.end_ns - run.t0_ns - sum(waits) * 1e6) / n
    out, offset = [], 0.0          # offsets stay small, so float keeps the nanoseconds
    for w in waits:
        out.append(run.t0_ns + round(offset))
        offset += share_ns + w * 1e6
    return out


def norm(addr: str) -> str:
    """An address in its canonical form: the generator writes link 0's
    addresses as fc00:bbbb:0::1, the kernel prints fc00:bbbb::1."""
    try:
        return str(ipaddress.ip_address(addr))
    except ValueError:
        return addr


def labels(run: Run, owner: dict[str, str], dst_addr: str | None) -> list[str]:
    """What each probe met: the destination, time exceeded at a router
    ("SNVA TE"), an unreachable mark from a router ("DNVR !N"), or "*"."""
    owner = {norm(a): v for a, v in owner.items()}
    dst = norm(dst_addr) if dst_addr else None
    out = []
    for addr, _, mark in run.results:
        if addr is None:
            out.append("*")
            continue
        a = norm(addr)
        who = owner.get(a, a)
        if mark:
            out.append(f"{who} {mark}")
        elif a == dst:
            out.append(who)
        else:
            out.append(f"{who} TE")
    return out


def runs_of(seq: list[str]) -> list[tuple[str, int, int]]:
    """(label, first index, count) for each run of equal labels."""
    out = []
    for i, s in enumerate(seq):
        if out and out[-1][0] == s:
            out[-1] = (s, out[-1][1], out[-1][2] + 1)
        else:
            out.append((s, i, 1))
    return out


def summary(G, runs: list[Run], t0_ns: int | None = None) -> list[str]:
    import testbed as TB
    owner = TB.address_to_node(G)
    idx = TB.node_index(G)
    lines = []
    for r in runs:
        dst_addr = TB.loopback(idx[r.dst]).split("/")[0]
        seq = labels(r, owner, dst_addr)
        rl = runs_of(seq)
        head = (f"{r.segment:9} {r.src}->{r.dst} tenant {r.tenant}, hop limit {r.hop_limit}: "
                f"{len(seq)} probes" + ("  TIMED OUT" if r.timed_out else ""))
        lines.append(head)
        lines.append("    " + " | ".join(f"{s} x{n}" for s, _, n in rl))
        times = send_times_ns(r)
        odd = [(i, s) for i, s in enumerate(seq) if s != r.dst]
        if odd and times is not None and t0_ns is not None:
            lines.append("    not at the destination (estimated send time after t0): " + ", ".join(
                f"#{i} {s} {(times[i] - t0_ns) / 1e6:+.1f} ms" for i, s in odd[:12])
                + (f", ... {len(odd) - 12} more" if len(odd) > 12 else ""))
        for o in r.other[:2]:
            if not o.startswith("traceroute to "):
                lines.append(f"    other: {o[:120]}")
    return lines


def main(argv=None) -> int:
    import capture_parse as CP
    import router_log as RL
    import topology as T
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("probe", help="capture/<failure>/<trial>.probe")
    ap.add_argument("--failure", help="default: the capture directory's name")
    args = ap.parse_args(argv)
    path = Path(args.probe)
    G = T.load_graph()
    runs = parse(path.read_text())
    t0_ns = None
    log = path.with_suffix(".log")
    if log.exists():
        failure = args.failure or path.parent.name
        cap = CP.parse_lines(log.read_text().splitlines(keepends=True))
        t0 = CP.find_t0(cap.events, failure.split("-")[0], RL.failed_interface(G, failure))
        t0_ns = t0.t_us * 1000
    print(f"{path}: {len(runs)} probe runs" + ("" if t0_ns else " (no capture, so no t0)"))
    for line in summary(G, runs, t0_ns):
        print("  " + line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
