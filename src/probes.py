"""
The chain probes of one episode (capture/<failure>/<trial>.probe), in
either of the two formats the campaign has written.

After the pilots of 11 October 2026 each run is src/prober.py: ICMPv6 echo
requests from a segment's source loopback to its destination's, every 5 ms
at a fixed hop limit, one line per probe with its send time and its
outcome:

  #!probe=DNVR-KSCY,A,DPI->NAT,SNVA,KSCY,3 t0_ns=... prober=icmp6 interval_us=5000 count=1200 id=17
  0 1791742728000123456 R fc00:aaaa::6 1791742728000456789
  1 1791742728005123456 TE fc00:aaaa::3 1791742728005400000
  2 1791742728010123456 E101 - -
  3 1791742728015123456 - - -
  #!probe-end t_ns=... sent=1200 errors=1

Outcomes: R, an echo reply from the destination; TE, time exceeded at the
responder, so the probe ran out of hops there, which on a path no longer
than the hop limit means it looped or took a longer path; U<code>,
destination unreachable from the responder; E<errno>, the send failed in
the source router; -, nothing came back.

Before that each run was one BusyBox traceroute6, all probes on one line:
per probe the responder's address when it changed, the round trip as
"X.XXX ms", any mark such as !N, or "*" when nothing came back within 1 s
(BusyBox traceroute.c, print and print_delta_ms). BusyBox prints no send
times; for runs that end with a "#!probe-end" stamp (the last BusyBox
runs, 11 October 2026) they are estimated by spreading the time not spent
waiting evenly over the probes, which places a probe within the episode,
not to the millisecond.
BusyBox exits on the first failed send, printing its error after the
results; that text is kept as the run's error.

    python src/probes.py capture/DNVR-KSCY/001.probe
"""
from __future__ import annotations

import argparse
import errno
import ipaddress
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

RUN_HEAD = re.compile(r"^#!probe=(?P<tag>\S+) t0_ns=(?P<t0>\d+)(?P<meta>(?: \S+=\S+)*)\s*$")
RUN_END = re.compile(r"^#!probe-end t_ns=(?P<t>\d+)")
PROBE_LINE = re.compile(r"^(?P<k>\d+) (?P<send>\d+) (?P<out>R|TE|U\d+|E\d+|-) "
                        r"(?P<who>\S+) (?P<recv>\d+|-)$")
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
    meta: dict = field(default_factory=dict)      # the header's key=value fields
    end_ns: int | None = None
    ttl: int | None = None
    results: list = field(default_factory=list)   # traceroute6: (address or None, rtt ms or None, mark)
    probes: list = field(default_factory=list)    # icmp6: (k, send_ns, outcome, address or None, recv_ns or None)
    other: list = field(default_factory=list)     # lines that are neither stamps nor results
    timed_out: bool = False
    error: str = ""

    @property
    def prober(self) -> str:
        return self.meta.get("prober", "traceroute6")

    def __len__(self):
        return len(self.probes) if self.prober == "icmp6" else len(self.results)


def is_address(token: str) -> bool:
    try:
        ipaddress.ip_address(token)
        return True
    except ValueError:
        return False


def parse_results(rest: str) -> tuple[list, str]:
    """One traceroute line's results after its hop count, and any text that
    follows them (BusyBox's error when it exits mid-run)."""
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
        elif is_address(t):
            addr = t
            i += 1
        else:
            return out, " ".join(toks[i:])
    return out, ""


def parse(text: str) -> list[Run]:
    runs: list[Run] = []
    for line in text.splitlines():
        h = RUN_HEAD.match(line)
        if h:
            f, tenant, seg, src, dst, hop = h["tag"].split(",")
            meta = dict(kv.split("=", 1) for kv in h["meta"].split())
            runs.append(Run(f, tenant, seg, src, dst, int(hop), int(h["t0"]), meta))
            continue
        if not runs or not line.strip():
            continue
        run = runs[-1]
        e = RUN_END.match(line)
        p = PROBE_LINE.match(line) if run.prober == "icmp6" else None
        if e:
            run.end_ns = int(e["t"])
        elif p:
            run.probes.append((int(p["k"]), int(p["send"]), p["out"],
                               None if p["who"] == "-" else p["who"],
                               None if p["recv"] == "-" else int(p["recv"])))
        elif line.strip() == "#!probe-timeout":
            run.timed_out = True
        elif line.startswith("#!probe-error "):
            run.error = line[len("#!probe-error "):].strip()
        else:
            m = HOPS_LINE.match(line)
            if m and run.ttl is None and run.prober != "icmp6":
                run.ttl = int(m["ttl"])
                run.results, run.error = parse_results(m["rest"])
            else:
                run.other.append(line)
    return runs


def send_times_ns(run: Run) -> list[int] | None:
    """Each probe's send time: as stamped by the icmp6 prober, estimated for
    a traceroute6 run with both stamps, else None."""
    if run.prober == "icmp6":
        return [p[1] for p in run.probes]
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


def outcomes(run: Run) -> list[tuple[str, str | None]]:
    """(what happened, responder address) per probe, in one vocabulary for
    both formats: "R" reached the destination, "TE" time exceeded, "U<code>"
    or a BusyBox mark such as "!N" unreachable, "E<errno>" not sent, "-"
    nothing back."""
    if run.prober == "icmp6":
        return [(o, a) for _, _, o, a, _ in run.probes]
    out = []
    for addr, _, mark in run.results:
        if addr is None:
            out.append(("-", None))
        elif mark:
            out.append((mark, addr))
        else:
            out.append(("R?", addr))          # destination or time exceeded: decided by address
    return out


def labels(run: Run, owner: dict[str, str], dst_addr: str | None) -> list[str]:
    """What each probe met: the destination, time exceeded at a router
    ("SNVA TE"), unreachable from a router ("DNVR !N" or "DNVR U0"), a send
    error ("send ENETUNREACH"), or "*" for nothing."""
    owner = {norm(a): v for a, v in owner.items()}
    dst = norm(dst_addr) if dst_addr else None
    out = []
    for o, addr in outcomes(run):
        if o == "-":
            out.append("*")
            continue
        if o.startswith("E"):
            out.append(f"send {errno.errorcode.get(int(o[1:]), o[1:])}")
            continue
        a = norm(addr)
        who = owner.get(a, a)
        if o in ("R", "R?") and a == dst:
            out.append(who)
        elif o in ("R?", "TE"):
            out.append(f"{who} TE")
        else:
            out.append(f"{who} {o}")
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
                f"{len(seq)} probes ({r.prober})" + ("  TIMED OUT" if r.timed_out else ""))
        lines.append(head)
        if rl:
            lines.append("    " + " | ".join(f"{s} x{n}" for s, _, n in rl))
        if r.error:
            lines.append(f"    ENDED EARLY: {r.error[:120]}")
        times = send_times_ns(r)
        odd = [(i, s) for i, s in enumerate(seq) if s != r.dst]
        if odd and times is not None and t0_ns is not None:
            exact = "" if r.prober == "icmp6" else "estimated "
            lines.append(f"    not at the destination ({exact}send time after t0): " + ", ".join(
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
    ap.add_argument("probe", nargs="+", help="capture/<failure>/<trial>.probe")
    ap.add_argument("--failure", help="default: the capture directory's name")
    args = ap.parse_args(argv)
    G = T.load_graph()
    for path in map(Path, args.probe):
        runs = parse(path.read_text())
        t0_ns, why = None, " (no capture, so no t0)"
        log = path.with_suffix(".log")
        if log.exists():
            failure = args.failure or path.parent.name
            cap = CP.parse_lines(log.read_text().splitlines(keepends=True))
            try:
                t0 = CP.find_t0(cap.events, failure.split("-")[0], RL.failed_interface(G, failure))
                t0_ns = t0.t_us * 1000
            except ValueError as exc:           # one bad capture must not hide the rest
                why = f" (no t0: {exc})"
        print(f"{path}: {len(runs)} probe runs" + ("" if t0_ns else why))
        for line in summary(G, runs, t0_ns):
            print("  " + line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
