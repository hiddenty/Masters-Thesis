"""
Chain prober, run inside a router's container by src/campaign.py
(instrument.probe_command). Standard library only: the container's python3
runs this file's text with `python3 -c`.

It sends ICMPv6 echo requests from the router's loopback towards a
destination at a fixed hop limit, one every interval for a fixed count, and
records for every probe when it was sent and what came back: an echo reply
from the destination, time exceeded or destination unreachable from a
router, a failed send, or nothing. Times are the kernel's realtime clock,
the clock of the route monitor and the router logs. It replaced BusyBox
traceroute6 after the pilots of 11 October 2026: BusyBox printed no send
times, waited a full second after any lost probe before sending the next
(so one loss blinded it for the rest of convergence), and exited on the
first failed send.

Sends follow a fixed schedule on the monotonic clock, so a late reply
never delays the next probe. The prober runs at normal priority: each send
time is stamped immediately before the send, so a scheduling delay moves
the stamp with the probe, while a real-time prober would preempt the
routing daemons whose timing the episode measures. The gaps between sends
(instrument.py --probe-check) show how well the schedule holds.

Output, one line per probe between a header and an end stamp:

  #!probe=<failure,tenant,segment,src,dst,hop limit> t0_ns=<ns> prober=icmp6 interval_us=<n> count=<n> id=<n>
  <k> <send_ns> <outcome> <responder> <recv_ns>
  #!probe-end t_ns=<ns> sent=<n> errors=<n>

where the outcome is R (echo reply), TE (time exceeded), U<code>
(destination unreachable), E<errno> (the send failed) or - (nothing came
back within the run and 0.3 s after it).

    python3 prober.py TAG SRC DST HOP_LIMIT COUNT INTERVAL_US IDENT
"""
import select
import socket
import struct
import sys
import time

ECHO_REQUEST, ECHO_REPLY, UNREACHABLE, TIME_EXCEEDED = 128, 129, 1, 3
NEXT_HEADER_ICMP6 = 58
AFTER_NS = 300_000_000                                  # wait for late replies
IPV6_UNICAST_HOPS = getattr(socket, "IPV6_UNICAST_HOPS", 16)


def echo(ident: int, seq: int, t_ns: int) -> bytes:
    """An echo request; the kernel fills in the checksum on raw ICMPv6
    sockets (RFC 3542)."""
    return struct.pack("!BBHHHQ", ECHO_REQUEST, 0, 0, ident, seq & 0xFFFF, t_ns)


def classify(data: bytes, ident: int):
    """(sequence number, outcome) when `data` answers one of this run's
    probes, else None. A raw ICMPv6 socket receives the ICMPv6 message
    without the IPv6 header; an error message carries the start of the
    probe it answers, whose own IPv6 header is followed by our echo
    request when no extension header intervenes."""
    if len(data) < 8:
        return None
    typ, code = data[0], data[1]
    if typ == ECHO_REPLY:
        i, q = struct.unpack("!HH", data[4:8])
        return (q, "R") if i == ident else None
    if typ in (UNREACHABLE, TIME_EXCEEDED):
        inner = data[8:]
        if len(inner) < 48 or inner[6] != NEXT_HEADER_ICMP6 or inner[40] != ECHO_REQUEST:
            return None
        i, q = struct.unpack("!HH", inner[44:48])
        if i != ident:
            return None
        return q, ("TE" if typ == TIME_EXCEEDED else f"U{code}")
    return None


def run(sock, dst: str, count: int, interval_ns: int, ident: int,
        clock=time.monotonic_ns, stamp=time.time_ns, wait=select.select,
        after_ns: int = AFTER_NS):
    """Send `count` probes, `interval_ns` apart on the monotonic clock, and
    collect replies until `after_ns` past the last. Returns (send times,
    send errors, outcomes), each keyed by probe number."""
    sent, errors, fate = {}, {}, {}

    def drain(timeout_s: float):
        if not wait([sock], [], [], max(timeout_s, 0.0))[0]:
            return
        while True:
            try:
                data, addr = sock.recvfrom(4096)
            except (BlockingIOError, InterruptedError):
                return
            t = stamp()
            c = classify(data, ident)
            if c is not None and c[0] not in fate:
                fate[c[0]] = (c[1], addr[0], t)

    start = clock()
    for k in range(count):
        due = start + k * interval_ns
        while True:
            now = clock()
            if now >= due:
                break
            drain((due - now) / 1e9)
        t = stamp()
        try:
            sock.sendto(echo(ident, k, t), (dst, 0))
        except OSError as e:
            errors[k] = e.errno
        sent[k] = t
    end = clock() + after_ns
    while True:
        now = clock()
        if now >= end:
            break
        drain((end - now) / 1e9)
    return sent, errors, fate


def lines(sent: dict, errors: dict, fate: dict) -> list:
    out = []
    for k in sorted(sent):
        if k in errors:
            out.append(f"{k} {sent[k]} E{errors[k]} - -")
        elif k in fate:
            outcome, who, t = fate[k]
            out.append(f"{k} {sent[k]} {outcome} {who} {t}")
        else:
            out.append(f"{k} {sent[k]} - - -")
    return out


def main(argv) -> int:
    tag, src, dst = argv[1], argv[2], argv[3]
    hop, count, interval_us, ident = (int(x) for x in argv[4:8])
    if not 0 < count < 65536:
        raise SystemExit("count must fit a 16-bit sequence number")
    try:
        sock = socket.socket(socket.AF_INET6, socket.SOCK_RAW, socket.IPPROTO_ICMPV6)
        sock.setsockopt(socket.IPPROTO_IPV6, IPV6_UNICAST_HOPS, hop)
        sock.bind((src, 0))
        sock.setblocking(False)
    except OSError as e:
        print(f"#!probe={tag} t0_ns={time.time_ns()} prober=icmp6 error={e.errno}", flush=True)
        print(f"#!probe-error {e}", flush=True)
        return 1
    print(f"#!probe={tag} t0_ns={time.time_ns()} prober=icmp6 "
          f"interval_us={interval_us} count={count} id={ident}", flush=True)
    sent, errors, fate = run(sock, dst, count, interval_us * 1000, ident)
    print("\n".join(lines(sent, errors, fate)))
    print(f"#!probe-end t_ns={time.time_ns()} sent={len(sent)} errors={len(errors)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
