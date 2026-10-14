"""Synthetic episodes for the router-log and episode-event tests.

Kernel lines follow the iproute2 monitor format of the September captures
(tests/test_capture_parse.py). Router-log lines are FRR 10.2.1's own format
strings filled in by hand:

  isis_pdu.c   "ISIS-Upd (%s): Rcvd L%d LSP %pLS, seq 0x%08x, cksum 0x%04hx,
                lifetime %hus, len %hu, on %s"
               "ISIS-Upd (%s): Rcvd %sL%d LSP on %s, cirType %s, cirID %u"
               "ISIS-Upd (%s): Sending %sL%d LSP %pLS, seq 0x%08x, cksum 0x%04hx,
                lifetime %hus on %s"
  isis_lsp.c   "ISIS-Upd (%s): Refreshed our L%d LSP %pLS, len %hu, seq 0x%08x,
                cksum 0x%04hx, lifetime %hus refresh %hus"
               "ISIS (%s): Last generation was more than lsp_gen_interval ago.
                Scheduling for execution in %ld ms due to the instability timer."
  isis_adjacency.c
               "%%ADJCHANGE: Adjacency to %s (%s) for %s changed from %s to %s, %s"
  zebra_dplane.c
               "%u:%pFX Dplane route update ctx %p op %s"
  zebra_rib.c  "%s(%u:%u):%pRN Processing dplane result ctx %p, op %s result %s"

and the legacy file prefix of lib/zlog_targets.c: local time to six decimals,
the daemon, then the message's unique ID in brackets.
"""
from __future__ import annotations

from datetime import datetime, timezone

import episode_events as EE
import router_log as RL
import testbed as TB

T0 = 1_791_700_200_000_000          # 2026-10-11T07:10:00Z, in microseconds
TAIL = "proto isis metric 20 pref medium"
XID = "QZG7B-NWRZB"


def kstamp(t_us: int) -> str:
    d = datetime.fromtimestamp(t_us // 1_000_000, tz=timezone.utc)
    return f"{d:%Y-%m-%dT%H:%M:%S}.{t_us % 1_000_000:06d}"


def fstamp(t_us: int, offset_h: int = 0) -> str:
    d = datetime.fromtimestamp(t_us // 1_000_000 + offset_h * 3600, tz=timezone.utc)
    return f"{d:%Y/%m/%d %H:%M:%S}.{t_us % 1_000_000:06d}"


def kline(node: str, t_us: int, body: str) -> str:
    return f"{node}    [{kstamp(t_us)}] {body}"


def fline(node: str, t_us: int, daemon: str, msg: str, offset_h: int = 0) -> str:
    return f"{node}\t{fstamp(t_us, offset_h)} {daemon}: [{XID}] {msg}"


def rcvd(lsp, seq, iface):
    return (f"ISIS-Upd (1): Rcvd L2 LSP {lsp}, seq 0x{seq:08x}, cksum 0x1a2b, "
            f"lifetime 1199s, len 211, on {iface}")


def rcvd_head(iface):
    return f"ISIS-Upd (1): Rcvd L2 LSP on {iface}, cirType L2, cirID 1"


def sending(lsp, seq, iface):
    return (f"ISIS-Upd (1): Sending L2 LSP {lsp}, seq 0x{seq:08x}, cksum 0x1a2b, "
            f"lifetime 1199s on {iface}")


def refreshed(lsp, seq):
    return (f"ISIS-Upd (1): Refreshed our L2 LSP {lsp}, len 211, seq 0x{seq:08x}, "
            f"cksum 0x1a2b, lifetime 1200s refresh 900s")


def adjchange(peer, iface):
    return (f"%ADJCHANGE: Adjacency to {peer.lower()} ({iface}) for level-2 changed "
            f"from Up to Down, circuit is being brought down")


def dp_send(prefix):
    return f"0:{prefix} Dplane route update ctx 0x55d5c6f0a0d0 op ROUTE_UPDATE"


def dp_result(prefix):
    return (f"default(0:254):{prefix} Processing dplane result ctx 0x55d5c6f0a0d0, "
            f"op ROUTE_UPDATE result SUCCESS")


SEQ = 0x2C          # each endpoint's first post-failure sequence number


def build(G, failure: str, *, gamma_us=100_500, skew_us=40, hop_us=900,
          install_us=20_000, spread_us=150, reflood_us=60, frr=True, loopback_lag_us=None,
          partner_us=None):
    """A complete episode: kernel capture and router log, consistent with the
    frozen topology. Endpoints send at gamma (the peer `skew` later), each
    other router receives `hop` per hop of its distance from the nearer
    endpoint, and every router whose chain route changes installs
    `install` after its receipt (endpoints: after t0), routes `spread` apart.
    With `loopback_lag_us`, each router also installs its route to the
    chain destination's loopback that long after the route to its locator,
    and its route to every other router's loopback whose next hop changes
    that long after its first chain installation would be due.
    With `partner_us` ({endpoint: time after t0}), each named endpoint also
    receives the other endpoint's LSP then, and relays it `reflood` later.
    Returns (kernel lines, router-log lines, expected times after t0)."""
    import networkx as nx
    s, t = failure.split("-")
    iface = RL.failed_interface(G, failure)
    Gf = G.copy()
    Gf.remove_edge(s, t)
    hops = {v: min(nx.shortest_path_length(Gf, e, v) for e in (s, t)) for v in G}
    nearest = {v: min((nx.shortest_path_length(Gf, e, v), e) for e in (s, t))[1] for v in G}
    det = {s: 0, t: skew_us}
    send = {s: gamma_us, t: gamma_us + skew_us}
    receipt = {v: send[nearest[v]] + hops[v] * hop_us for v in G if v not in (s, t)}

    k = [kline(s, T0, f"Deleted fc00:bbbb:99::/64 dev {iface} proto kernel metric 256 pref medium"),
         kline(t, T0 + skew_us, f"Deleted fc00:bbbb:99::/64 dev {iface} proto kernel metric 256 pref medium")]
    expect = {"receipt": receipt, "send": send, "det": det, "install": {}, "repair": {},
              "install_loopback": {}}
    idx = TB.node_index(G)
    for (e, p), d in EE.plrs(G, failure).items():
        k.append(kline(e, T0 + det[e] + 30, f"Deleted {p} nhid 40 via fe80::1 dev {iface} {TAIL}"))
        expect["repair"][(e, d)] = det[e] + 30
    f = []
    routes = EE.chain_routes(G, failure)
    order = {d: i for i, d in enumerate(("SNVA", "KSCY", "CHIN"))}
    for (v, p), r in sorted(routes.items(), key=lambda kv: (kv[0][0], order[kv[1]["dest"]])):
        base = (det[v] if v in det else receipt[v]) + install_us
        n = sum(1 for (w, _), rr in routes.items() if w == v and order[rr["dest"]] < order[r["dest"]])
        at = base + n * spread_us
        expect["install"][(v, r["dest"])] = at
        k.append(kline(v, T0 + at, f"{p} nhid 31 via fe80::2 dev {r['post_dev']} {TAIL}"))
        if loopback_lag_us is not None:
            lb = TB.loopback(idx[r["dest"]]).split("/")[0]
            at_lb = at + loopback_lag_us
            expect["install_loopback"][(v, r["dest"])] = at_lb
            k.append(kline(v, T0 + at_lb, f"{lb} nhid 31 via fe80::2 dev {r['post_dev']} {TAIL}"))
        f.append(fline(v, T0 + at - 400, "ZEBRA", dp_send(p)))
        f.append(fline(v, T0 + at + 200, "ZEBRA", dp_result(p)))

    if loopback_lag_us is not None:
        import capture_parse as CP
        Gf_ = G.copy()
        Gf_.remove_edge(s, t)
        for d in sorted(G):
            if d in order:
                continue
            pre_d, post_d = CP.next_hops(G, d, "weight"), CP.next_hops(Gf_, d, "weight")
            lb = TB.loopback(idx[d]).split("/")[0]
            for v in sorted(G):
                if v != d and pre_d[v] != post_d[v]:
                    at_lb = (det[v] if v in det else receipt[v]) + install_us + loopback_lag_us
                    expect["install_loopback"][(v, d)] = at_lb
                    k.append(kline(v, T0 + at_lb, f"{lb} nhid 31 via fe80::2 dev "
                                   f"{EE.interface_to(G, v, post_d[v])} {TAIL}"))

    for e, other in ((s, t), (t, s)):
        lsp = RL.own_lsp(G, e)
        f.append(fline(e, T0 + det[e] + 300, "ISIS", adjchange(other, iface)))
        f.append(fline(e, T0 + det[e] + 320, "ISIS",
                       "ISIS (1): Last generation was more than lsp_gen_interval ago. "
                       "Scheduling for execution in 99 ms due to the instability timer."))
        f.append(fline(e, T0 + send[e] - 50, "ISIS", refreshed(lsp, SEQ)))
        for nb in sorted(Gf.neighbors(e)):
            f.append(fline(e, T0 + send[e], "ISIS", sending(lsp, SEQ, EE.interface_to(G, e, nb))))
        if partner_us and e in partner_us:
            into = EE.interface_to(G, e, sorted(Gf.neighbors(e))[0])
            other_lsp = RL.own_lsp(G, other)
            f.append(fline(e, T0 + partner_us[e] - 2, "ISIS", rcvd_head(into)))
            f.append(fline(e, T0 + partner_us[e], "ISIS", rcvd(other_lsp, SEQ, into)))
            f.append(fline(e, T0 + partner_us[e] + reflood_us, "ISIS", sending(other_lsp, SEQ, into)))
    for v in sorted(receipt):
        lsp = RL.own_lsp(G, nearest[v])
        into = EE.interface_to(G, v, sorted(Gf.neighbors(v))[0])
        f.append(fline(v, T0 + receipt[v] - 2, "ISIS", rcvd_head(into)))
        f.append(fline(v, T0 + receipt[v], "ISIS", rcvd(lsp, SEQ, into)))
        f.append(fline(v, T0 + receipt[v] + reflood_us, "ISIS", sending(lsp, SEQ, into)))
    expect["reflood"] = reflood_us
    head = [f"#!frrlog node={v} file={path} from=0 size=1000 tz=+0000 status=ok"
            for v in sorted(G) for path in TB.LOG_FILES.values()]
    return k, (head + f) if frr else [], expect
