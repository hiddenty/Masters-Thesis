"""
Analysis L (study/protocol.md, Section 8.2): what each router does with each
destination's traffic after a failure, under each arm.

For a failure and a destination d, from the frozen topology:

  pre, post    every router's next hop to d before and after the failure
  movers       the routers whose next hop changes
  PLRs         the endpoints whose old next hop is across the failed link
  pairs        (u, v, kind): u's new next hop is v and v's old one is u, so the
               two loop while u has installed and v has not; local when u is
               a PLR, remote otherwise
  repair       a PLR's TI-LFA repair (repairs.repairs): the post-convergence
               path, encapsulated to the PQ node's End.DT6 when it needs a
               segment, otherwise a plain next hop
  temp         a mover's temporary path (SR avoidance) or wrap (the proposed
               algorithm): its post-convergence path cut greedily into pieces
               whose routes the failure leaves unchanged, ending at the first
               router whose own route is unchanged (srpaths, race.wrap)

A router's state for d at time t is one of

  pre, post    native forwarding on its old or new next hop
  dead         a PLR before it detects the failure: the old next hop is gone
  repair       the TI-LFA repair
  temp         the temporary path or the wrap

and an arm is a rule giving each (router, destination) its states over time
from the recorded installation times (theta) and detection times.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import networkx as nx  # noqa: E402

import capture_parse as CP  # noqa: E402
import repairs as R  # noqa: E402
import topology as T  # noqa: E402

ETA_MS = 7.93
HOP_LIMIT = 64


def header_bytes(n: int) -> int:
    """mode encap: outer IPv6 header, SRH, n SIDs."""
    return 40 + 8 + 16 * n


@dataclass(frozen=True)
class Seg:
    """An encapsulated stretch: the directed links it crosses, the SIDs it
    carries and the router where the inner packet comes out."""
    links: tuple
    n: int
    end: str


@dataclass
class Dest:
    d: str
    pre: dict
    post: dict
    movers: tuple
    plrs: tuple
    pairs: tuple
    repair: dict = field(default_factory=dict)     # PLR -> Seg, or a next hop (str)
    temp: dict = field(default_factory=dict)       # mover -> Seg
    depth: dict = field(default_factory=dict)      # chained delays: pair router -> depth


class Net:
    """A network: its graph (weights in 'weight'), each link's capacity in
    bit/s, and the TI-LFA repairs. Abilene is the default everywhere."""

    def __init__(self, name: str, G, capacity: dict, repairs=None):
        self.name, self.G = name, G
        self.order = []
        for a, b in sorted(tuple(sorted(e)) for e in G.edges()):
            self.order += [(a, b), (b, a)]
        self.idx = {e: i for i, e in enumerate(self.order)}
        self.cap = {e: capacity[frozenset(e)] for e in self.order}
        self._repairs = repairs

    def repair(self, failure: str, v: str, d: str) -> dict:
        """v's repair for d when its next hop to d is lost: kind, first hop,
        and the post-convergence path's routers up to the last SID's."""
        if self._repairs is not None:
            r = self._repairs[(v, d)]
            if r["failure"] != failure:
                raise ValueError(f"{v} -> {d}: the repair protects {r['failure']}, not {failure}")
            return {"first_hop": r["first_hop"], "n": len(r["segments"]),
                    "until": r["segments"][-1] if r["segments"] else None}
        import forwarding as FW
        s, t = failure.split("-")
        r = FW.tilfa_repair(self.G, T.post_failure(self.G, s, t), v, t if v == s else s, d)
        nodes = [x for x in r["segments"] if not str(x).startswith("adj:")]
        last = r["segments"][-1] if r["segments"] else None
        if last is not None and str(last).startswith("adj:"):
            last = last.split("->")[-1]
        return {"first_hop": r["first_hop"], "n": len(r["segments"]), "until": last}


@lru_cache(maxsize=None)
def abilene() -> Net:
    """The testbed: 10 Gbit/s, and 2.5 Gbit/s on IPLS-ATLA (protocol 8.2);
    the repairs the testbed installs (repairs.py)."""
    G = T.load_graph()
    cap = {frozenset(e): (2.5e9 if set(e) == {"IPLS", "ATLA"} else 10e9) for e in G.edges()}
    return Net("abilene", G, cap, R.repairs(G))


def graph():
    return abilene().G


def link_index(net: Net | None = None) -> tuple[dict, list, dict]:
    """Directed links (a, b) -> index, their order, and capacities in bit/s."""
    net = net or abilene()
    return net.idx, net.order, net.cap


def path(nh: dict, v: str, d: str) -> list[str]:
    out = [v]
    while out[-1] != d:
        out.append(nh[out[-1]])
        if len(out) > 64:
            raise ValueError(f"no path from {v} to {d}")
    return out


def cut(Pth: list[str], dG: dict, dH: dict, d: str) -> tuple[int, int]:
    """Greedy pieces along Pth whose shortest distance the failure leaves
    unchanged, stopping at the first router whose distance to d is unchanged
    (analysis/geant/segments.py). Returns (pieces, index of the landing)."""
    end = len(Pth) - 1
    idx, n = 0, 0
    safe = lambda i: dG[Pth[i]][d] == dH[Pth[i]][d]
    while not (idx > 0 and safe(idx)):
        a = Pth[idx]
        j = next((j for j in range(end, idx, -1) if dG[a][Pth[j]] == dH[a][Pth[j]]), idx + 1)
        n += 1
        idx = j
    return n, idx


_contexts: dict = {}


def context(failure: str, net: Net | None = None) -> dict[str, Dest]:
    net = net or abilene()
    key = (net.name, failure)
    if key in _contexts:
        return _contexts[key]
    G = net.G
    s, t = failure.split("-")
    Gf = T.post_failure(G, s, t)
    li = net.idx
    dG = dict(nx.all_pairs_dijkstra_path_length(G, weight="weight"))
    dH = dict(nx.all_pairs_dijkstra_path_length(Gf, weight="weight"))
    out = {}
    for d in sorted(G):
        pre, post = CP.next_hops(G, d, "weight"), CP.next_hops(Gf, d, "weight")
        movers = tuple(sorted(v for v in G if v != d and pre[v] != post[v]))
        plrs = tuple(v for v in (s, t) if v != d and {v, pre[v]} == {s, t})
        pairs = []
        for u in movers:
            v = post[u]
            if v in movers and pre[v] == u:
                pairs.append((u, v, "local" if u in plrs else "remote"))
        D = Dest(d, pre, post, movers, plrs, tuple(pairs))
        for v in movers:
            P = path(post, v, d)
            n, k = cut(P, dG, dH, d)
            D.temp[v] = Seg(tuple(li[(P[i], P[i + 1])] for i in range(k)), n, P[k])
        for e in plrs:
            r = net.repair(failure, e, d)
            if not r["n"]:
                D.repair[e] = r["first_hop"]
                continue
            pq = r["until"]
            P = path(post, e, d)
            if pq not in P or P[1] != r["first_hop"]:
                raise ValueError(f"{e} -> {d}: {pq} via {r['first_hop']} is off the post path {P}")
            k = P.index(pq)
            D.repair[e] = Seg(tuple(li[(P[i], P[i + 1])] for i in range(k)), r["n"], pq)
        down = {}
        for u, v, _ in pairs:
            down.setdefault(u, []).append(v)

        def depth(x, seen=()):
            if x in seen:
                raise ValueError(f"{failure} -> {d}: pairs form a cycle at {x}")
            return 1 + max(depth(y, seen + (x,)) for y in down[x]) if x in down else 0

        D.depth = {x: depth(x) for p in pairs for x in p[:2]}
        out[d] = D
    _contexts[key] = out
    return out


# --- the arms ----------------------------------------------------------------------

# (name, timer in ms): the arms of protocol 8.2
ARMS = (("controls", 0.0), ("rfc8333", ETA_MS), ("rfc8333", 5000.0), ("chained", ETA_MS),
        ("sr", ETA_MS), ("sr", 1500.0), ("sr", 5000.0), ("proposed", ETA_MS))


def timeline(D: Dest, v: str, arm: str, timer: float, theta: dict, det: dict) -> list[tuple[float, str]]:
    """(start ms, state) for router v and destination D.d, starting at 0
    (the failure). theta: router -> installation, ms after the failure;
    det: endpoint -> detection, ms."""
    if v not in D.movers:
        return [(0.0, "pre")]
    th = theta[v]
    plr = v in D.plrs
    head = [(0.0, "dead"), (det[v], "repair")] if plr else [(0.0, "pre")]
    if arm == "controls":
        return head + [(th, "post")]
    if arm == "rfc8333":
        return head + [(th + (timer if plr else 0.0), "post")]
    if arm == "chained":
        return head + [(th + D.depth.get(v, 0) * timer, "post")]
    if arm == "sr":
        return head + [(th, "temp"), (th + timer, "post")]
    if arm == "proposed":
        if plr:
            return head + [(th + timer, "post")]
        if any(u == v and kind == "remote" for u, _, kind in D.pairs):
            return head + [(th, "wrap"), (th + timer, "post")]
        return head + [(th, "post")]
    raise ValueError(arm)


def tidy(tl: list[tuple[float, str]]) -> list[tuple[float, str]]:
    """Sorted, later entries winning at equal times (a detection after the
    installation is not expected, but would leave the repair out)."""
    out: list[tuple[float, str]] = []
    for t, s in sorted(tl, key=lambda x: x[0]):
        if out and out[-1][0] == t:
            out[-1] = (t, s)
        else:
            out.append((t, s))
    return out


def state_at(tl, t: float) -> str:
    s = tl[0][1]
    for u, x in tl:
        if u <= t:
            s = x
        else:
            break
    return s


# --- tracing a flow -------------------------------------------------------------------

@dataclass(frozen=True)
class Trace:
    """A flow's links in order with the SIDs it carries on each (0 native),
    and how it ends: 'delivered', 'dead' (lost at a PLR before detection) or
    'loop' (lost in a forwarding loop, whose links get the circulating load)."""
    links: tuple
    sids: tuple
    end: str
    cycle: tuple = ()
    hops: int = 0          # native hops taken before the loop


def trace(D: Dest, src: str, states: dict, net: Net | None = None) -> Trace:
    li = (net or abilene()).idx
    links, sids = [], []
    v, hops = src, 0
    seen = {src: 0}
    while v != D.d:
        st = states.get(v, "pre")
        if st == "dead":
            return Trace(tuple(links), tuple(sids), "dead", (), hops)
        seg = None
        if st == "repair":
            r = D.repair[v]
            if isinstance(r, Seg):
                seg = r
            else:
                nh = r
        elif st in ("temp", "wrap"):
            seg = D.temp[v]
        else:
            nh = D.pre[v] if st == "pre" else D.post[v]
        if seg is not None:
            links += seg.links
            sids += [seg.n] * len(seg.links)
            v = seg.end
            seen = {v: len(links)}
            continue
        links.append(li[(v, nh)])
        sids.append(0)
        hops += 1
        v = nh
        if v in seen:
            k = seen[v]
            return Trace(tuple(links[:k]), tuple(sids[:k]), "loop", tuple(links[k:]),
                         hops - (len(links) - k))
        seen[v] = len(links)
        if hops > HOP_LIMIT:
            return Trace(tuple(links), tuple(sids), "loop", (), hops)
    return Trace(tuple(links), tuple(sids), "delivered")
