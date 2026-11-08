"""Header cost of SR micro-loop avoidance against the proposed wrap, all destinations.

For each single-link failure that keeps the graph connected and each destination with a loop pair:
  SR avoidance: every mover holds a temporary SR path that follows its post-convergence path.
    The path is cut greedily into pieces whose shortest path is the same before and after the failure,
    so routers in either state forward each piece the same way. One SID per piece (an adjacency SID
    when even the next hop is not safe on its own).
  Proposed: the PLR keeps its TI-LFA repair (common to every arm); each remote pair (u, v) gets a wrap at u.
    The wrap needs as many SIDs as it takes, along the same greedy cut, to get strictly past v.
Header bytes use H.Encaps.Red: 40-byte outer header, plus an SRH (8 + 16 per SID after the first)
when there is more than one SID.
Rough counts for deciding between options; not a substitute for Algorithm 3.1 on the thesis's own metrics.
"""
import sys, statistics as st, networkx as nx
_argv, sys.argv = sys.argv, sys.argv[:1]       # pairs.py runs its own analysis on import otherwise
from pairs import load, next_hops
sys.argv = _argv

def path(nh, r, d):
    p = [r]
    while p[-1] != d:
        p.append(nh[p[-1]])
    return p

def pieces(P, dG, dH, stop_idx=None):
    """Greedy cut of P. SIDs needed to reach a node past index stop_idx (if given) whose own route to the
    destination is unchanged by the failure, where the packet is decapsulated (End.DT6) and goes on natively."""
    d = P[-1]
    idx, n = 0, 0
    end = len(P) - 1
    safe = lambda i: dG[P[i]][d] == dH[P[i]][d]
    while not (idx > (stop_idx if stop_idx is not None else -1) and safe(idx)):
        a = P[idx]
        j = next((j for j in range(end, idx, -1) if dG[a][P[j]] == dH[a][P[j]]), idx + 1)
        n += 1
        idx = j
    return n

def hdr(n):
    return 40 + (8 + 16 * (n - 1) if n > 1 else 0)

def analyse(name):
    G = load(name)
    dG = dict(nx.all_pairs_dijkstra_path_length(G, weight='weight'))
    sr_sids, wrap_sids = [], []
    per_fail = []           # (SR entries, proposed wraps) per looping failure
    multi_pair = disjoint = 0
    remote_hops = []        # hop distance of each remote pair's upstream router from the nearer PLR
    tie_fail = set()
    for (s, t) in G.edges:
        H = G.copy(); H.remove_edge(s, t)
        if not nx.is_connected(H):
            continue
        dH = dict(nx.all_pairs_dijkstra_path_length(H, weight='weight'))
        hopH = dict(nx.all_pairs_shortest_path_length(H))
        sr_entries = wraps = 0
        for d in G.nodes:
            pre, _ = next_hops(G, d); post, tq = next_hops(H, d)
            movers = [v for v in pre if pre[v] != post[v]]
            plr = {v for v in (s, t) if v in pre and {v, pre[v]} == {s, t}}
            pairs = [(u, v) for u in movers for v in movers if post[u] == v and pre.get(v) == u]
            if not pairs:
                continue
            if tq:
                tie_fail.add((s, t))
            if len(pairs) > 1:
                multi_pair += 1
                routers = [set(p) for p in pairs]
                if any(not (routers[i] & routers[j]) for i in range(len(pairs)) for j in range(i + 1, len(pairs))):
                    disjoint += 1
            for r in movers:
                if r in plr:
                    continue        # the PLR's temporary path replaces its TI-LFA repair, common to every arm
                sr_sids.append(pieces(path(post, r, d), dG, dH)); sr_entries += 1
            for (u, v) in pairs:
                if u in plr:
                    continue
                wrap_sids.append(pieces(path(post, u, d), dG, dH, stop_idx=0)); wraps += 1
                remote_hops.append(min(hopH[u][x] for x in (s, t)))
        if sr_entries or wraps:
            per_fail.append((sr_entries, wraps))
    print(f"\n{name}: {len(per_fail)} looping failures (all destinations)")
    print(f"  SR avoidance: {len(sr_sids)} temporary paths beyond the PLR; SIDs per path mean {st.mean(sr_sids):.2f}, max {max(sr_sids)};"
          f" share needing >1 SID {sum(x > 1 for x in sr_sids) / len(sr_sids):.0%}; largest header {hdr(max(sr_sids))} B")
    print(f"    temporary paths per looping failure: mean {st.mean(e for e, _ in per_fail):.1f}, max {max(e for e, _ in per_fail)}")
    if wrap_sids:
        print(f"  Proposed: {len(wrap_sids)} wraps; SIDs per wrap max {max(wrap_sids)};"
              f" wraps per looping failure mean {st.mean(w for _, w in per_fail):.2f}, max {max(w for _, w in per_fail)}")
        print(f"    remote pairs by upstream router's hops from the failed link: "
              f"{ {h: remote_hops.count(h) for h in sorted(set(remote_hops))} }")
    print(f"  destinations with two or more pairs: {multi_pair}; of those with two pairs sharing no router: {disjoint}")
    print(f"  looping failures with a post-failure shortest-path tie: {len(tie_fail)}")

for n in sys.argv[1:]:
    analyse(n)
