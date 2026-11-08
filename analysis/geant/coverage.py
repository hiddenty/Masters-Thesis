"""Structural counts for the coverage table (Table 4.8): Abilene and SNDlib's geant, all destinations.

Per single-link failure that keeps the graph connected:
  pairs        ordered movers (u, v) with h+(u) = v and h-(v) = u; local if u is the PLR for that destination
  RFC 8333     routers acting = the PLRs of looping destinations
  proposed     PLRs plus the upstream router of every remote pair (one wrap per remote pair and destination)
  SR avoidance every mover of every looping destination (temporary paths counted beyond the PLR)
  SIDs         greedy cut of the post-convergence path into pieces whose shortest path the failure leaves
               unchanged, ending at a router whose own route is unchanged (decapsulate there, then native)
  header bytes mode encap: 40 + 8 + 16 n; mode encap.red: 40, plus 8 + 16 (n - 1) when n > 1
Failures with a post-failure shortest-path tie on a looping destination are left out and counted.
Metrics: max(1, round(km / 10)) from topohub distances. Rough counts: Femi reruns them with race.py.
"""
import sys, csv, statistics as st, networkx as nx
_argv, sys.argv = sys.argv, sys.argv[:1]
from pairs import load, next_hops
from segments import path, pieces
sys.argv = _argv

def enc(n): return 40 + 8 + 16 * n
def red(n): return 40 + (8 + 16 * (n - 1) if n > 1 else 0)

def run(name, label, rows):
    G = load(name)
    nm = nx.get_node_attributes(G, 'name')
    dG = dict(nx.all_pairs_dijkstra_path_length(G, weight='weight'))
    tied = 0
    for (s, t) in G.edges:
        H = G.copy(); H.remove_edge(s, t)
        if not nx.is_connected(H):
            continue
        dH = dict(nx.all_pairs_dijkstra_path_length(H, weight='weight'))
        loop_dests = local = remote = 0
        plrs, wraps_at, movers_all = set(), set(), set()
        sr_paths = wraps = 0
        sr_sids, wrap_sids = [], []
        tie = False
        for d in G.nodes:
            pre, _ = next_hops(G, d); post, tq = next_hops(H, d)
            movers = [v for v in pre if pre[v] != post[v]]
            plr = {v for v in (s, t) if v in pre and {v, pre[v]} == {s, t}}
            pairs = [(u, v) for u in movers for v in movers if post[u] == v and pre.get(v) == u]
            if not pairs:
                continue
            if tq:
                tie = True
            loop_dests += 1
            movers_all |= set(movers)
            for (u, v) in pairs:
                if u in plr:
                    local += 1; plrs.add(u)
                else:
                    remote += 1; wraps_at.add(u); wraps += 1
                    wrap_sids.append(pieces(path(post, u, d), dG, dH, stop_idx=0))
            plrs |= plr
            for r in movers:
                if r not in plr:
                    sr_paths += 1
                    sr_sids.append(pieces(path(post, r, d), dG, dH))
        if loop_dests == 0:
            continue
        if tie:
            tied += 1
            continue
        rows.append(dict(
            topology=label, failure=f"{nm.get(s, s)}-{nm.get(t, t)}", looping_destinations=loop_dests,
            local_pairs=local, remote_pairs=remote,
            routers_rfc8333=len(plrs), routers_proposed=len(plrs | wraps_at), routers_sr=len(movers_all),
            temporary_paths_sr=sr_paths, wraps_proposed=wraps,
            max_sids_sr=max(sr_sids, default=0), max_sids_wrap=max(wrap_sids, default=0),
            paths_sr_two_sids=sum(x > 1 for x in sr_sids), wraps_two_sids=sum(x > 1 for x in wrap_sids)))
    return tied

rows, tied = [], {}
for name, label in [('topozoo/Abilene', 'Abilene'), ('sndlib/geant', 'GEANT (SNDlib)')]:
    tied[label] = run(name, label, rows)

with open('coverage_by_failure.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def mm(xs): return f"{st.mean(xs):.1f} ({max(xs)})"
print(f"{'':42s}{'Abilene':>16s}{'GEANT (SNDlib)':>18s}")
lines = [
    ('Looping failures kept', lambda r: str(len(r))),
    ('Failures left out for a tie', None),
    ('Local pairs', lambda r: str(sum(x['local_pairs'] for x in r))),
    ('Remote pairs', lambda r: str(sum(x['remote_pairs'] for x in r))),
    ('Failures with a remote pair', lambda r: str(sum(x['remote_pairs'] > 0 for x in r))),
    ('Routers acting, RFC 8333, mean (max)', lambda r: mm([x['routers_rfc8333'] for x in r])),
    ('Routers acting, proposed, mean (max)', lambda r: mm([x['routers_proposed'] for x in r])),
    ('Routers acting, SR avoidance, mean (max)', lambda r: mm([x['routers_sr'] for x in r])),
    ('Temporary paths beyond PLR, SR, mean (max)', lambda r: mm([x['temporary_paths_sr'] for x in r])),
    ('Wraps, proposed, mean (max)', lambda r: mm([x['wraps_proposed'] for x in r])),
    ('Temporary paths needing 2 SIDs', lambda r: f"{sum(x['paths_sr_two_sids'] for x in r)} of {sum(x['temporary_paths_sr'] for x in r)}"),
    ('Wraps needing 2 SIDs', lambda r: f"{sum(x['wraps_two_sids'] for x in r)} of {sum(x['wraps_proposed'] for x in r)}"),
    ('Largest header, mode encap (B)', lambda r: str(enc(max(max(x['max_sids_sr'], x['max_sids_wrap']) for x in r)))),
    ('Largest header, mode encap.red (B)', lambda r: str(red(max(max(x['max_sids_sr'], x['max_sids_wrap']) for x in r)))),
]
for lab, fn in lines:
    vals = []
    for topo in ['Abilene', 'GEANT (SNDlib)']:
        r = [x for x in rows if x['topology'] == topo]
        vals.append(str(tied[topo]) if fn is None else fn(r))
    print(f"{lab:42s}{vals[0]:>16s}{vals[1]:>18s}")
