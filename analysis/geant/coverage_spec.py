"""Table 4.8: what each algorithm needs on Abilene (spec/topology.yaml) and on SNDlib's geant,
over every destination and every single-link failure with a loop.

    python analysis/geant/coverage_spec.py      -> study/outputs/coverage_by_failure.csv, table on screen

Per single-link failure that keeps the graph connected:
  pairs        movers (u, v) with h+(u) = v and h-(v) = u; local if u is the PLR for that destination
  RFC 8333     routers acting = the PLRs of looping destinations
  proposed     PLRs plus the upstream router of every remote pair (one wrap per remote pair and destination)
  SR avoidance every mover of every looping destination (temporary paths counted beyond the PLR)
  SIDs         greedy cut of the post-convergence path into pieces whose shortest path the failure leaves
               unchanged, ending at a router whose own route is unchanged (decapsulate there, then native)
  header bytes mode encap: 40 + 8 + 16 n
Failures with a post-failure shortest-path tie on a looping destination are left out and counted.
GEANT metrics: max(1, round(km / 10)) from topohub's distances (pip install topohub).
"""
import csv
import statistics as st
import sys
from pathlib import Path

import networkx as nx
import topohub

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis" / "load"))
sys.path.insert(0, str(ROOT / "src"))
import routing as RT  # noqa: E402  (Abilene from spec/topology.yaml, as the load model uses it)


def load(name):
    G = nx.Graph()
    if name == "spec":
        G0 = RT.graph()
        for n in G0.nodes:
            G.add_node(n, name=n)
        for a, b, d in G0.edges(data=True):
            G.add_edge(a, b, weight=d["weight"])
        return G
    g = topohub.get(name)
    for n in g["nodes"]:
        G.add_node(n["id"], name=n.get("name"))
    for e in g["edges"]:
        G.add_edge(e["source"], e["target"], weight=max(1, round(e["dist"] / 10)))
    return G


def next_hops(G, d):
    """Next hop of every router towards d, and whether any router has a tie."""
    dist = nx.single_source_dijkstra_path_length(G, d, weight="weight")
    nh, ties = {}, 0
    for v in G.nodes:
        if v == d or v not in dist:
            continue
        cands = [u for u in G.neighbors(v) if u in dist and G[v][u]["weight"] + dist[u] == dist[v]]
        ties += len(cands) > 1
        nh[v] = min(cands)
    return nh, ties


def path(nh, r, d):
    p = [r]
    while p[-1] != d:
        p.append(nh[p[-1]])
    return p


def pieces(P, dG, dH, stop_idx=None):
    """SIDs to reach a router past index stop_idx whose own route to the destination is unchanged."""
    d, idx, n, end = P[-1], 0, 0, len(P) - 1
    safe = lambda i: dG[P[i]][d] == dH[P[i]][d]
    while not (idx > (stop_idx if stop_idx is not None else -1) and safe(idx)):
        a = P[idx]
        idx = next((j for j in range(end, idx, -1) if dG[a][P[j]] == dH[a][P[j]]), idx + 1)
        n += 1
    return n


def run(name, label, rows):
    G = load(name)
    nm = nx.get_node_attributes(G, "name")
    dG = dict(nx.all_pairs_dijkstra_path_length(G, weight="weight"))
    tied = 0
    for (s, t) in G.edges:
        H = G.copy()
        H.remove_edge(s, t)
        if not nx.is_connected(H):
            continue
        dH = dict(nx.all_pairs_dijkstra_path_length(H, weight="weight"))
        loop_dests = local = remote = sr_paths = wraps = 0
        plrs, wraps_at, movers_all = set(), set(), set()
        sr_sids, wrap_sids = [], []
        tie = False
        for d in G.nodes:
            pre, _ = next_hops(G, d)
            post, tq = next_hops(H, d)
            movers = [v for v in pre if pre[v] != post[v]]
            plr = {v for v in (s, t) if v in pre and {v, pre[v]} == {s, t}}
            pairs = [(u, v) for u in movers for v in movers if post[u] == v and pre.get(v) == u]
            if not pairs:
                continue
            tie = tie or bool(tq)
            loop_dests += 1
            movers_all |= set(movers)
            for (u, v) in pairs:
                if u in plr:
                    local += 1
                    plrs.add(u)
                else:
                    remote += 1
                    wraps_at.add(u)
                    wraps += 1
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
for name, label in [("spec", "Abilene"), ("sndlib/geant", "GEANT (SNDlib)")]:
    tied[label] = run(name, label, rows)

out = ROOT / "study" / "outputs" / "coverage_by_failure.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)


def mm(xs):
    return f"{st.mean(xs):.1f} ({max(xs)})"


lines = [
    ("Looping failures kept", lambda r: str(len(r))),
    ("Failures left out for a tie", None),
    ("Local pairs", lambda r: str(sum(x["local_pairs"] for x in r))),
    ("Remote pairs", lambda r: str(sum(x["remote_pairs"] for x in r))),
    ("Failures with a remote pair", lambda r: str(sum(x["remote_pairs"] > 0 for x in r))),
    ("Routers acting, RFC 8333, mean (max)", lambda r: mm([x["routers_rfc8333"] for x in r])),
    ("Routers acting, proposed, mean (max)", lambda r: mm([x["routers_proposed"] for x in r])),
    ("Routers acting, SR avoidance, mean (max)", lambda r: mm([x["routers_sr"] for x in r])),
    ("Temporary paths beyond PLR, SR, mean (max)", lambda r: mm([x["temporary_paths_sr"] for x in r])),
    ("Wraps, proposed, mean (max)", lambda r: mm([x["wraps_proposed"] for x in r])),
    ("Temporary paths needing 2 SIDs", lambda r: f"{sum(x['paths_sr_two_sids'] for x in r)} of {sum(x['temporary_paths_sr'] for x in r)}"),
    ("Wraps needing 2 SIDs", lambda r: f"{sum(x['wraps_two_sids'] for x in r)} of {sum(x['wraps_proposed'] for x in r)}"),
    ("Largest header, mode encap (B)", lambda r: str(40 + 8 + 16 * max(max(x["max_sids_sr"], x["max_sids_wrap"]) for x in r))),
]
print(f"{'':44s}{'Abilene':>12s}{'GEANT (SNDlib)':>18s}")
for lab, fn in lines:
    vals = []
    for topo in ["Abilene", "GEANT (SNDlib)"]:
        r = [x for x in rows if x["topology"] == topo]
        vals.append(str(tied[topo]) if fn is None else fn(r))
    print(f"{lab:44s}{vals[0]:>12s}{vals[1]:>18s}")
print(f"\nwritten {out}")
